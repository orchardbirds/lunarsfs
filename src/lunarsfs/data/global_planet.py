"""Virtual Whole-Planet Streamer & Multi-View Solver for Moon, Mercury, and Mars.

Generalizes LunarSFS's zero-ISIS on-demand whole-Moon engine across three worlds:
  - **Moon**    : NASA LOLA `LDEM_64.IMG` + JAXA Kaguya TC + LROC WAC + LO + Clementine
  - **Mercury** : USGS/NASA MESSENGER Global DEM (`665 m/px`, AWS S3 GeoTIFF window) +
                  MESSENGER MDIS May2016 / May2013 / Mariner + MDIS Color v3 albedo anchor
  - **Mars**    : NASA MGS MOLA MEGDR (`megt90n000eb.img`, O(1) HTTP Range) +
                  MRO/Odyssey THEMIS IR Day (`100 m/px`) + Viking MDIM 2.1 + MDIM Color
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lunarsfs.data.global_moon import (
    USGS_MOON_WMS_URL,
    GlobalMoonTile,
    _azimuth_diff_deg,
    _curl_bytes,
    _normalize_reflectance,
    estimate_solar_direction_from_dem,
    fetch_global_moon_tile,
    solve_global_moon_tile,
)
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.neural_prior import (
    SolarConditionedUNet,
    _gaussian_blur_2d,
    load_neural_prior,
)
from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.planets import get_planet_config
from lunarsfs.physics.reflectance import lunar_lambert_reflectance

MERCURY_DEM_S3_URL = (
    "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/"
    "Mercury_Messenger_USGS_DEM_Global_665m_v2.tif"
)
MARS_MOLA_MEG16_URL = (
    "https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-megdr-l3-v1/"
    "mgsl_300x/meg016/megt90n000eb.img"
)
MARS_MEG16_PPD = 16
MARS_MEG16_LINES = 2880
MARS_MEG16_SAMPLES = 5760

PLANET_GLOBAL_SPECS: dict[str, dict[str, Any]] = {
    "moon": {
        "wms_map": "/maps/earth/moon_simp_cyl.map",
        "default_span_km": 3.2,
        "dem_label": "NASA LOLA LDEM_64",
        "texture_asset": "moon_wac_1024.jpg",
    },
    "mercury": {
        "wms_map": "/maps/mercury/mercury_simp_cyl.map",
        "primary_layer": ("MESSENGER", "NASA MESSENGER MDIS Global (166 m/px)"),
        "aux_layers": [
            ("MESSENGER_May2013", "MESSENGER MDIS May2013", 0.35, 1.2),
            ("MARINER", "Mariner 10 Global", 0.25, 1.6),
        ],
        "albedo_layer": "MESSENGER_Color",
        "default_span_km": 24.0,
        "dem_label": "NASA MESSENGER 665m DEM",
        "texture_asset": "mercury_mdis_1024.jpg",
    },
    "mars": {
        "wms_map": "/maps/mars/mars_simp_cyl.map",
        "primary_layer": ("THEMIS", "NASA THEMIS IR Day (100 m/px)"),
        "aux_layers": [
            ("MDIM21", "NASA Viking MDIM 2.1", 0.40, 1.4),
            ("HRSC_MOLA_Blend_Hillshade", "HRSC+MOLA Relief", 0.25, 1.5),
        ],
        "albedo_layer": "MDIM21_color",
        "default_span_km": 16.0,
        "dem_label": "NASA MGS MOLA MEGDR",
        "texture_asset": "mars_mdim_1024.jpg",
    },
}


@dataclass
class GlobalPlanetTile(GlobalMoonTile):
    """Multi-world global tile extending GlobalMoonTile with planetary body metadata."""

    planet: str = "moon"
    dem_source: str = "NASA LOLA LDEM_64"


def canonical_planet_tile_id(
    planet: str,
    lat_deg: float,
    lon_deg: float,
    span_km: float,
    size_px: int,
    multiview: bool = True,
) -> str:
    """Deterministic planetary cache slug quantized cleanly per world."""
    p = planet.strip().lower()
    lon_360 = lon_deg % 360.0
    step = 0.02 if p == "moon" else 0.05
    lat_q = round(lat_deg / step) * step
    lon_q = round(lon_360 / step) * step
    ns = f"N{lat_q:.2f}" if lat_q >= 0 else f"S{abs(lat_q):.2f}"
    tag = "mv" if multiview else "sv"
    return f"{p}_{tag}_{ns}_E{lon_q:.2f}_{span_km:.1f}km_{size_px}px".replace(".", "p")


def fetch_planet_imagery_wms(
    planet: str,
    lat_min: float,
    lat_max: float,
    lon_min_180: float,
    lon_max_180: float,
    layer: str,
    size_px: int = 160,
) -> np.ndarray:
    """Fetch a global map-projected cutout from USGS Astrogeology WMS for Moon, Mercury, or Mars."""
    spec = PLANET_GLOBAL_SPECS[planet.lower()]
    bbox = f"{lon_min_180:.6f},{lat_min:.6f},{lon_max_180:.6f},{lat_max:.6f}"
    url = (
        f"{USGS_MOON_WMS_URL}?map={spec['wms_map']}"
        f"&SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap"
        f"&LAYERS={layer}&STYLES=&SRS=EPSG:4326"
        f"&BBOX={bbox}&WIDTH={size_px}&HEIGHT={size_px}&FORMAT=image/png"
    )
    raw = _curl_bytes(url, timeout=30)
    im = Image.open(io.BytesIO(raw)).convert("L")
    return np.asarray(im, dtype=np.float32) / 255.0


def fetch_mars_mola_dem_patch(
    lat_min: float,
    lat_max: float,
    lon_min_360: float,
    lon_max_360: float,
    out_size: int = 160,
) -> np.ndarray:
    """Stream exact metric Mars elevation (m) via O(1) HTTP Range from NASA MOLA MEGDR (`megt90n000eb.img`)."""
    lat_lo = max(-89.9, min(lat_min, lat_max))
    lat_hi = min(89.9, max(lat_min, lat_max))
    r0 = max(0, min(MARS_MEG16_LINES - 2, int(math.floor((90.0 - lat_hi) * MARS_MEG16_PPD)) - 1))
    r1 = max(r0 + 2, min(MARS_MEG16_LINES, int(math.ceil((90.0 - lat_lo) * MARS_MEG16_PPD)) + 2))

    c_start = int(math.floor((lon_min_360 % 360.0) * MARS_MEG16_PPD)) - 1
    d_lon = (lon_max_360 - lon_min_360) % 360.0
    if d_lon <= 0.0:
        d_lon = abs(lon_max_360 - lon_min_360)
    n_cols = max(3, int(math.ceil(d_lon * MARS_MEG16_PPD)) + 3)

    rows_data = []
    for r in range(r0, r1):
        c0 = c_start % MARS_MEG16_SAMPLES
        if c0 + n_cols <= MARS_MEG16_SAMPLES:
            b0 = (r * MARS_MEG16_SAMPLES + c0) * 2
            b1 = b0 + n_cols * 2 - 1
            raw = _curl_bytes(MARS_MOLA_MEG16_URL, byte_range=(b0, b1))
            vals = np.frombuffer(raw, dtype=">i2").astype(np.float32)
        else:
            n_right = MARS_MEG16_SAMPLES - c0
            n_left = n_cols - n_right
            b0_r = (r * MARS_MEG16_SAMPLES + c0) * 2
            raw_r = _curl_bytes(MARS_MOLA_MEG16_URL, byte_range=(b0_r, b0_r + n_right * 2 - 1))
            b0_l = (r * MARS_MEG16_SAMPLES) * 2
            raw_l = _curl_bytes(MARS_MOLA_MEG16_URL, byte_range=(b0_l, b0_l + n_left * 2 - 1))
            vals = np.concatenate(
                [
                    np.frombuffer(raw_r, dtype=">i2").astype(np.float32),
                    np.frombuffer(raw_l, dtype=">i2").astype(np.float32),
                ]
            )
        rows_data.append(vals)

    grid = np.stack(rows_data, axis=0)
    t = torch.from_numpy(grid)[None, None]
    up = F.interpolate(t, size=(out_size, out_size), mode="bicubic", align_corners=True)[0, 0]
    return up.numpy().astype(np.float32)


def fetch_mercury_messenger_dem_patch(
    lat_min: float,
    lat_max: float,
    lon_min_180: float,
    lon_max_180: float,
    out_size: int = 160,
) -> np.ndarray:
    """Stream exact metric Mercury elevation (m) via HTTP Range GeoTIFF window from USGS/NASA AWS S3."""
    try:
        import certifi

        os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
    except ImportError:
        pass
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(MERCURY_DEM_S3_URL) as ds:
        H_ds, W_ds = ds.height, ds.width  # 11520, 23040 (64 px/deg, -180..+180)
        r0 = max(0, min(H_ds - 2, int(math.floor((90.0 - lat_max) / 180.0 * H_ds)) - 1))
        r1 = max(r0 + 2, min(H_ds, int(math.ceil((90.0 - lat_min) / 180.0 * H_ds)) + 2))
        c0 = max(0, min(W_ds - 2, int(math.floor((lon_min_180 + 180.0) / 360.0 * W_ds)) - 1))
        c1 = max(c0 + 2, min(W_ds, int(math.ceil((lon_max_180 + 180.0) / 360.0 * W_ds)) + 2))
        win = Window(c0, r0, c1 - c0, r1 - r0)
        arr = ds.read(1, window=win).astype(np.float32)
        nodata = ds.nodata
        if nodata is not None:
            bad = (arr == float(nodata)) | (~np.isfinite(arr)) | (arr < -25000.0)
            if bad.any():
                good = arr[~bad]
                fill = float(np.median(good)) if good.size > 0 else 0.0
                arr[bad] = fill

    t = torch.from_numpy(arr)[None, None]
    up = F.interpolate(t, size=(out_size, out_size), mode="bicubic", align_corners=True)[0, 0]
    return up.numpy().astype(np.float32)


def fetch_global_planet_tile(
    planet: str,
    lat_deg: float,
    lon_deg: float,
    span_km: float | None = None,
    size_px: int = 160,
    multiview: bool = True,
    query_ode: bool = True,
    cache_dir: str | Path = "data/global_planet_cache",
    verbose: bool = True,
) -> GlobalPlanetTile:
    """Stream (or load from cache) live NASA/USGS global imagery + metric DEM for Moon, Mercury, or Mars."""
    p = planet.strip().lower()
    if p == "moon":
        m_tile = fetch_global_moon_tile(
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            span_km=span_km if span_km is not None else 3.2,
            size_px=size_px,
            multiview=multiview,
            query_ode=query_ode,
            cache_dir=cache_dir,
            verbose=verbose,
        )
        return GlobalPlanetTile(**m_tile.__dict__, planet="moon", dem_source="NASA LOLA LDEM_64")

    if p not in ("mercury", "mars"):
        raise ValueError(f"Unsupported global planet {planet!r}. Expected 'moon', 'mercury', or 'mars'.")

    cfg = get_planet_config(p)
    spec = PLANET_GLOBAL_SPECS[p]
    span = float(span_km) if span_km is not None else float(spec["default_span_km"])
    lat_c = float(np.clip(lat_deg, -87.5, 87.5))
    lon_360 = float(lon_deg) % 360.0
    lon_180 = ((lon_360 + 180.0) % 360.0) - 180.0

    tile_id = canonical_planet_tile_id(p, lat_c, lon_360, span, size_px, multiview=multiview)
    cdir = Path(cache_dir) / tile_id
    meta_file = cdir / "meta.json"
    img_file = cdir / "imagery.npy"
    stack_file = cdir / "imagery_stack.npy"
    dem_file = cdir / "dem.npy"
    alb_file = cdir / "albedo_prior.npy"

    if meta_file.exists() and img_file.exists() and dem_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        stack = np.load(stack_file).astype(np.float32) if stack_file.exists() else None
        alb_p = np.load(alb_file).astype(np.float32) if alb_file.exists() else None
        svs = np.asarray(meta["sun_vecs"], dtype=np.float32) if "sun_vecs" in meta else None
        if verbose:
            k_views = stack.shape[0] if stack is not None else 1
            print(f"[GlobalPlanet:{p.upper()}] Cache hit -> {tile_id} ({k_views} view(s), {meta['pixel_scale_m']:.1f} m/px)")
        return GlobalPlanetTile(
            tile_id=tile_id,
            lat_deg=float(meta["lat_deg"]),
            lon_deg=float(meta["lon_deg"]),
            span_km=float(meta["span_km"]),
            pixel_scale_m=float(meta["pixel_scale_m"]),
            image=np.load(img_file).astype(np.float32),
            lola_dem_m=np.load(dem_file).astype(np.float32),
            sun_vec=np.asarray(meta["sun_vec"], dtype=np.float32),
            sun_az_deg=float(meta["sun_az_deg"]),
            sun_el_deg=float(meta["sun_el_deg"]),
            imagery_source=str(meta["imagery_source"]),
            cache_hit=True,
            images=stack,
            sun_vecs=svs,
            view_sources=list(meta.get("view_sources", [meta["imagery_source"]])),
            view_weights=list(meta.get("view_weights", [1.0])),
            view_blur_sigmas=list(meta.get("view_blur_sigmas", [0.0])),
            view_azimuths_deg=list(meta.get("view_azimuths_deg", [float(meta["sun_az_deg"])])),
            albedo_prior=alb_p,
            az_spread_deg=float(meta.get("az_spread_deg", 0.0)),
            ode_coverage=meta.get("ode_coverage"),
            planet=p,
            dem_source=str(meta.get("dem_source", spec["dem_label"])),
        )

    radius_m = cfg.radius_km * 1000.0
    m_per_deg_lat = (math.pi / 180.0) * radius_m
    m_per_deg_lon = max(m_per_deg_lat * math.cos(math.radians(lat_c)), m_per_deg_lat * 0.06)
    dlat = (span * 1000.0) / m_per_deg_lat
    dlon = (span * 1000.0) / m_per_deg_lon

    lat_min = max(-89.5, lat_c - 0.5 * dlat)
    lat_max = min(89.5, lat_c + 0.5 * dlat)
    lon_lo_180 = max(-179.9, min(179.9 - dlon, lon_180 - 0.5 * dlon))
    lon_hi_180 = lon_lo_180 + dlon
    lon_lo_360 = lon_lo_180 % 360.0
    lon_hi_360 = lon_hi_180 % 360.0
    pixel_scale_m = (span * 1000.0) / float(size_px)

    if verbose:
        print(
            f"[GlobalPlanet:{p.upper()}] Streaming {spec['dem_label']} + {spec['primary_layer'][1]} "
            f"for ({lat_c:+.3f}°, {lon_360:.3f}°E) · {span:.1f} km ({pixel_scale_m:.1f} m/px)..."
        )

    # 1. Stream exact planetary metric elevation prior
    if p == "mercury":
        dem = fetch_mercury_messenger_dem_patch(lat_min, lat_max, lon_lo_180, lon_hi_180, out_size=size_px)
    else:
        dem = fetch_mars_mola_dem_patch(lat_min, lat_max, lon_lo_360, lon_hi_360, out_size=size_px)

    # 2. Primary planetary imagery view
    alb_lo = max(0.03, cfg.bond_albedo * 0.55)
    alb_hi = min(0.42, cfg.bond_albedo * 1.65)
    p_layer, p_label = spec["primary_layer"]
    img0_raw = fetch_planet_imagery_wms(p, lat_min, lat_max, lon_lo_180, lon_hi_180, layer=p_layer, size_px=size_px)
    img0 = _normalize_reflectance(img0_raw, lo=alb_lo, hi=alb_hi)
    sv0, az0, el0, _r2_0 = estimate_solar_direction_from_dem(img0, dem, pixel_scale_m, return_r2=True)

    views = [img0]
    sun_vecs = [sv0]
    view_sources = [p_label]
    view_weights = [1.0]
    view_blur_sigmas = [0.0]
    view_azimuths = [az0]
    albedo_prior: np.ndarray | None = None

    # 3. Complementary planetary views & colorized albedo anchor
    if multiview:
        for layer, label, weight, blur_sig in spec["aux_layers"]:
            try:
                raw_aux = fetch_planet_imagery_wms(p, lat_min, lat_max, lon_lo_180, lon_hi_180, layer=layer, size_px=size_px)
                if float(raw_aux.std()) < 0.02:
                    continue
                img_aux = _normalize_reflectance(raw_aux, lo=alb_lo, hi=alb_hi)
                sv_aux, az_aux, _el_aux, r2_aux = estimate_solar_direction_from_dem(
                    img_aux, dem, pixel_scale_m, return_r2=True
                )
                min_sep = min(_azimuth_diff_deg(az_aux, prev_az) for prev_az in view_azimuths)
                if r2_aux >= 0.05 and (min_sep >= 15.0 or r2_aux >= 0.22):
                    views.append(img_aux)
                    sun_vecs.append(sv_aux)
                    view_sources.append(label)
                    view_weights.append(float(weight))
                    view_blur_sigmas.append(float(blur_sig))
                    view_azimuths.append(float(az_aux))
            except Exception:
                continue

        try:
            raw_alb = fetch_planet_imagery_wms(
                p, lat_min, lat_max, lon_lo_180, lon_hi_180, layer=spec["albedo_layer"], size_px=size_px
            )
            if float(raw_alb.std()) >= 0.015:
                alb_norm = _normalize_reflectance(raw_alb, lo=alb_lo, hi=alb_hi)
                albedo_prior = _gaussian_blur_2d(torch.from_numpy(alb_norm), sigma_px=2.0).numpy().astype(np.float32)
        except Exception:
            albedo_prior = None

    az_spread = 0.0
    for i in range(len(view_azimuths)):
        for j in range(i + 1, len(view_azimuths)):
            az_spread = max(az_spread, _azimuth_diff_deg(view_azimuths[i], view_azimuths[j]))

    # 4. Optional live NASA ODE planetary archive coverage (Mars HiRISE/CTX, Mercury MDIS)
    ode_cov_dict: dict[str, Any] | None = None
    if query_ode:
        try:
            from lunarsfs.data.ode import query_ode_planetary_coverage

            cov = query_ode_planetary_coverage(p, lat_c, lon_360, radius_deg=max(0.08, 0.5 * dlat), timeout=8)
            if cov.get("ok"):
                ode_cov_dict = cov
        except Exception:
            ode_cov_dict = None

    stack_arr = np.stack(views, axis=0).astype(np.float32)
    svs_arr = np.stack(sun_vecs, axis=0).astype(np.float32)
    source_summary = (
        f"Multi-View ({' + '.join(s.split(' (')[0] for s in view_sources)}"
        + (f" + {spec['albedo_layer']}" if albedo_prior is not None else "")
        + ")"
        if len(views) > 1 or albedo_prior is not None
        else p_label
    )

    cdir.mkdir(parents=True, exist_ok=True)
    np.save(img_file, img0)
    np.save(stack_file, stack_arr)
    np.save(dem_file, dem)
    if albedo_prior is not None:
        np.save(alb_file, albedo_prior)
    meta_file.write_text(
        json.dumps(
            {
                "planet": p,
                "tile_id": tile_id,
                "lat_deg": lat_c,
                "lon_deg": lon_360,
                "span_km": span,
                "pixel_scale_m": pixel_scale_m,
                "sun_vec": sv0.tolist(),
                "sun_vecs": svs_arr.tolist(),
                "sun_az_deg": az0,
                "sun_el_deg": el0,
                "imagery_source": source_summary,
                "dem_source": spec["dem_label"],
                "view_sources": view_sources,
                "view_weights": view_weights,
                "view_blur_sigmas": view_blur_sigmas,
                "view_azimuths_deg": view_azimuths,
                "az_spread_deg": az_spread,
                "ode_coverage": ode_cov_dict,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return GlobalPlanetTile(
        tile_id=tile_id,
        lat_deg=lat_c,
        lon_deg=lon_360,
        span_km=span,
        pixel_scale_m=pixel_scale_m,
        image=img0,
        lola_dem_m=dem,
        sun_vec=sv0,
        sun_az_deg=az0,
        sun_el_deg=el0,
        imagery_source=source_summary,
        cache_hit=False,
        images=stack_arr,
        sun_vecs=svs_arr,
        view_sources=view_sources,
        view_weights=view_weights,
        view_blur_sigmas=view_blur_sigmas,
        view_azimuths_deg=view_azimuths,
        albedo_prior=albedo_prior,
        az_spread_deg=az_spread,
        ode_coverage=ode_cov_dict,
        planet=p,
        dem_source=spec["dem_label"],
    )


def solve_global_planet_tile(
    tile: GlobalPlanetTile,
    refine_steps: int = 40,
    neural_checkpoint: str | Path | None = None,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> dict[str, object]:
    """Reconstruct crisp planetary 3D topography for Moon, Mercury, or Mars via neural-physics SFS."""
    if tile.planet == "moon":
        return solve_global_moon_tile(
            tile,
            refine_steps=refine_steps,
            neural_checkpoint=neural_checkpoint,
            device=device,
            verbose=verbose,
        )

    cfg = get_planet_config(tile.planet)
    dev = torch.device(device)
    t0 = time.perf_counter()

    ckpt_candidates = [
        Path(neural_checkpoint) if neural_checkpoint is not None else None,
        Path("outputs/neural_prior/solar_unet_v1.pt"),
        Path(__file__).resolve().parent.parent.parent / "outputs" / "neural_prior" / "solar_unet_v1.pt",
    ]
    ckpt = next((p for p in ckpt_candidates if p is not None and p.exists()), None)
    model = load_neural_prior(ckpt, device=dev) if ckpt is not None else SolarConditionedUNet(base_ch=32).to(dev)

    stack_np, svs_np, view_weights, view_blurs = tile.get_multiview_stack()
    imgs_t = torch.from_numpy(stack_np).to(dev)
    svs_t = torch.from_numpy(svs_np).to(dev)
    dem_t = torch.from_numpy(tile.lola_dem_m).to(dev)
    alb_prior_t = torch.from_numpy(tile.albedo_prior).to(dev) if tile.albedo_prior is not None else None

    # Scale imagery gently into lunar-like reflectance range for zero-shot SolarConditionedUNet transfer
    scale_to_lunar = 0.12 / max(cfg.bond_albedo, 0.03)
    model.eval()
    t_nn = time.perf_counter()
    with torch.no_grad():
        h_nn, alb_nn_l, sig_nn = model(
            (imgs_t * scale_to_lunar).clamp(0.01, 0.50),
            svs_t,
            dem_t,
            pixel_scale=tile.pixel_scale_m,
        )
    neural_sec = time.perf_counter() - t_nn
    alb_nn = (alb_nn_l / scale_to_lunar).clamp(0.03, 0.45)
    init_alb = 0.50 * alb_nn + 0.50 * alb_prior_t if alb_prior_t is not None else alb_nn

    if refine_steps > 0:
        grid = MultiResHeightAlbedoGrid(
            base_height=h_nn.detach(),
            init_albedo=float(init_alb.mean().clamp(0.04, 0.40).item()),
        ).to(dev)
        k_views = imgs_t.shape[0]
        log_gain = torch.zeros(k_views, device=dev, requires_grad=True)
        # Positive atmospheric sky-ambient term for dusty Mars vs near-zero on airless Mercury
        sky_init = cfg.ambient_sky_frac * cfg.bond_albedo if cfg.has_atmosphere else 0.0
        sky_ambient = torch.full((k_views,), sky_init, device=dev, requires_grad=True)

        lr = 0.035 * max(1.0, min(tile.pixel_scale_m / 2.0, 25.0))
        opt = torch.optim.Adam(
            [
                {"params": grid.parameters(), "lr": lr},
                {"params": [log_gain, sky_ambient], "lr": 0.015},
            ]
        )
        w_sum = max(sum(view_weights), 1e-6)
        w_norm = [w / w_sum for w in view_weights]
        nadir_view = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=svs_t.dtype)

        for _ in range(refine_steps):
            opt.zero_grad()
            h_pred, a_pred = grid()
            nrm = height_to_normals(h_pred, pixel_scale=tile.pixel_scale_m)
            gains = torch.exp(log_gain.clamp(-0.6, 0.6))
            amb = sky_ambient.clamp(min=0.0, max=0.15) if cfg.has_atmosphere else sky_ambient.clamp(-0.04, 0.04)
            ren_all = lunar_lambert_reflectance(nrm, a_pred, svs_t, nadir_view)

            loss_photo = torch.tensor(0.0, device=dev)
            for k in range(k_views):
                ren_k = gains[k] * ren_all[k] + amb[k]
                if view_blurs[k] >= 0.6:
                    ren_k = _gaussian_blur_2d(ren_k, sigma_px=view_blurs[k])
                loss_photo = loss_photo + w_norm[k] * F.smooth_l1_loss(ren_k, imgs_t[k], beta=0.02)

            dh_low = _gaussian_blur_2d(h_pred - dem_t, sigma_px=3.5)
            loss_prior = (dh_low ** 2).mean()
            gx_h = h_pred[:, 1:] - h_pred[:, :-1]
            gy_h = h_pred[1:, :] - h_pred[:-1, :]
            loss_smooth_h = (gx_h ** 2).mean() + (gy_h ** 2).mean()
            gx_a = a_pred[:, 1:] - a_pred[:, :-1]
            gy_a = a_pred[1:, :] - a_pred[:-1, :]
            loss_smooth_a = (gx_a ** 2).mean() + (gy_a ** 2).mean()
            loss_alb_prior = F.mse_loss(a_pred, alb_prior_t) if alb_prior_t is not None else torch.tensor(0.0, device=dev)
            loss_cal = 0.05 * (log_gain ** 2).mean() + 0.05 * ((sky_ambient - sky_init) ** 2).mean()

            # Scale smoothness weight inversely with pixel_scale^2 so large 100-150 m/px craters retain crisp relief
            s_norm = (20.0 / max(tile.pixel_scale_m, 1.0)) ** 2
            loss = (
                loss_photo
                + 1.5e-4 * s_norm * loss_prior
                + 4e-5 * s_norm * loss_smooth_h
                + 2.5e-2 * loss_smooth_a
                + 0.18 * loss_alb_prior
                + loss_cal
            )
            loss.backward()
            opt.step()

        with torch.no_grad():
            h_ref, a_ref = grid()
            h_ref, a_ref = h_ref.detach(), a_ref.detach()
            nrm_f = height_to_normals(h_ref, pixel_scale=tile.pixel_scale_m)
            gains_f = torch.exp(log_gain.clamp(-0.6, 0.6))
            amb_f = sky_ambient.clamp(min=0.0, max=0.15) if cfg.has_atmosphere else sky_ambient.clamp(-0.04, 0.04)
            ren_all_f = lunar_lambert_reflectance(nrm_f, a_ref, svs_t, nadir_view)
            resid_acc = torch.zeros_like(h_ref)
            psnr_views = []
            for k in range(k_views):
                ren_k = gains_f[k] * ren_all_f[k] + amb_f[k]
                if view_blurs[k] >= 0.6:
                    ren_k = _gaussian_blur_2d(ren_k, sigma_px=view_blurs[k])
                resid_acc = resid_acc + w_norm[k] * (ren_k - imgs_t[k]).abs()
                mse_k = float(((ren_k - imgs_t[k]) ** 2).mean().item())
                psnr_views.append(float(-10.0 * math.log10(max(mse_k, 1e-8))))
            sig_ref = (0.4 * sig_nn + resid_acc * tile.pixel_scale_m * 0.45).clamp(min=0.5)
            primary_psnr = psnr_views[0]
    else:
        h_ref, a_ref, sig_ref, primary_psnr = h_nn, init_alb, sig_nn, 0.0

    elapsed = time.perf_counter() - t0
    dz = (h_ref - dem_t).detach()
    dz_rms = float(torch.sqrt((dz * dz).mean()).item())
    if verbose:
        az_list = ", ".join(f"{a:.0f}°" for a in (tile.view_azimuths_deg or [tile.sun_az_deg]))
        ode_note = f" | ODE: {tile.ode_coverage['summary']}" if tile.ode_coverage else ""
        print(
            f"[GlobalPlanet:{tile.planet.upper()}] Reconstructed {tile.tile_id} ({imgs_t.shape[0]} view(s), "
            f"Δaz={tile.az_spread_deg:.0f}°, az=[{az_list}]) in {elapsed:.2f}s (neural {neural_sec*1000:.0f} ms) | "
            f"sub-DEM RMS={dz_rms:.1f} m | PSNR={primary_psnr:.2f} dB{ode_note}"
        )
    return {
        "height_mean": h_ref,
        "height_std": sig_ref,
        "albedo_mean": a_ref,
        "height_lola": dem_t,
        "neural_time_ms": neural_sec * 1000.0,
        "elapsed_sec": elapsed,
        "sub_lola_rms_m": dz_rms,
        "num_views": int(imgs_t.shape[0]),
        "az_spread_deg": float(tile.az_spread_deg),
        "primary_psnr_db": float(primary_psnr),
        "has_albedo_anchor": bool(tile.albedo_prior is not None),
    }
