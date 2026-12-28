"""Real NASA KPLO ShadowCam (PSR) + NASA PGDA 10 m/px South Pole LOLA DEM streamer.

Streams multi-azimuth ShadowCam Cloud-Optimized GeoTIFFs (`*_map_raw.tif`) covering
Shackleton Crater's permanently shadowed floor alongside:
1. A macro 28 km × 28 km LOLA DEM of the entire Shackleton Crater bowl & 4.2 km rim walls
   (used to compute exact physical 1-bounce secondary illumination from sunlit crater walls).
2. A local 10 m/px LOLA DEM prior and official NASA `LPSR` Permanently Shadowed Region mask
   reprojected onto the exact 2.0 m/px South Polar Stereographic target grid.
"""

from __future__ import annotations

import json
import math
import os
import ssl
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from lunarsfs.data.nasa import GeoMetadata
from lunarsfs.physics.ephemeris import subsolar_selenographic


ODE_API_BASE = "https://oderest.rsl.wustl.edu/live2/"
LOLA_10M_SP_URL = "https://pgda.gsfc.nasa.gov/data/LOLA_20mpp/LDEM_83S_10MPP_ADJ.TIF"
LOLA_20M_SP_URL = "https://pgda.gsfc.nasa.gov/data/LOLA_20mpp/LDEM_80S_20MPP_ADJ.TIF"
LOLA_60M_SP_URL = "https://pgda.gsfc.nasa.gov/data/LOLA_20mpp/LDEM_60S_60MPP_ADJ.TIF"
LOLA_PSR_SP_URL = "https://pgda.gsfc.nasa.gov/data/LOLA_20mpp/LPSR_80S_20MPP_ADJ.TIF"

# Shackleton Crater permanently shadowed floor center in South Polar Stereographic (m)
SHACKLETON_FLOOR_LAT = -89.67
SHACKLETON_FLOOR_LON = 129.78


@dataclass
class RealShadowCamPSRData:
    """Loaded real NASA ShadowCam PSR stack + macro Shackleton crater wall DEM."""

    site_name: str
    pixel_scale: float                  # meters / pixel (2.0 m/px)
    macro_pixel_scale: float            # meters / pixel (200 m/px)
    center_xy_m: tuple[float, float]    # target center (X, Y) in South Polar Stereographic
    height_lola: torch.Tensor           # (H, W) local 10 m/px LOLA prior (m, datum-centered)
    psr_mask: torch.Tensor              # (H, W) bool official NASA LPSR mask
    macro_dem: torch.Tensor             # (Hm, Wm) 28 km Shackleton Crater DEM (m, same datum)
    macro_origin_xy_m: tuple[float, float]  # (left_m, top_m) of macro_dem
    train_images: torch.Tensor          # (N_train, H, W) calibrated ShadowCam radiance
    train_meta: list[dict[str, object]]
    test_images: torch.Tensor           # (N_test, H, W) held-out real ShadowCam views
    test_meta: list[dict[str, object]]
    geo: GeoMetadata


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        os.environ.setdefault("CURL_CA_BUNDLE", certifi.where())
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def polar_sun_vector_sp(obs_time_utc: str, target_lat_deg: float, target_lon_deg: float) -> tuple[list[float], float, float, float]:
    """Return sun unit vector (sx, sy, sz) in South Polar Stereographic (+X=90°E, +Y=0°E, +Z=Up).

    Also returns (subsolar_lon_deg, subsolar_lat_deg, local_elevation_deg).
    """
    dt = datetime.fromisoformat(obs_time_utc.strip().replace("Z", "+00:00"))
    sub_lat, sub_lon = subsolar_selenographic(dt)

    phi = math.radians(target_lat_deg)
    lam = math.radians(target_lon_deg)
    phi_s = math.radians(sub_lat)
    lam_s = math.radians(sub_lon)

    # Local solar elevation at target (lat, lon)
    sin_el = math.sin(phi) * math.sin(phi_s) + math.cos(phi) * math.cos(phi_s) * math.cos(lam_s - lam)
    el_rad = math.asin(max(-1.0, min(1.0, sin_el)))
    cos_el = math.cos(el_rad)

    # Horizontal sun direction in South Polar Stereographic (+X = 90°E, +Y = 0°E)
    sx = cos_el * math.sin(lam_s)
    sy = cos_el * math.cos(lam_s)
    sz = math.sin(el_rad)
    norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    return [sx / norm, sy / norm, sz / norm], float(sub_lon), float(sub_lat), float(math.degrees(el_rad))


def fetch_polar_shadowcam_stack(
    center_lat: float = SHACKLETON_FLOOR_LAT,
    center_lon: float = SHACKLETON_FLOOR_LON,
    cache_dir: str | Path | None = None,
    size_px: int = 160,
    pixel_scale: float = 2.0,
    max_views: int = 8,
    macro_extent_m: float = 64000.0,
    macro_size_px: int = 160,
    site_name: str | None = None,
    verbose: bool = True,
) -> Path:
    """Stream real multi-azimuth NASA ShadowCam COGs + NASA PGDA LOLA DEM for any South Pole PSR.

    Supports any coordinate with `center_lat <= -80.0°` (uses 10 m/px LOLA inside `-83°S`,
    20 m/px LOLA for `-83°S..-80°S`, plus the 60 m/px macro crater DEM and official LPSR mask).
    """
    import certifi
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, transform, transform_bounds
    from rasterio.windows import Window
    from rasterio.windows import from_bounds as window_from_bounds

    if center_lat > -80.0:
        raise ValueError(
            f"ShadowCam South Pole PSR streaming requires center_lat <= -80.0° (got {center_lat:.3f}°)."
        )

    lon_360 = float(center_lon) % 360.0
    slug = f"psr_S{abs(center_lat):.3f}_E{lon_360:.3f}".replace(".", "p")
    cache_path = Path(cache_dir) if cache_dir is not None else Path("data") / slug
    manifest_path = cache_path / "manifest.json"
    if manifest_path.exists():
        if verbose:
            print(f"Using cached real NASA ShadowCam stack at {manifest_path}")
        return manifest_path

    cache_path.mkdir(parents=True, exist_ok=True)
    ctx = _ssl_context()

    gdal_env = rasterio.Env(
        CURL_CA_BUNDLE=certifi.where(),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_MULTIRANGE="NO",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        VSI_CACHE="TRUE",
    )

    label = site_name or f"South Pole PSR ({center_lat:.3f}°, {lon_360:.2f}°E) — Real NASA ShadowCam"
    micro_lola_url = LOLA_10M_SP_URL if center_lat <= -83.1 else LOLA_20M_SP_URL
    micro_lola_label = "10 m/px" if center_lat <= -83.1 else "20 m/px"

    # 1. Open NASA PGDA South Pole LOLA DEM to lock canonical South Polar Stereographic CRS
    if verbose:
        print(
            f"Streaming NASA PGDA {micro_lola_label} South Pole LOLA DEM for {label} "
            f"(macro {macro_extent_m / 1000:.0f} km bowl + local floor)..."
        )

    moon_geog = (
        'GEOGCS["Moon",DATUM["D_Moon",SPHEROID["Moon",1737400,0]],'
        'PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]]'
    )

    with gdal_env, rasterio.open("/vsicurl/" + micro_lola_url) as lola_src:
        sp_crs = lola_src.crs
        sp_crs_wkt = sp_crs.to_wkt()
        xs, ys = transform(moon_geog, sp_crs, [lon_360], [center_lat])
        cx, cy = float(xs[0]), float(ys[0])

        half_micro = 0.5 * size_px * pixel_scale
        left, right = cx - half_micro, cx + half_micro
        bottom, top = cy - half_micro, cy + half_micro
        micro_transform = from_bounds(left, bottom, right, top, size_px, size_px)

        # Read integer pixel window from LOLA DEM and bicubic-upsample in PyTorch
        win_f = window_from_bounds(left, bottom, right, top, transform=lola_src.transform)
        win_int = Window(
            int(math.floor(win_f.col_off)) - 2,
            int(math.floor(win_f.row_off)) - 2,
            int(math.ceil(win_f.width)) + 4,
            int(math.ceil(win_f.height)) + 4,
        )
        lola_raw_micro = lola_src.read(1, window=win_int).astype(np.float32)
        t_m = torch.from_numpy(lola_raw_micro).unsqueeze(0).unsqueeze(0)
        lola_micro = (
            torch.nn.functional.interpolate(t_m, size=(size_px, size_px), mode="bicubic", align_corners=True)[0, 0]
            .numpy()
            .astype(np.float32)
        )

    # Read macro 28 km x 28 km crater bowl DEM from fast 60 m/px PGDA LOLA mosaic
    half_macro = 0.5 * macro_extent_m
    m_left, m_right = cx - half_macro, cx + half_macro
    m_bottom, m_top = cy - half_macro, cy + half_macro
    macro_transform = from_bounds(m_left, m_bottom, m_right, m_top, macro_size_px, macro_size_px)
    with gdal_env, rasterio.open("/vsicurl/" + LOLA_60M_SP_URL) as msrc:
        mw_f = window_from_bounds(m_left, m_bottom, m_right, m_top, transform=msrc.transform)
        mw_int = Window(
            int(math.floor(mw_f.col_off)),
            int(math.floor(mw_f.row_off)),
            int(math.ceil(mw_f.width)),
            int(math.ceil(mw_f.height)),
        )
        lola_raw_macro = msrc.read(1, window=mw_int).astype(np.float32)
        t_M = torch.from_numpy(lola_raw_macro).unsqueeze(0).unsqueeze(0)
        lola_macro = (
            torch.nn.functional.interpolate(t_M, size=(macro_size_px, macro_size_px), mode="area")[0, 0]
            .numpy()
            .astype(np.float32)
        )

    # Shift both micro and macro DEMs to a shared local datum (floor mean = 0 m)
    valid_m = np.isfinite(lola_micro) & (lola_micro > -1e20)
    if not np.all(valid_m):
        lola_micro = np.where(valid_m, lola_micro, float(np.median(lola_micro[valid_m])))
    datum_offset_m = float(lola_micro.mean())
    lola_micro_rel = (lola_micro - datum_offset_m).astype(np.float32)

    valid_M = np.isfinite(lola_macro) & (lola_macro > -1e20)
    if not np.all(valid_M):
        lola_macro = np.where(valid_M, lola_macro, datum_offset_m)
    lola_macro_rel = (lola_macro - datum_offset_m).astype(np.float32)

    if verbose:
        print(
            f"  Target center: X={cx:.1f} m, Y={cy:.1f} m | "
            f"Macro wall height above floor: +{lola_macro_rel.max():.0f} m"
        )

    # 2. Stream official NASA LOLA PSR mask (LPSR_80S_20MPP_ADJ.TIF)
    psr_arr = np.ones((size_px, size_px), dtype=np.float32)
    try:
        with gdal_env, rasterio.open("/vsicurl/" + LOLA_PSR_SP_URL) as psr_src:
            p_bounds = transform_bounds(sp_crs, psr_src.crs, left, bottom, right, top)
            p_win = window_from_bounds(*p_bounds, transform=psr_src.transform)
            psr_raw = psr_src.read(
                1,
                window=p_win,
                out_shape=(size_px, size_px),
                resampling=Resampling.nearest,
                boundless=True,
                fill_value=1,
            )
            psr_arr = (psr_raw > 0).astype(np.float32)
        if verbose:
            print(f"  Official NASA LPSR coverage over target patch: {100.0 * psr_arr.mean():.1f}% permanently shadowed")
    except Exception as exc:
        if verbose:
            print(f"  Warning: could not fetch LPSR mask ({exc}); assuming PSR floor.")

    # Save LOLA micro, macro, and PSR GeoTIFFs
    for fname, arr, tf in (
        ("lola_micro.tif", lola_micro_rel, micro_transform),
        ("lola_macro.tif", lola_macro_rel, macro_transform),
        ("nasa_psr_mask.tif", psr_arr, micro_transform),
    ):
        with rasterio.open(
            cache_path / fname,
            "w",
            driver="GTiff",
            height=arr.shape[0],
            width=arr.shape[1],
            count=1,
            dtype="float32",
            crs=sp_crs_wkt,
            transform=tf,
        ) as dst:
            dst.write(arr, 1)

    # 3. Query NASA PDS ODE tightly around target patch (scale dlon by 1/cos(lat))
    if verbose:
        print(f"Querying NASA PDS ODE for multi-azimuth KPLO ShadowCam observations at ({center_lat:.3f}°, {lon_360:.2f}°E)...")
    dlon = min(15.0, max(0.08, 0.015 / max(math.cos(math.radians(center_lat)), 0.005)))
    wlon = max(0.0, lon_360 - dlon)
    elon = min(360.0, lon_360 + dlon)
    ode_url = (
        f"{ODE_API_BASE}?target=moon&query=product&results=mf&output=JSON"
        f"&ihid=KPLO&iid=ShadowCam&pt=CAL"
        f"&minlat={max(-90.0, center_lat - 0.015):.4f}&maxlat={min(-79.9, center_lat + 0.015):.4f}"
        f"&westernlon={wlon:.2f}&easternlon={elon:.2f}&limit=400"
    )
    ode_data = json.loads(urllib.request.urlopen(ode_url, timeout=30, context=ctx).read().decode())
    prods = ode_data.get("ODEResults", {}).get("Products", {})
    prods = prods.get("Product", []) if isinstance(prods, dict) else []
    if isinstance(prods, dict):
        prods = [prods]

    candidates: list[dict[str, object]] = []
    for p in prods:
        obs_time = str(p.get("Observation_time") or p.get("UTC_start_time") or "")
        if not obs_time:
            continue
        pf = p.get("Product_files", {}).get("Product_file", [])
        if isinstance(pf, dict):
            pf = [pf]
        tif_url = next(
            (str(f.get("URL")) for f in pf if str(f.get("URL", "")).lower().endswith("_map_raw.tif")),
            None,
        )
        if not tif_url:
            continue
        sun_vec, sub_lon, sub_lat, el_deg = polar_sun_vector_sp(obs_time, center_lat, lon_360)
        obs_id = Path(tif_url).name.replace("_map_raw.tif", "")
        candidates.append(
            {
                "obs_id": obs_id,
                "url": tif_url,
                "obs_time": obs_time,
                "sun_vec_sp": sun_vec,
                "subsolar_lon_deg": sub_lon,
                "subsolar_lat_deg": sub_lat,
                "local_el_deg": el_deg,
                "ode_incidence": float(p.get("Incidence_angle") or (90.0 - el_deg)),
            }
        )

    # Sort into 12 azimuth bins (30 deg each), preferring Southern summer views
    bins: dict[int, list[dict[str, object]]] = {b: [] for b in range(12)}
    for c in candidates:
        b = int(((float(c["subsolar_lon_deg"]) + 180.0) % 360.0) // 30.0)
        bins[b].append(c)
    for b in bins:
        bins[b].sort(key=lambda c: float(c["subsolar_lat_deg"]))

    ordered: list[dict[str, object]] = []
    max_depth = max((len(v) for v in bins.values()), default=0)
    for depth in range(max_depth):
        for b in range(12):
            if depth < len(bins[b]):
                ordered.append(bins[b][depth])

    if verbose:
        nonempty = sum(1 for v in bins.values() if v)
        print(f"Found {len(candidates)} ShadowCam COGs across {nonempty}/12 azimuth bins. Streaming {pixel_scale:.1f} m/px cutouts...")

    saved_views: list[dict[str, object]] = []
    used_bins: dict[int, int] = {}

    for cand in ordered:
        if len(saved_views) >= max_views:
            break
        b = int(((float(cand["subsolar_lon_deg"]) + 180.0) % 360.0) // 30.0)
        if used_bins.get(b, 0) >= 2:
            continue

        obs_id = str(cand["obs_id"])
        tif_name = f"{obs_id}.tif"
        tif_path = cache_path / tif_name

        if tif_path.exists():
            with rasterio.open(tif_path) as existing:
                dst_arr = existing.read(1).astype(np.float32)
        else:
            try:
                with gdal_env, rasterio.open("/vsicurl/" + str(cand["url"])) as src:
                    src_bounds = transform_bounds(sp_crs, src.crs, left, bottom, right, top)
                    if (
                        src_bounds[2] <= src.bounds.left
                        or src_bounds[0] >= src.bounds.right
                        or src_bounds[3] <= src.bounds.bottom
                        or src_bounds[1] >= src.bounds.top
                    ):
                        continue

                    dst_arr = np.full((size_px, size_px), np.nan, dtype=np.float32)
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=dst_arr,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=src.nodata,
                        dst_transform=micro_transform,
                        dst_crs=sp_crs,
                        dst_nodata=np.nan,
                        resampling=Resampling.bilinear,
                    )
            except Exception as exc:
                if verbose:
                    print(f"  Warning: skipping {obs_id} ({exc})")
                time.sleep(0.5)
                continue

            valid = np.isfinite(dst_arr) & (dst_arr > 0.001) & (dst_arr < 1.5)
            valid_frac = float(valid.mean())
            if valid_frac < 0.99:
                if verbose:
                    print(f"  Skipping {obs_id} (valid PSR coverage {valid_frac*100:.1f}%)")
                continue

            if not np.all(valid):
                dst_arr = np.where(valid, dst_arr, float(np.median(dst_arr[valid])))

            med_val = float(np.median(dst_arr))
            std_val = float(np.std(dst_arr))
            if med_val < 0.008 or std_val / max(med_val, 1e-6) < 0.03:
                if verbose:
                    print(f"  Skipping {obs_id} (low bounce-light SNR: med={med_val:.4f}, std={std_val:.4f})")
                continue

            with rasterio.open(
                tif_path,
                "w",
                driver="GTiff",
                height=size_px,
                width=size_px,
                count=1,
                dtype="float32",
                crs=sp_crs_wkt,
                transform=micro_transform,
            ) as dst:
                dst.write(dst_arr, 1)

        used_bins[b] = used_bins.get(b, 0) + 1
        saved_views.append(
            {
                "obs_id": obs_id,
                "file": tif_name,
                "obs_time": cand["obs_time"],
                "sun_vec_sp": cand["sun_vec_sp"],
                "subsolar_lon_deg": round(float(cand["subsolar_lon_deg"]), 2),
                "subsolar_lat_deg": round(float(cand["subsolar_lat_deg"]), 2),
                "local_el_deg": round(float(cand["local_el_deg"]), 2),
                "median_radiance": round(float(np.median(dst_arr)), 5),
                "std_radiance": round(float(np.std(dst_arr)), 5),
            }
        )
        if verbose:
            print(
                f"  Saved {obs_id}: subsol_lon={cand['subsolar_lon_deg']:+6.1f}°, "
                f"subsol_lat={cand['subsolar_lat_deg']:+5.2f}°, "
                f"med_rad={float(np.median(dst_arr)):.4f} (std={float(np.std(dst_arr)):.4f})"
            )
        time.sleep(0.35)

    if len(saved_views) < 4:
        raise RuntimeError(
            f"Only retrieved {len(saved_views)} valid ShadowCam views at ({center_lat:.3f}°, {lon_360:.2f}°E) (need >= 4)."
        )

    saved_views.sort(key=lambda v: float(v["subsolar_lon_deg"]))

    manifest = {
        "site_name": label,
        "source": f"NASA/KARI KPLO ShadowCam PDS4 CAL COGs + NASA PGDA LOLA {micro_lola_label} South Pole DEM",
        "center_lat": center_lat,
        "center_lon": lon_360,
        "center_xy_m": [cx, cy],
        "pixel_scale_m": pixel_scale,
        "size_px": size_px,
        "macro_extent_m": macro_extent_m,
        "macro_size_px": macro_size_px,
        "macro_pixel_scale_m": macro_extent_m / macro_size_px,
        "macro_origin_xy_m": [m_left, m_top],
        "datum_offset_m": datum_offset_m,
        "crs_wkt": sp_crs_wkt,
        "transform": list(micro_transform)[:6],
        "lola_micro": "lola_micro.tif",
        "lola_macro": "lola_macro.tif",
        "psr_mask": "nasa_psr_mask.tif",
        "views": saved_views,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if verbose:
        print(f"Cached real NASA ShadowCam PSR stack ({len(saved_views)} views) -> {manifest_path}")
    return manifest_path


def fetch_shackleton_shadowcam_stack(
    cache_dir: str | Path = "data/shackleton_psr",
    center_lat: float = SHACKLETON_FLOOR_LAT,
    center_lon: float = SHACKLETON_FLOOR_LON,
    size_px: int = 160,
    pixel_scale: float = 2.0,
    max_views: int = 8,
    macro_extent_m: float = 28000.0,
    macro_size_px: int = 140,
    verbose: bool = True,
) -> Path:
    """Convenience wrapper streaming Shackleton Crater's permanently shadowed floor."""
    return fetch_polar_shadowcam_stack(
        center_lat=center_lat,
        center_lon=center_lon,
        cache_dir=cache_dir,
        size_px=size_px,
        pixel_scale=pixel_scale,
        max_views=max_views,
        macro_extent_m=macro_extent_m,
        macro_size_px=macro_size_px,
        site_name="Shackleton Crater Floor — Real NASA ShadowCam PSR",
        verbose=verbose,
    )


def load_shadowcam_psr_stack(
    manifest_path: str | Path,
    holdout_indices: list[int] | None = None,
    device: torch.device | str = "cpu",
) -> RealShadowCamPSRData:
    """Load a cached real ShadowCam PSR stack + macro Shackleton wall DEM."""
    import rasterio

    manifest_path = Path(manifest_path)
    base_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    device = torch.device(device)

    with rasterio.open(base_dir / manifest["lola_micro"]) as src:
        lola_micro = torch.from_numpy(src.read(1).astype(np.float32)).to(device)
    with rasterio.open(base_dir / manifest["lola_macro"]) as src:
        lola_macro = torch.from_numpy(src.read(1).astype(np.float32)).to(device)
    with rasterio.open(base_dir / manifest["psr_mask"]) as src:
        psr_mask = torch.from_numpy((src.read(1) > 0.5)).to(device)

    views_meta = manifest["views"]
    n_total = len(views_meta)
    if holdout_indices is None:
        # Hold out 2 opposite-side azimuth views (e.g., 1/4 and 3/4 around the circle)
        if n_total >= 6:
            holdout_indices = [n_total // 4, (3 * n_total) // 4]
        else:
            holdout_indices = [n_total // 2]
    holdout_set = set(holdout_indices)

    train_imgs, test_imgs = [], []
    train_meta, test_meta = [], []
    for i, v in enumerate(views_meta):
        with rasterio.open(base_dir / v["file"]) as src:
            arr = torch.from_numpy(src.read(1).astype(np.float32)).to(device)
        if i in holdout_set:
            test_imgs.append(arr)
            test_meta.append(v)
        else:
            train_imgs.append(arr)
            train_meta.append(v)

    tf = manifest.get("transform")
    geo = GeoMetadata(
        crs_wkt=manifest.get("crs_wkt"),
        transform=tuple(tf) if tf is not None else None,
        center_lat=manifest.get("center_lat"),
        center_lon=manifest.get("center_lon"),
        site_name=manifest.get("site_name", "Shackleton Crater PSR"),
    )

    return RealShadowCamPSRData(
        site_name=manifest["site_name"],
        pixel_scale=float(manifest["pixel_scale_m"]),
        macro_pixel_scale=float(manifest["macro_pixel_scale_m"]),
        center_xy_m=(float(manifest["center_xy_m"][0]), float(manifest["center_xy_m"][1])),
        height_lola=lola_micro,
        psr_mask=psr_mask,
        macro_dem=lola_macro,
        macro_origin_xy_m=(float(manifest["macro_origin_xy_m"][0]), float(manifest["macro_origin_xy_m"][1])),
        train_images=torch.stack(train_imgs, dim=0),
        train_meta=train_meta,
        test_images=torch.stack(test_imgs, dim=0),
        test_meta=test_meta,
        geo=geo,
    )
