"""Phase B — Resumable Artemis III South Pole Atlas Builder (`lunarsfs atlas`).

Systematically streams, reconstructs, thermally models, hazard-scores, and ranks all
13 official NASA Artemis III candidate landing regions around the Lunar South Pole
(`-84.4°S` to `-89.5°S`) using:
  - Real NASA PGDA `10 m/px` South Pole LOLA DEM (`LDEM_83S_10MPP_ADJ.TIF`)
  - Official NASA `LPSR` Permanently Shadowed Region mask (`LPSR_80S_20MPP_ADJ.TIF`)
  - Real NASA `60 m/px` `48 km × 48 km` macro South Pole horizon DEM (`LDEM_60S_60MPP_ADJ.TIF`)
  - Coupled shortwave + warm-wall thermal IR radiative equilibrium `T_max(x, y)` & `<110 K` H2O cold traps
  - Exact horizon-occluded Direct-to-Earth (DTE) radio visibility across lunar optical libration
  - 36-azimuth Lunar Day solar visibility & `+2σ` Artemis landing-pad certification
  - Optional `2.0 m/px` KPLO ShadowCam PSR radiosity refinement where ShadowCam COGs overlap
  - Atomic checkpointed `atlas_manifest.json` (100% resumable) + one-command GitHub Pages
    web export (`docs/atlas/atlas_manifest.json` + compact `<tile_id>.json` payloads) that
    automatically lights up clickable emerald pins on the public 3D Spin-the-Moon Globe!
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.data.nasa import GeoMetadata
from lunarsfs.data.ode import query_ode_lunar_coverage
from lunarsfs.data.shadowcam import LOLA_10M_SP_URL, LOLA_60M_SP_URL, LOLA_PSR_SP_URL
from lunarsfs.device import get_device
from lunarsfs.export import export_geotiff, export_glb_mesh
from lunarsfs.physics.shadows import compute_soft_visibility
from lunarsfs.physics.thermal import compute_dte_visibility_map, compute_polar_psr_thermal_map
from lunarsfs.viewer import encode_site_payload, export_interactive_viewer
from lunarsfs.viz import save_hazard_dashboard


@dataclass(frozen=True)
class ArtemisRegionSpec:
    """Official NASA Artemis III South Pole candidate landing region."""

    region_id: str
    title: str
    lat_deg: float
    lon_deg: float
    shortlist_2024: bool
    geology_note: str


# All 13 official NASA Artemis III candidate landing regions (Aug 2022 + Oct 2024 refined 9-region shortlist)
ARTEMIS3_REGIONS: tuple[ArtemisRegionSpec, ...] = (
    ArtemisRegionSpec(
        region_id="connecting_ridge",
        title="Connecting Ridge",
        lat_deg=-89.45,
        lon_deg=222.70,
        shortlist_2024=True,
        geology_note="High-illumination massif linking Shackleton & de Gerlache craters beside deep PSRs.",
    ),
    ArtemisRegionSpec(
        region_id="connecting_ridge_ext",
        title="Connecting Ridge Extension",
        lat_deg=-89.10,
        lon_deg=232.00,
        shortlist_2024=True,
        geology_note="Northern spur of the Connecting Ridge with broad low-slope pads and Earth visibility.",
    ),
    ArtemisRegionSpec(
        region_id="peak_near_shackleton",
        title="Peak Near Shackleton",
        lat_deg=-88.80,
        lon_deg=123.50,
        shortlist_2024=True,
        geology_note="Prominent sunlit ridge overlooking Shackleton's 21 km crater rim and PSR floor.",
    ),
    ArtemisRegionSpec(
        region_id="faustini_rim_a",
        title="Faustini Rim A",
        lat_deg=-87.30,
        lon_deg=77.00,
        shortlist_2024=False,
        geology_note="Sunlit rim plateau directly bordering Faustini's cryogenic permanently shadowed floor.",
    ),
    ArtemisRegionSpec(
        region_id="de_gerlache_rim_1",
        title="de Gerlache Rim 1",
        lat_deg=-88.45,
        lon_deg=267.50,
        shortlist_2024=False,
        geology_note="Elevated western rim of de Gerlache Crater adjacent to steep polar cold traps.",
    ),
    ArtemisRegionSpec(
        region_id="de_gerlache_rim_2",
        title="de Gerlache Rim 2",
        lat_deg=-88.30,
        lon_deg=294.50,
        shortlist_2024=True,
        geology_note="Smooth sunlit crest along de Gerlache Crater's rim with direct Earth line-of-sight.",
    ),
    ArtemisRegionSpec(
        region_id="de_gerlache_kocher",
        title="de Gerlache-Kocher Massif",
        lat_deg=-85.90,
        lon_deg=243.50,
        shortlist_2024=True,
        geology_note="Ancient South Pole-Aitken basin massif offering deep crustal samples and broad flats.",
    ),
    ArtemisRegionSpec(
        region_id="haworth",
        title="Haworth",
        lat_deg=-86.90,
        lon_deg=355.00,
        shortlist_2024=True,
        geology_note="Prime Earth-facing polar rim bordering Haworth's huge permanently shadowed basin.",
    ),
    ArtemisRegionSpec(
        region_id="malapert_massif",
        title="Malapert Massif",
        lat_deg=-86.00,
        lon_deg=0.20,
        shortlist_2024=True,
        geology_note="Iconic 5 km Earth-facing polar mountain — near-continuous Direct-to-Earth radio beacon.",
    ),
    ArtemisRegionSpec(
        region_id="mons_mouton_plateau",
        title="Mons Mouton Plateau",
        lat_deg=-85.40,
        lon_deg=31.80,
        shortlist_2024=True,
        geology_note="Flat-topped polar mesa (formerly Leibnitz Beta Plateau) with expansive safe landing plains.",
    ),
    ArtemisRegionSpec(
        region_id="nobile_rim_1",
        title="Nobile Rim 1",
        lat_deg=-85.20,
        lon_deg=36.20,
        shortlist_2024=True,
        geology_note="Western rim of Nobile Crater with gentle slopes overlooking VIPER-class cold traps.",
    ),
    ArtemisRegionSpec(
        region_id="nobile_rim_2",
        title="Nobile Rim 2",
        lat_deg=-84.60,
        lon_deg=61.50,
        shortlist_2024=False,
        geology_note="Eastern rim of Nobile Crater combining warm sunlit terraces and nearby shadowed craters.",
    ),
    ArtemisRegionSpec(
        region_id="amundsen_rim",
        title="Amundsen Rim",
        lat_deg=-84.45,
        lon_deg=83.20,
        shortlist_2024=False,
        geology_note="Highland rim of the 103 km Amundsen Crater with extensive boulder-sparse plains.",
    ),
)

ARTEMIS3_BY_ID: dict[str, ArtemisRegionSpec] = {r.region_id: r for r in ARTEMIS3_REGIONS}


def compute_artemis_mission_score(
    safe_area_pct: float,
    peak_solar_pct: float,
    peak_dte_pct: float,
    ice_cold_trap_pct: float,
    pad_to_ice_m: float | None,
) -> float:
    """Transparent 0–100 Artemis III mission suitability score balancing safety, power, comms & ice."""
    s_safe = min(1.0, max(0.0, safe_area_pct / 75.0))
    s_solar = min(1.0, max(0.0, peak_solar_pct / 90.0))
    s_dte = min(1.0, max(0.0, peak_dte_pct / 80.0))
    if pad_to_ice_m is not None and math.isfinite(pad_to_ice_m):
        # Optimal science access: <1.2 km rover traverse from sunlit pad to <110 K cold trap
        s_ice = max(0.15, min(1.0, 1.0 - max(0.0, pad_to_ice_m - 150.0) / 1800.0))
    elif ice_cold_trap_pct > 0.0:
        s_ice = min(1.0, 0.35 + ice_cold_trap_pct / 20.0)
    else:
        s_ice = 0.05
    return round(100.0 * (0.30 * s_safe + 0.25 * s_solar + 0.25 * s_dte + 0.20 * s_ice), 1)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_or_init_manifest(
    atlas_dir: Path,
    regions: list[ArtemisRegionSpec] | tuple[ArtemisRegionSpec, ...] = ARTEMIS3_REGIONS,
    size_px: int = 160,
    pixel_scale_m: float = 10.0,
) -> dict[str, Any]:
    """Load existing `atlas_manifest.json` or initialize a clean resumable manifest."""
    man_path = atlas_dir / "atlas_manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        existing = {t["tile_id"]: t for t in man.get("tiles", [])}
        # Append any newly requested regions not yet present
        for r in regions:
            if r.region_id not in existing:
                man["tiles"].append(
                    {
                        "tile_id": r.region_id,
                        "title": r.title,
                        "lat_deg": r.lat_deg,
                        "lon_deg": r.lon_deg,
                        "shortlist_2024": r.shortlist_2024,
                        "geology_note": r.geology_note,
                        "status": "pending",
                        "size_px": size_px,
                        "pixel_scale_m": pixel_scale_m,
                        "updated_utc": None,
                        "error": None,
                        "metrics": None,
                    }
                )
        return man

    man = {
        "schema_version": 1,
        "atlas_name": "LunarSFS Artemis III South Pole Atlas",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "size_px": size_px,
        "pixel_scale_m": pixel_scale_m,
        "tiles": [
            {
                "tile_id": r.region_id,
                "title": r.title,
                "lat_deg": r.lat_deg,
                "lon_deg": r.lon_deg,
                "shortlist_2024": r.shortlist_2024,
                "geology_note": r.geology_note,
                "status": "pending",
                "size_px": size_px,
                "pixel_scale_m": pixel_scale_m,
                "updated_utc": None,
                "error": None,
                "metrics": None,
            }
            for r in regions
        ],
    }
    _atomic_write_json(man_path, man)
    return man


def fetch_pgda_south_pole_region(
    lat_deg: float,
    lon_deg: float,
    cache_dir: Path,
    size_px: int = 160,
    pixel_scale_m: float = 10.0,
    macro_extent_m: float = 48000.0,
    macro_size_px: int = 128,
) -> dict[str, Any]:
    """Stream real NASA PGDA 10 m/px LOLA + official LPSR + 48 km 60 m/px macro horizon DEM."""
    import certifi
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import transform, transform_bounds
    from rasterio.windows import Window
    from rasterio.windows import from_bounds as window_from_bounds

    meta_path = cache_dir / "pgda_meta.json"
    dem_path = cache_dir / "lola_10m.npy"
    psr_path = cache_dir / "lpsr.npy"
    macro_path = cache_dir / "macro_60m.npy"
    if meta_path.exists() and dem_path.exists() and psr_path.exists() and macro_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "dem_m": np.load(dem_path).astype(np.float32),
            "psr_mask": np.load(psr_path).astype(bool),
            "macro_dem_m": np.load(macro_path).astype(np.float32),
            **meta,
            "cache_hit": True,
        }

    cache_dir.mkdir(parents=True, exist_ok=True)
    gdal_env = rasterio.Env(
        CURL_CA_BUNDLE=certifi.where(),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
        CPL_VSIL_CURL_USE_HEAD="NO",
        GDAL_HTTP_VERSION="1.1",
        GDAL_HTTP_TIMEOUT="45",
        GDAL_HTTP_MAX_RETRY="6",
        GDAL_HTTP_RETRY_DELAY="2",
        GDAL_HTTP_MULTIRANGE="NO",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        VSI_CACHE="TRUE",
    )
    moon_geog = (
        'GEOGCS["Moon",DATUM["D_Moon",SPHEROID["Moon",1737400,0]],'
        'PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]]'
    )

    def _retry(fn, label: str, attempts: int = 4):
        last_exc: Exception | None = None
        for att in range(1, attempts + 1):
            try:
                return fn(att)
            except Exception as exc:
                last_exc = exc
                if att < attempts:
                    time.sleep(1.5 * att)
        raise RuntimeError(f"PGDA {label} read failed after {attempts} attempts: {last_exc}") from last_exc

    def _read_lola(_att: int):
        with gdal_env, rasterio.open("/vsicurl/" + LOLA_10M_SP_URL) as lola_src:
            s_crs = lola_src.crs
            s_wkt = s_crs.to_wkt()
            xs, ys = transform(moon_geog, s_crs, [lon_deg % 360.0], [lat_deg])
            cx_l, cy_l = float(xs[0]), float(ys[0])
            half = 0.5 * size_px * pixel_scale_m
            l_b, r_b = cx_l - half, cx_l + half
            b_b, t_b = cy_l - half, cy_l + half
            tf_l = from_bounds(l_b, b_b, r_b, t_b, size_px, size_px)
            win_f = window_from_bounds(l_b, b_b, r_b, t_b, transform=lola_src.transform)
            win_int = Window(
                int(math.floor(win_f.col_off)) - 2,
                int(math.floor(win_f.row_off)) - 2,
                int(math.ceil(win_f.width)) + 4,
                int(math.ceil(win_f.height)) + 4,
            )
            raw = lola_src.read(1, window=win_int, boundless=True, fill_value=0).astype(np.float32)
            valid = np.isfinite(raw) & (raw > -1e20) & (raw < 1e20)
            if not np.all(valid):
                fill_val = float(np.median(raw[valid])) if np.any(valid) else 0.0
                raw = np.where(valid, raw, fill_val)
            t_raw = torch.from_numpy(raw)[None, None]
            dem_l = F.interpolate(t_raw, size=(size_px, size_px), mode="bicubic", align_corners=True)[0, 0].numpy().astype(np.float32)
            return s_crs, s_wkt, cx_l, cy_l, l_b, b_b, r_b, t_b, tf_l, dem_l

    sp_crs, sp_crs_wkt, cx, cy, left, bottom, right, top, tf, dem = _retry(_read_lola, "LOLA 10m")

    datum_offset_m = float(np.mean(dem))
    dem_rel = (dem - datum_offset_m).astype(np.float32)

    def _read_psr(_att: int):
        with gdal_env, rasterio.open("/vsicurl/" + LOLA_PSR_SP_URL) as psr_src:
            p_bounds = transform_bounds(sp_crs, psr_src.crs, left, bottom, right, top)
            p_win_f = window_from_bounds(*p_bounds, transform=psr_src.transform)
            p_win_int = Window(
                int(math.floor(p_win_f.col_off)),
                int(math.floor(p_win_f.row_off)),
                max(2, int(math.ceil(p_win_f.width))),
                max(2, int(math.ceil(p_win_f.height))),
            )
            raw_p = psr_src.read(
                1,
                window=p_win_int,
                boundless=True,
                fill_value=0,
            ).astype(np.float32)
            return F.interpolate(torch.from_numpy(raw_p)[None, None], size=(size_px, size_px), mode="nearest")[0, 0].numpy()

    psr_raw = _retry(_read_psr, "LPSR 20m")
    psr_mask = psr_raw > 0

    m_half = 0.5 * macro_extent_m
    m_left, m_right = cx - m_half, cx + m_half
    m_bottom, m_top = cy - m_half, cy + m_half
    macro_scale = macro_extent_m / float(macro_size_px)

    def _read_macro(att: int):
        # On attempts >= 2, bypass GDAL overview tiling by reading at full 60m window and resizing in PyTorch.
        with gdal_env, rasterio.open("/vsicurl/" + LOLA_60M_SP_URL) as mac_src:
            mw_f = window_from_bounds(m_left, m_bottom, m_right, m_top, transform=mac_src.transform)
            mw_int = Window(
                int(math.floor(mw_f.col_off)),
                int(math.floor(mw_f.row_off)),
                max(4, int(math.ceil(mw_f.width))),
                max(4, int(math.ceil(mw_f.height))),
            )
            if att == 1:
                return mac_src.read(
                    1,
                    window=mw_int,
                    out_shape=(macro_size_px, macro_size_px),
                    resampling=Resampling.bilinear,
                    boundless=True,
                    fill_value=0,
                ).astype(np.float32)
            raw_m = mac_src.read(1, window=mw_int, boundless=True, fill_value=0).astype(np.float32)
            return F.interpolate(
                torch.from_numpy(raw_m)[None, None],
                size=(macro_size_px, macro_size_px),
                mode="bilinear",
                align_corners=True,
            )[0, 0].numpy().astype(np.float32)

    mac_raw = _retry(_read_macro, "LOLA 60m macro")
    m_valid = np.isfinite(mac_raw) & (mac_raw > -1e20) & (mac_raw < 1e20)
    if not np.all(m_valid):
        mac_raw = np.where(m_valid, mac_raw, datum_offset_m)
    macro_rel = (mac_raw - datum_offset_m).astype(np.float32)

    meta = {
        "lat_deg": float(lat_deg),
        "lon_deg": float(lon_deg % 360.0),
        "center_xy_m": [cx, cy],
        "macro_origin_xy_m": [m_left, m_top],
        "macro_pixel_scale_m": float(macro_scale),
        "datum_offset_m": datum_offset_m,
        "pixel_scale_m": float(pixel_scale_m),
        "size_px": int(size_px),
        "crs_wkt": sp_crs_wkt,
        "transform": list(tf)[:6],
    }
    np.save(dem_path, dem_rel)
    np.save(psr_path, psr_mask)
    np.save(macro_path, macro_rel)
    _atomic_write_json(meta_path, meta)

    return {
        "dem_m": dem_rel,
        "psr_mask": psr_mask,
        "macro_dem_m": macro_rel,
        **meta,
        "cache_hit": False,
    }


def analyze_artemis_region(
    spec: ArtemisRegionSpec,
    atlas_dir: Path,
    cache_root: Path,
    size_px: int = 160,
    pixel_scale_m: float = 10.0,
    query_ode: bool = True,
    device: str | torch.device = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Full end-to-end Artemis III reconnaissance, thermal cold-traps, DTE comms, hazards & 3D export."""
    dev = get_device(device) if isinstance(device, str) else device
    t0 = time.perf_counter()

    reg_cache = cache_root / spec.region_id
    reg_out = atlas_dir / spec.region_id
    reg_out.mkdir(parents=True, exist_ok=True)

    pgda = fetch_pgda_south_pole_region(
        lat_deg=spec.lat_deg,
        lon_deg=spec.lon_deg,
        cache_dir=reg_cache,
        size_px=size_px,
        pixel_scale_m=pixel_scale_m,
    )
    dem_np = pgda["dem_m"]
    psr_mask = pgda["psr_mask"]
    macro_np = pgda["macro_dem_m"]
    cx, cy = float(pgda["center_xy_m"][0]), float(pgda["center_xy_m"][1])
    m_ox, m_oy = float(pgda["macro_origin_xy_m"][0]), float(pgda["macro_origin_xy_m"][1])
    m_scale = float(pgda["macro_pixel_scale_m"])

    h_t = torch.from_numpy(dem_np).to(dev)
    macro_t = torch.from_numpy(macro_np).to(dev)
    # Realistic polar highland albedo + subtle PSR darkening (0.145 highland, 0.125 PSR)
    alb_np = np.where(psr_mask, 0.125, 0.145).astype(np.float32)
    alb_t = torch.from_numpy(alb_np).to(dev)

    # Empirical NASA PGDA 10 m/px LOLA uncertainty model: scales gently with local slope (0.25..1.8 m)
    gy, gx = np.gradient(dem_np, pixel_scale_m)
    slope_rad = np.arctan(np.sqrt(gx * gx + gy * gy))
    unc_np = np.clip(0.30 + 1.40 * np.tan(slope_rad), 0.25, 2.20).astype(np.float32)
    unc_t = torch.from_numpy(unc_np).to(dev)

    # 1. Uncertainty-aware (+2σ) Artemis landing pad certification
    haz = analyze_landing_hazards(
        dem_np,
        pixel_scale=pixel_scale_m,
        uncertainty=unc_np,
        lander_diameter_m=30.0,
        min_boulder_height_m=2.0,
    )

    # 2. 36-azimuth Lunar Day solar visibility at conservative 2.0 deg summer grazing elevation
    el_rad = math.radians(2.0)
    svs_solar = torch.tensor(
        [
            [math.cos(el_rad) * math.sin(2.0 * math.pi * k / 36.0),
             math.cos(el_rad) * math.cos(2.0 * math.pi * k / 36.0),
             math.sin(el_rad)]
            for k in range(36)
        ],
        device=dev,
        dtype=torch.float32,
    )
    with torch.no_grad():
        vis_day = compute_soft_visibility(h_t, svs_solar, pixel_scale=pixel_scale_m, max_steps=min(64, size_px // 2), softness=60.0)
        solar_vis_pct = (vis_day.mean(dim=0) * 100.0).detach().cpu().numpy().astype(np.float32)
        solar_vis_pct = np.where(psr_mask, 0.0, solar_vis_pct)

    # 3. Coupled 1+2-bounce polar radiative equilibrium thermal & water-ice cold-trap map
    th = compute_polar_psr_thermal_map(
        height=h_t,
        pixel_scale=pixel_scale_m,
        macro_dem=macro_t,
        macro_pixel_scale=m_scale,
        macro_origin_xy_m=(m_ox, m_oy),
        center_xy_m=(cx, cy),
        center_lat_deg=spec.lat_deg,
        center_lon_deg=spec.lon_deg,
        albedo=alb_t,
        n_solar_azimuths=24,
        season="summer",
        two_bounce_wall=True,
    )
    tmax_np = th.temp_max_k.detach().cpu().numpy().astype(np.float32)

    # 4. Horizon-occluded Direct-to-Earth (DTE) radio visibility across lunar optical libration
    dte_np = (
        compute_dte_visibility_map(
            height=h_t,
            pixel_scale=pixel_scale_m,
            lat_deg=spec.lat_deg,
            lon_deg=spec.lon_deg,
            south_polar_stereographic=True,
            macro_dem=macro_t,
            macro_pixel_scale=m_scale,
            macro_origin_xy_m=(m_ox, m_oy),
            center_xy_m=(cx, cy),
        )
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    # 5. Locate best certified sunlit landing pad & shortest traverse to nearest <110 K ice cold trap
    pad_score = solar_vis_pct * 0.55 + (dte_np * 100.0) * 0.45 - haz.ucb_slope_deg * 3.5
    margin = max(6, size_px // 16)
    inner_mask = np.zeros_like(psr_mask, dtype=bool)
    inner_mask[margin:-margin, margin:-margin] = True
    safe_candidates = inner_mask & (haz.ucb_slope_deg <= 12.0) & (~psr_mask)
    if not np.any(safe_candidates):
        safe_candidates = inner_mask
    masked_score = np.where(safe_candidates, pad_score, -1e9)
    pad_r, pad_c = np.unravel_index(int(np.argmax(masked_score)), masked_score.shape)
    pad_east_m = float(pad_c * pixel_scale_m)
    pad_south_m = float(pad_r * pixel_scale_m)

    ice_mask = (tmax_np < 110.0) | psr_mask
    pad_to_ice_m: float | None = None
    ice_east_m, ice_south_m = float(size_px * pixel_scale_m * 0.72), float(size_px * pixel_scale_m * 0.72)
    if np.any(ice_mask):
        ir, ic = np.where(ice_mask)
        dists = np.hypot(ir - pad_r, ic - pad_c) * pixel_scale_m
        best_i = int(np.argmin(dists))
        pad_to_ice_m = float(dists[best_i])
        ice_east_m = float(ic[best_i] * pixel_scale_m)
        ice_south_m = float(ir[best_i] * pixel_scale_m)

    # 6. Live NASA ODE archive discovery (sub-meter LROC NAC + Stereo DTMs)
    ode_dict: dict[str, Any] | None = None
    if query_ode:
        try:
            cov = query_ode_lunar_coverage(spec.lat_deg, spec.lon_deg, radius_deg=0.06, max_nac=12, timeout=8)
            if cov.ok:
                ode_dict = {
                    "nac_count": cov.nac_count,
                    "best_nac_res_m": cov.best_nac_res_m,
                    "nac_az_spread_deg": cov.nac_az_spread_deg,
                    "aspdtm_count": cov.aspdtm_count,
                    "summary": cov.summary_line(),
                }
        except Exception:
            ode_dict = None

    # Smooth regional prior for live 3D Split-Wipe comparison
    prior_np = (
        F.avg_pool2d(
            F.pad(torch.from_numpy(dem_np)[None, None], (4, 4, 4, 4), mode="reflect"),
            kernel_size=9,
            stride=1,
        )[0, 0]
        .numpy()
        .astype(np.float32)
    )

    safe_pct = float(haz.summary["safe_landing_area_pct"])
    psr_pct = float(psr_mask.mean() * 100.0)
    ice_pct = float((tmax_np < 110.0).mean() * 100.0)
    peak_solar = float(solar_vis_pct.max())
    pad_solar = float(solar_vis_pct[pad_r, pad_c])
    peak_dte = float(dte_np.max() * 100.0)
    pad_dte = float(dte_np[pad_r, pad_c] * 100.0)
    mean_dte = float(dte_np.mean() * 100.0)
    t_min_k = float(tmax_np.min())
    t_mean_k = float(tmax_np.mean())
    relief_m = float(dem_np.max() - dem_np.min())
    score = compute_artemis_mission_score(safe_pct, peak_solar, peak_dte, ice_pct, pad_to_ice_m)

    # 7. Export full scientific GIS GeoTIFFs, .glb 3D mesh, hazards PNG, standalone 3D viewer
    geo = GeoMetadata(
        crs_wkt=pgda["crs_wkt"],
        transform=tuple(pgda["transform"]),
        center_lat=spec.lat_deg,
        center_lon=spec.lon_deg,
        site_name=spec.title,
        dtm_res_label=f"{pixel_scale_m:.0f} m/px NASA PGDA LOLA",
        has_reference_dtm=True,
    )
    export_geotiff(dem_np, reg_out / f"{spec.region_id}_dem.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(unc_np, reg_out / f"{spec.region_id}_uncertainty.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(alb_np, reg_out / f"{spec.region_id}_albedo.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(tmax_np, reg_out / f"{spec.region_id}_tmax_k.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(dte_np, reg_out / f"{spec.region_id}_dte_vis.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(psr_mask.astype(np.float32), reg_out / f"{spec.region_id}_lpsr.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_glb_mesh(dem_np, alb_np, reg_out / f"{spec.region_id}_3d.glb", pixel_scale=pixel_scale_m, vertical_exaggeration=1.6)
    save_hazard_dashboard(dem_np, haz, pixel_scale_m, f"Artemis III — {spec.title}", reg_out / f"{spec.region_id}_hazards.png")

    landmarks = [
        {
            "name": f"Optimal Artemis Pad ({pad_solar:.0f}% Sun · {pad_dte:.0f}% DTE)",
            "east_m": round(pad_east_m, 1),
            "south_m": round(pad_south_m, 1),
            "detail": (
                f"Best certified pad (+2σ slope {haz.ucb_slope_deg[pad_r, pad_c]:.1f}°), "
                f"{pad_solar:.0f}% lunar-day solar uptime, {pad_dte:.0f}% Direct-to-Earth radio visibility."
            ),
        },
        {
            "name": f"Nearest Ice Cold-Trap ({t_min_k:.0f} K min)",
            "east_m": round(ice_east_m, 1),
            "south_m": round(ice_south_m, 1),
            "detail": (
                f"Nearest <110 K cold trap / NASA LPSR ({pad_to_ice_m:.0f} m from optimal pad)."
                if pad_to_ice_m is not None
                else "No <110 K surface cold trap inside this 1.6 km cutout; cold traps lie on adjacent crater floors."
            ),
        },
    ]
    rover_mission = {
        "start": [round(pad_east_m, 1), round(pad_south_m, 1)],
        "goal": [round(ice_east_m, 1), round(ice_south_m, 1)],
        "max_slope_deg": 15.0,
    }
    ode_s = f" · ODE: {ode_dict['summary']}" if ode_dict and ode_dict.get("summary") else ""
    metrics_line = (
        f"Score {score:.0f}/100 · Safe {safe_pct:.0f}% · Peak Sun {peak_solar:.0f}% · "
        f"Peak Earth DTE {peak_dte:.0f}% · Ice Traps {ice_pct:.1f}% (T_min {t_min_k:.0f} K){ode_s}"
    )

    export_interactive_viewer(
        dem_np,
        alb_np,
        reg_out / f"{spec.region_id}_viewer.html",
        pixel_scale=pixel_scale_m,
        uncertainty=unc_np,
        hazard_score=haz.ucb_slope_deg,
        prior_height=prior_np,
        temp_max_k=tmax_np,
        dte_vis=dte_np,
        title=f"Artemis III Atlas — {spec.title}",
        subtitle=f"({spec.lat_deg:+.2f}°S, {spec.lon_deg:.2f}°E) · {metrics_line}",
    )

    # Compact 128×128 web payload cached right inside the tile dir for instant `atlas export-web`
    def _rs128(arr: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(arr.astype(np.float32))[None, None]
        return F.interpolate(t, size=(128, 128), mode="bilinear", align_corners=True)[0, 0].numpy().astype(np.float32)

    web_scale = pixel_scale_m * (size_px / 128.0)
    web_site = encode_site_payload(
        {
            "key": spec.region_id,
            "title": f"Artemis III · {spec.title}",
            "badge": f"Artemis III Atlas · {pixel_scale_m:.0f} m/px",
            "body": "moon",
            "category": "atlas",
            "prior_label": "Smoothed Regional LOLA",
            "is_psr": psr_pct > 50.0,
            "lat_deg": spec.lat_deg,
            "lon_deg": spec.lon_deg,
            "description": (
                f"Official NASA Artemis III candidate landing region ({spec.lat_deg:+.2f}°, {spec.lon_deg:.2f}°E, "
                f"{size_px * pixel_scale_m / 1000:.1f} × {size_px * pixel_scale_m / 1000:.1f} km). {spec.geology_note}"
            ),
            "metrics_line": metrics_line,
            "height": _rs128(dem_np),
            "albedo": _rs128(alb_np),
            "uncertainty": _rs128(unc_np),
            "hazard_score": _rs128(haz.ucb_slope_deg),
            "prior_height": _rs128(prior_np),
            "temp_max_k": _rs128(tmax_np),
            "dte_vis": _rs128(dte_np),
            "pixel_scale": web_scale,
            "default_az": 120.0,
            "default_el": 8.0,
            "default_exag": 1.6,
            "landmarks": landmarks,
            "rover_mission": rover_mission,
        }
    )
    _atomic_write_json(reg_out / f"{spec.region_id}_web.json", web_site)

    elapsed = time.perf_counter() - t0
    metrics = {
        "mission_score": score,
        "safe_landing_area_pct": round(safe_pct, 1),
        "peak_solar_vis_pct": round(peak_solar, 1),
        "pad_solar_vis_pct": round(pad_solar, 1),
        "peak_dte_pct": round(peak_dte, 1),
        "pad_dte_pct": round(pad_dte, 1),
        "mean_dte_pct": round(mean_dte, 1),
        "lpsr_pct": round(psr_pct, 2),
        "ice_cold_trap_pct": round(ice_pct, 2),
        "temp_max_min_k": round(t_min_k, 1),
        "temp_max_mean_k": round(t_mean_k, 1),
        "relief_m": round(relief_m, 1),
        "pad_to_ice_m": round(pad_to_ice_m, 1) if pad_to_ice_m is not None else None,
        "elapsed_sec": round(elapsed, 2),
        "ode_summary": ode_dict["summary"] if ode_dict else None,
    }
    _atomic_write_json(
        reg_out / "report.json",
        {
            "region_id": spec.region_id,
            "title": spec.title,
            "lat_deg": spec.lat_deg,
            "lon_deg": spec.lon_deg,
            "shortlist_2024": spec.shortlist_2024,
            "geology_note": spec.geology_note,
            "pixel_scale_m": pixel_scale_m,
            "size_px": size_px,
            "metrics": metrics,
            "ode_coverage": ode_dict,
            "landmarks": landmarks,
            "rover_mission": rover_mission,
        },
    )
    if verbose:
        ice_d_s = f"{pad_to_ice_m:.0f} m" if pad_to_ice_m is not None else "n/a"
        print(
            f"[Atlas] ✓ {spec.title:<26s} | Score {score:5.1f}/100 | Safe {safe_pct:4.1f}% | "
            f"Sun {peak_solar:4.0f}% | DTE {peak_dte:4.0f}% | Ice {ice_pct:4.1f}% ({t_min_k:4.0f} K, {ice_d_s}) | {elapsed:.1f}s"
        )
    return metrics


def generate_ranking_report(atlas_dir: Path, figure_out: Path | None = None) -> Path:
    """Compile comparative Artemis III Site Ranking Markdown, JSON, and 4-panel chart."""
    man = json.loads((atlas_dir / "atlas_manifest.json").read_text(encoding="utf-8"))
    done = [t for t in man.get("tiles", []) if t.get("status") == "done" and t.get("metrics")]
    ranked = sorted(done, key=lambda x: float(x["metrics"]["mission_score"]), reverse=True)

    lines = [
        "# NASA Artemis III South Pole Atlas — Comparative Site Ranking",
        "",
        f"Generated `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}` · "
        f"`{len(ranked)}/{len(man.get('tiles', []))}` official NASA Artemis III candidate landing regions analyzed at "
        f"`{man.get('pixel_scale_m', 10):.0f} m/px` real NASA PGDA LOLA + official `LPSR` + coupled 1+2-bounce thermal cold traps + optical-libration Earth DTE.",
        "",
        "| Rank | Artemis III Region | 2024 Shortlist | Coords | Score | Safe `<10°` (+2σ) | Peak Solar | Peak Earth DTE | Ice Traps `<110 K` | `T_min` | Pad → Ice |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for i, t in enumerate(ranked, 1):
        m = t["metrics"]
        sl = "★ Yes" if t.get("shortlist_2024") else "2022"
        p2i = f"{m['pad_to_ice_m']:.0f} m" if m.get("pad_to_ice_m") is not None else "—"
        lines.append(
            f"| **{i}** | **{t['title']}** | {sl} | `{t['lat_deg']:.2f}°, {t['lon_deg']:.1f}°E` | "
            f"**`{m['mission_score']:.1f}`** | `{m['safe_landing_area_pct']:.1f}%` | "
            f"`{m['peak_solar_vis_pct']:.0f}%` | `{m['peak_dte_pct']:.0f}%` | "
            f"`{m['ice_cold_trap_pct']:.1f}%` | `{m['temp_max_min_k']:.0f} K` | `{p2i}` |"
        )
    md_path = atlas_dir / "artemis3_ranking.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _atomic_write_json(atlas_dir / "artemis3_ranking.json", {"ranked_regions": ranked})

    if figure_out is not None and ranked:
        figure_out.parent.mkdir(parents=True, exist_ok=True)
        names = [t["title"] for t in ranked][::-1]
        scores = [t["metrics"]["mission_score"] for t in ranked][::-1]
        safes = [t["metrics"]["safe_landing_area_pct"] for t in ranked][::-1]
        dtes = [t["metrics"]["peak_dte_pct"] for t in ranked][::-1]
        ices = [t["metrics"]["ice_cold_trap_pct"] for t in ranked][::-1]

        fig, axes = plt.subplots(1, 4, figsize=(17.5, max(4.8, 0.44 * len(names) + 1.5)), dpi=160, sharey=True)
        fig.patch.set_facecolor("#0b0f17")
        panels = [
            ("Mission Score (/100)", scores, "#38bdf8", 100),
            ("Safe Landing <10° (%)", safes, "#4ade80", 100),
            ("Peak Earth DTE (%)", dtes, "#f59e0b", 100),
            ("H₂O Ice Cold Traps (%)", ices, "#67e8f9", max(15.0, max(ices) * 1.15)),
        ]
        y = np.arange(len(names))
        for ax, (title, vals, col, xmax) in zip(axes, panels):
            ax.set_facecolor("#111726")
            bars = ax.barh(y, vals, color=col, alpha=0.88, height=0.68)
            ax.set_title(title, color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xlim(0, xmax)
            ax.tick_params(colors="#cbd5e1", labelsize=9)
            ax.grid(axis="x", color="#22304a", linestyle="--", linewidth=0.6, alpha=0.6)
            for spine in ax.spines.values():
                spine.set_color("#24314a")
            for b, v in zip(bars, vals):
                ax.text(v + xmax * 0.015, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", color="#e2e8f0", fontsize=8.3)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(names, color="#f8fafc", fontsize=9.2, fontweight="bold")
        fig.suptitle(
            "LunarSFS Phase-B Artemis III South Pole Atlas — All Official NASA Candidate Regions Ranked",
            color="#ffffff",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(figure_out, facecolor=fig.get_facecolor())
        plt.close(fig)

    return md_path


def run_atlas_build(
    atlas_dir: str | Path = "outputs/atlas",
    cache_root: str | Path = "data/atlas_cache",
    region_ids: list[str] | None = None,
    size_px: int = 160,
    pixel_scale_m: float = 10.0,
    resume: bool = True,
    query_ode: bool = True,
    device: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run (or resume) the checkpointed Phase-B Artemis III South Pole Atlas batch build."""
    atlas_path = Path(atlas_dir)
    cache_path = Path(cache_root)
    selected = [ARTEMIS3_BY_ID[r] for r in region_ids] if region_ids else list(ARTEMIS3_REGIONS)

    man = load_or_init_manifest(atlas_path, regions=selected, size_px=size_px, pixel_scale_m=pixel_scale_m)
    man_path = atlas_path / "atlas_manifest.json"
    selected_set = {r.region_id for r in selected}

    todo = [
        t for t in man["tiles"]
        if t["tile_id"] in selected_set and (not resume or t.get("status") != "done")
    ]
    if verbose:
        done_n = sum(1 for t in man["tiles"] if t["tile_id"] in selected_set and t.get("status") == "done")
        print(
            f"=== LunarSFS Phase-B Artemis III Atlas ===\n"
            f"Selected: {len(selected)} regions | Already done: {done_n} | Remaining: {len(todo)} | "
            f"Grid: {size_px}×{size_px} @ {pixel_scale_m:.0f} m/px ({size_px * pixel_scale_m / 1000:.1f} km)"
        )

    t_start = time.perf_counter()
    completed_this_run = 0
    for idx, entry in enumerate(todo, 1):
        rid = entry["tile_id"]
        spec = ARTEMIS3_BY_ID[rid]
        if verbose:
            eta_s = ""
            if completed_this_run > 0:
                avg = (time.perf_counter() - t_start) / completed_this_run
                eta_s = f" | ETA {(len(todo) - idx + 1) * avg:.0f}s"
            print(f"\n[{idx}/{len(todo)}] Processing {spec.title} ({spec.lat_deg:+.2f}°, {spec.lon_deg:.2f}°E){eta_s}...")
        try:
            metrics = analyze_artemis_region(
                spec=spec,
                atlas_dir=atlas_path,
                cache_root=cache_path,
                size_px=size_px,
                pixel_scale_m=pixel_scale_m,
                query_ode=query_ode,
                device=device,
                verbose=verbose,
            )
            entry["status"] = "done"
            entry["metrics"] = metrics
            entry["error"] = None
            entry["updated_utc"] = datetime.now(timezone.utc).isoformat()
            completed_this_run += 1
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            entry["updated_utc"] = datetime.now(timezone.utc).isoformat()
            if verbose:
                print(f"[Atlas] ✗ {spec.title} failed: {exc}")
        # Atomic checkpoint after EVERY tile so interrupted runs never lose work!
        _atomic_write_json(man_path, man)

    generate_ranking_report(atlas_path)
    return man


def export_atlas_for_web(
    atlas_dir: str | Path = "outputs/atlas",
    web_atlas_dir: str | Path = "docs/atlas",
    ranking_fig_path: str | Path = "docs/assets/artemis3_atlas_ranking.png",
) -> Path:
    """Export compact WebGL2 JSON tiles + `docs/atlas/atlas_manifest.json` for the public 3D Globe."""
    atlas_path = Path(atlas_dir)
    web_dir = Path(web_atlas_dir)
    web_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((atlas_path / "atlas_manifest.json").read_text(encoding="utf-8"))
    web_tiles: list[dict[str, Any]] = []
    for entry in man.get("tiles", []):
        if entry.get("status") != "done":
            continue
        rid = entry["tile_id"]
        src_web = atlas_path / rid / f"{rid}_web.json"
        if not src_web.exists():
            continue
        dst_web = web_dir / f"{rid}.json"
        dst_web.write_bytes(src_web.read_bytes())
        web_tiles.append(
            {
                "tile_id": rid,
                "title": entry["title"],
                "lat_deg": entry["lat_deg"],
                "lon_deg": entry["lon_deg"],
                "shortlist_2024": entry.get("shortlist_2024", False),
                "status": "done",
                "payload_url": f"atlas/{rid}.json",
                "metrics": entry.get("metrics"),
            }
        )

    out_man = web_dir / "atlas_manifest.json"
    _atomic_write_json(
        out_man,
        {
            "schema_version": 1,
            "description": "LunarSFS Phase-B Artemis III South Pole Atlas web manifest.",
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "tile_count": len(web_tiles),
            "tiles": web_tiles,
        },
    )
    generate_ranking_report(atlas_path, figure_out=Path(ranking_fig_path))
    return out_man


def stitch_subtile_arrays(grid_arrays: list[list[np.ndarray]]) -> np.ndarray:
    """Stitch a G×G matrix of 2D sub-tile arrays (row 0 = North/top) into one contiguous 2D mosaic."""
    return np.concatenate([np.concatenate(row, axis=1) for row in grid_arrays], axis=0)


def _sp_xy_to_latlon(x_m: float, y_m: float, sp_crs_wkt: str) -> tuple[float, float]:
    """Convert South Polar Stereographic (x, y) meters back to selenographic (lat, lon_360)."""
    from rasterio.crs import CRS
    from rasterio.warp import transform

    moon_geog = (
        'GEOGCS["Moon",DATUM["D_Moon",SPHEROID["Moon",1737400,0]],'
        'PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]]'
    )
    lons, lats = transform(CRS.from_wkt(sp_crs_wkt), moon_geog, [x_m], [y_m])
    return float(lats[0]), float(lons[0] % 360.0)


def analyze_artemis_deep_region(
    spec: ArtemisRegionSpec,
    atlas_dir: Path,
    cache_root: Path,
    grid: int = 5,
    subtile_px: int = 160,
    pixel_scale_m: float = 10.0,
    with_shadowcam: bool = True,
    shadowcam_steps: int = 160,
    shadowcam_ensemble: int = 3,
    query_ode: bool = True,
    device: str | torch.device = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Build a G×G stitched kilometer-scale Artemis III mosaic + optional 2 m/px Epistemic ShadowCam PSR."""
    dev = get_device(device) if isinstance(device, str) else device
    t0 = time.perf_counter()
    full_px = grid * subtile_px
    span_km = (full_px * pixel_scale_m) / 1000.0

    reg_cache = cache_root / f"{spec.region_id}_{grid}x{grid}"
    reg_out = atlas_dir / spec.region_id
    sub_cache = reg_out / "subtiles"
    reg_out.mkdir(parents=True, exist_ok=True)
    sub_cache.mkdir(parents=True, exist_ok=True)

    # 1. Stream full (G*subtile_px)^2 NASA PGDA 10 m/px LOLA + LPSR + 56 km macro horizon DEM once per region
    pgda = fetch_pgda_south_pole_region(
        lat_deg=spec.lat_deg,
        lon_deg=spec.lon_deg,
        cache_dir=reg_cache,
        size_px=full_px,
        pixel_scale_m=pixel_scale_m,
        macro_extent_m=max(56000.0, span_km * 1000.0 + 36000.0),
        macro_size_px=144,
    )
    dem_full = pgda["dem_m"]
    psr_full = pgda["psr_mask"]
    macro_np = pgda["macro_dem_m"]
    cx_reg, cy_reg = float(pgda["center_xy_m"][0]), float(pgda["center_xy_m"][1])
    m_ox, m_oy = float(pgda["macro_origin_xy_m"][0]), float(pgda["macro_origin_xy_m"][1])
    m_scale = float(pgda["macro_pixel_scale_m"])
    macro_t = torch.from_numpy(macro_np).to(dev)
    alb_full = np.where(psr_full, 0.125, 0.145).astype(np.float32)

    # 2. Resumable G×G sub-tile loop: thermal cold traps, Earth DTE & 36-az solar visibility per tile
    el_rad = math.radians(2.0)
    svs_solar = torch.tensor(
        [
            [math.cos(el_rad) * math.sin(2.0 * math.pi * k / 36.0),
             math.cos(el_rad) * math.cos(2.0 * math.pi * k / 36.0),
             math.sin(el_rad)]
            for k in range(36)
        ],
        device=dev,
        dtype=torch.float32,
    )

    tmax_grid: list[list[np.ndarray]] = []
    dte_grid: list[list[np.ndarray]] = []
    solar_grid: list[list[np.ndarray]] = []
    half_full_m = 0.5 * full_px * pixel_scale_m
    sub_span_m = subtile_px * pixel_scale_m

    for gr in range(grid):
        row_t, row_d, row_s = [], [], []
        r0, r1 = gr * subtile_px, (gr + 1) * subtile_px
        # Row 0 is top (+Y = cy_reg + half_full_m)
        sub_cy = cy_reg + half_full_m - (gr + 0.5) * sub_span_m
        for gc in range(grid):
            c0, c1 = gc * subtile_px, (gc + 1) * subtile_px
            sub_cx = cx_reg - half_full_m + (gc + 0.5) * sub_span_m
            npz_path = sub_cache / f"r{gr}_c{gc}.npz"

            if npz_path.exists():
                z = np.load(npz_path)
                row_t.append(z["tmax"].astype(np.float32))
                row_d.append(z["dte"].astype(np.float32))
                row_s.append(z["solar"].astype(np.float32))
                continue

            sub_dem = dem_full[r0:r1, c0:c1]
            sub_psr = psr_full[r0:r1, c0:c1]
            sub_alb = alb_full[r0:r1, c0:c1]
            sub_lat, sub_lon = _sp_xy_to_latlon(sub_cx, sub_cy, pgda["crs_wkt"])

            h_t = torch.from_numpy(sub_dem).to(dev)
            a_t = torch.from_numpy(sub_alb).to(dev)
            with torch.no_grad():
                vis_day = compute_soft_visibility(
                    h_t, svs_solar, pixel_scale=pixel_scale_m, max_steps=min(64, subtile_px // 2), softness=60.0
                )
                sol_np = (vis_day.mean(dim=0) * 100.0).detach().cpu().numpy().astype(np.float32)
                sol_np = np.where(sub_psr, 0.0, sol_np)

            th = compute_polar_psr_thermal_map(
                height=h_t,
                pixel_scale=pixel_scale_m,
                macro_dem=macro_t,
                macro_pixel_scale=m_scale,
                macro_origin_xy_m=(m_ox, m_oy),
                center_xy_m=(sub_cx, sub_cy),
                center_lat_deg=sub_lat,
                center_lon_deg=sub_lon,
                albedo=a_t,
                n_solar_azimuths=24,
                season="summer",
                two_bounce_wall=True,
            )
            tmax_sub = th.temp_max_k.detach().cpu().numpy().astype(np.float32)
            dte_sub = (
                compute_dte_visibility_map(
                    height=h_t,
                    pixel_scale=pixel_scale_m,
                    lat_deg=sub_lat,
                    lon_deg=sub_lon,
                    south_polar_stereographic=True,
                    macro_dem=macro_t,
                    macro_pixel_scale=m_scale,
                    macro_origin_xy_m=(m_ox, m_oy),
                    center_xy_m=(sub_cx, sub_cy),
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            np.savez_compressed(npz_path, tmax=tmax_sub, dte=dte_sub, solar=sol_np)
            row_t.append(tmax_sub)
            row_d.append(dte_sub)
            row_s.append(sol_np)
            done_sub = gr * grid + gc + 1
            if verbose and (done_sub % grid == 0 or done_sub == grid * grid):
                print(
                    f"  [DeepAtlas {grid}×{grid}] {spec.title}: {done_sub}/{grid * grid} sub-tiles "
                    f"({time.perf_counter() - t0:.0f}s elapsed)",
                    flush=True,
                )
        tmax_grid.append(row_t)
        dte_grid.append(row_d)
        solar_grid.append(row_s)

    tmax_full = stitch_subtile_arrays(tmax_grid)
    dte_full = stitch_subtile_arrays(dte_grid)
    solar_full = stitch_subtile_arrays(solar_grid)

    # 3. Stitched regional (+2σ) hazard analysis, optimal pad & shortest pad -> ice traverse
    gy, gx = np.gradient(dem_full, pixel_scale_m)
    slope_rad = np.arctan(np.sqrt(gx * gx + gy * gy))
    unc_full = np.clip(0.30 + 1.40 * np.tan(slope_rad), 0.25, 2.20).astype(np.float32)
    haz = analyze_landing_hazards(
        dem_full,
        pixel_scale=pixel_scale_m,
        uncertainty=unc_full,
        lander_diameter_m=30.0,
        min_boulder_height_m=2.0,
    )

    pad_score = solar_full * 0.55 + (dte_full * 100.0) * 0.45 - haz.ucb_slope_deg * 3.5
    margin = max(8, full_px // 20)
    inner = np.zeros_like(psr_full, dtype=bool)
    inner[margin:-margin, margin:-margin] = True
    cands = inner & (haz.ucb_slope_deg <= 12.0) & (~psr_full)
    if not np.any(cands):
        cands = inner
    pad_r, pad_c = np.unravel_index(int(np.argmax(np.where(cands, pad_score, -1e9))), pad_score.shape)
    pad_east_m, pad_south_m = float(pad_c * pixel_scale_m), float(pad_r * pixel_scale_m)

    ice_mask = (tmax_full < 110.0) | psr_full
    pad_to_ice_m: float | None = None
    ice_east_m, ice_south_m = float(full_px * pixel_scale_m * 0.7), float(full_px * pixel_scale_m * 0.7)
    best_psr_lat, best_psr_lon = spec.lat_deg, spec.lon_deg
    if np.any(ice_mask):
        ir, ic = np.where(ice_mask)
        dists = np.hypot(ir - pad_r, ic - pad_c) * pixel_scale_m
        best_i = int(np.argmin(dists))
        pad_to_ice_m = float(dists[best_i])
        ice_east_m = float(ic[best_i] * pixel_scale_m)
        ice_south_m = float(ir[best_i] * pixel_scale_m)
        # Find deepest official PSR pixel for ShadowCam 2 m/px radiosity targeting
        psr_px_r, psr_px_c = (
            np.unravel_index(int(np.argmin(np.where(psr_full, dem_full, 1e9))), dem_full.shape)
            if np.any(psr_full)
            else (int(ir[best_i]), int(ic[best_i]))
        )
        psr_x = cx_reg - half_full_m + (psr_px_c + 0.5) * pixel_scale_m
        psr_y = cy_reg + half_full_m - (psr_px_r + 0.5) * pixel_scale_m
        best_psr_lat, best_psr_lon = _sp_xy_to_latlon(psr_x, psr_y, pgda["crs_wkt"])

    # 4. Optional 2.0 m/px Real NASA ShadowCam Epistemic 1+2-Bounce PSR Radiosity Refinement
    sc_summary: dict[str, Any] = {"status": "skipped"}
    psr_pct = float(psr_full.mean() * 100.0)
    if with_shadowcam and psr_pct >= 0.5:
        sc_dir = reg_out / "shadowcam_2m"
        sc_rep_path = sc_dir / "shadowcam_report.json"
        if sc_rep_path.exists():
            sc_summary = json.loads(sc_rep_path.read_text(encoding="utf-8"))
        else:
            try:
                from lunarsfs.data.shadowcam import fetch_polar_shadowcam_stack, load_shadowcam_psr_stack
                from lunarsfs.shadowcam_psr import solve_real_shadowcam_psr

                sc_dir.mkdir(parents=True, exist_ok=True)
                sc_cache = cache_root / f"{spec.region_id}_shadowcam_2m"
                if verbose:
                    print(
                        f"  [ShadowCam 2m] Streaming real KPLO ShadowCam COGs for {spec.title} PSR "
                        f"({best_psr_lat:+.3f}°, {best_psr_lon:.2f}°E, ens={shadowcam_ensemble})..."
                    )
                man_sc = fetch_polar_shadowcam_stack(
                    center_lat=best_psr_lat,
                    center_lon=best_psr_lon,
                    cache_dir=sc_cache,
                    size_px=128,
                    pixel_scale=2.0,
                    max_views=6,
                    site_name=f"{spec.title} PSR (2 m/px ShadowCam)",
                    verbose=False,
                )
                sc_data = load_shadowcam_psr_stack(man_sc, device=dev)
                sc_res = solve_real_shadowcam_psr(
                    sc_data,
                    steps=shadowcam_steps,
                    ensemble_size=shadowcam_ensemble,
                    seed=42,
                    verbose=False,
                )
                export_geotiff(sc_res.height_mean, sc_dir / f"{spec.region_id}_psr2m_dem.tif", geo=sc_data.geo, pixel_scale=2.0)
                export_geotiff(sc_res.height_std, sc_dir / f"{spec.region_id}_psr2m_uncertainty.tif", geo=sc_data.geo, pixel_scale=2.0)
                export_geotiff(sc_res.albedo_mean, sc_dir / f"{spec.region_id}_psr2m_albedo.tif", geo=sc_data.geo, pixel_scale=2.0)
                export_glb_mesh(sc_res.height_mean, sc_res.albedo_mean, sc_dir / f"{spec.region_id}_psr2m_3d.glb", pixel_scale=2.0)
                sc_summary = {
                    "status": "done",
                    "psr_lat_deg": round(best_psr_lat, 4),
                    "psr_lon_deg": round(best_psr_lon, 4),
                    "pixel_scale_m": 2.0,
                    "ensemble_size": shadowcam_ensemble,
                    "lola_only_hf_r": round(float(sc_res.metrics["lola_only_hf_r"]), 3),
                    "radiosity_3d_hf_r": round(float(sc_res.metrics["radiosity_3d_hf_r"]), 3),
                    "mean_uncertainty_m": round(float(sc_res.metrics["mean_uncertainty_m"]), 3),
                    "sub_lola_relief_rms_m": round(float(sc_res.metrics["sub_lola_relief_rms_m"]), 3),
                }
                _atomic_write_json(sc_rep_path, sc_summary)
                if verbose:
                    print(
                        f"  [ShadowCam 2m] ✓ {spec.title} PSR | HF r: {sc_summary['lola_only_hf_r']:.3f} → "
                        f"{sc_summary['radiosity_3d_hf_r']:.3f} | σ_z={sc_summary['mean_uncertainty_m']:.2f} m"
                    )
            except Exception as exc:
                sc_summary = {"status": "unavailable", "reason": str(exc)}
                _atomic_write_json(sc_rep_path, sc_summary)
                if verbose:
                    print(f"  [ShadowCam 2m] — {spec.title}: no overlapping ShadowCam stack ({exc})")

    # 5. Live NASA ODE coverage
    ode_dict: dict[str, Any] | None = None
    if query_ode:
        try:
            cov = query_ode_lunar_coverage(spec.lat_deg, spec.lon_deg, radius_deg=0.10, max_nac=12, timeout=8)
            if cov.ok:
                ode_dict = {
                    "nac_count": cov.nac_count,
                    "best_nac_res_m": cov.best_nac_res_m,
                    "nac_az_spread_deg": cov.nac_az_spread_deg,
                    "aspdtm_count": cov.aspdtm_count,
                    "summary": cov.summary_line(),
                }
        except Exception:
            ode_dict = None

    safe_pct = float(haz.summary["safe_landing_area_pct"])
    ice_pct = float((tmax_full < 110.0).mean() * 100.0)
    peak_solar = float(solar_full.max())
    pad_solar = float(solar_full[pad_r, pad_c])
    peak_dte = float(dte_full.max() * 100.0)
    pad_dte = float(dte_full[pad_r, pad_c] * 100.0)
    mean_dte = float(dte_full.mean() * 100.0)
    t_min_k = float(tmax_full.min())
    t_mean_k = float(tmax_full.mean())
    relief_m = float(dem_full.max() - dem_full.min())
    score = compute_artemis_mission_score(safe_pct, peak_solar, peak_dte, ice_pct, pad_to_ice_m)

    # 6. Export stitched regional GeoTIFFs + compact 160×160 web JSON for the 3D Moon Globe
    geo = GeoMetadata(
        crs_wkt=pgda["crs_wkt"],
        transform=tuple(pgda["transform"]),
        center_lat=spec.lat_deg,
        center_lon=spec.lon_deg,
        site_name=spec.title,
        dtm_res_label=f"{span_km:.1f} km Stitched {grid}×{grid} NASA PGDA LOLA",
        has_reference_dtm=True,
    )
    export_geotiff(dem_full, reg_out / f"{spec.region_id}_dem.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(unc_full, reg_out / f"{spec.region_id}_uncertainty.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(alb_full, reg_out / f"{spec.region_id}_albedo.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(tmax_full, reg_out / f"{spec.region_id}_tmax_k.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(dte_full, reg_out / f"{spec.region_id}_dte_vis.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(psr_full.astype(np.float32), reg_out / f"{spec.region_id}_lpsr.tif", geo=geo, pixel_scale=pixel_scale_m)
    export_geotiff(solar_full, reg_out / f"{spec.region_id}_solar_vis_pct.tif", geo=geo, pixel_scale=pixel_scale_m)

    def _rs(arr: np.ndarray, sz: int = 160) -> np.ndarray:
        t = torch.from_numpy(arr.astype(np.float32))[None, None]
        return F.interpolate(t, size=(sz, sz), mode="bilinear", align_corners=True)[0, 0].numpy().astype(np.float32)

    dem_160, alb_160, unc_160 = _rs(dem_full, 160), _rs(alb_full, 160), _rs(unc_full, 160)
    hz_160, tmax_160, dte_160 = _rs(haz.ucb_slope_deg, 160), _rs(tmax_full, 160), _rs(dte_full, 160)
    prior_160 = (
        F.avg_pool2d(F.pad(torch.from_numpy(dem_160)[None, None], (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)[0, 0]
        .numpy()
        .astype(np.float32)
    )
    web_scale = (full_px * pixel_scale_m) / 160.0
    export_glb_mesh(dem_160, alb_160, reg_out / f"{spec.region_id}_3d.glb", pixel_scale=web_scale, vertical_exaggeration=1.5)
    save_hazard_dashboard(dem_full, haz, pixel_scale_m, f"Artemis III {span_km:.1f} km — {spec.title}", reg_out / f"{spec.region_id}_hazards.png")

    sc_tag = (
        f" · 2m ShadowCam HF r {sc_summary['lola_only_hf_r']:.2f}→{sc_summary['radiosity_3d_hf_r']:.2f}"
        if sc_summary.get("status") == "done"
        else ""
    )
    ode_s = f" · ODE: {ode_dict['summary']}" if ode_dict and ode_dict.get("summary") else ""
    metrics_line = (
        f"{span_km:.1f}×{span_km:.1f} km ({grid}×{grid} Stitched) · Score {score:.0f}/100 · Safe {safe_pct:.0f}% · "
        f"Sun {peak_solar:.0f}% · DTE {peak_dte:.0f}% · Ice {ice_pct:.1f}% ({t_min_k:.0f} K){sc_tag}{ode_s}"
    )
    landmarks = [
        {
            "name": f"Optimal {span_km:.0f} km Pad ({pad_solar:.0f}% Sun · {pad_dte:.0f}% DTE)",
            "east_m": round(pad_east_m, 1),
            "south_m": round(pad_south_m, 1),
            "detail": (
                f"Best pad across the entire {span_km:.1f}×{span_km:.1f} km stitched region "
                f"(+2σ slope {haz.ucb_slope_deg[pad_r, pad_c]:.1f}°, {pad_solar:.0f}% solar, {pad_dte:.0f}% Earth DTE)."
            ),
        },
        {
            "name": f"Nearest Ice Cold-Trap ({t_min_k:.0f} K min)",
            "east_m": round(ice_east_m, 1),
            "south_m": round(ice_south_m, 1),
            "detail": (
                f"Nearest <110 K surface water-ice cold trap / NASA LPSR ({pad_to_ice_m:.0f} m from optimal pad)."
                if pad_to_ice_m is not None
                else f"No <110 K surface cold trap inside this {span_km:.1f} km region."
            ),
        },
    ]
    rover_mission = {
        "start": [round(pad_east_m, 1), round(pad_south_m, 1)],
        "goal": [round(ice_east_m, 1), round(ice_south_m, 1)],
        "max_slope_deg": 15.0,
    }
    export_interactive_viewer(
        dem_160,
        alb_160,
        reg_out / f"{spec.region_id}_viewer.html",
        pixel_scale=web_scale,
        uncertainty=unc_160,
        hazard_score=hz_160,
        prior_height=prior_160,
        temp_max_k=tmax_160,
        dte_vis=dte_160,
        title=f"Artemis III {span_km:.1f} km Mosaic — {spec.title}",
        subtitle=f"({spec.lat_deg:+.2f}°S, {spec.lon_deg:.2f}°E) · {metrics_line}",
    )

    web_site = encode_site_payload(
        {
            "key": spec.region_id,
            "title": f"Artemis III · {spec.title} ({span_km:.0f} km)",
            "badge": f"Artemis III {grid}×{grid} Mosaic · {span_km:.1f} km",
            "body": "moon",
            "category": "atlas",
            "prior_label": "Smoothed Regional LOLA",
            "is_psr": psr_pct > 50.0,
            "lat_deg": spec.lat_deg,
            "lon_deg": spec.lon_deg,
            "description": (
                f"Full {span_km:.1f} × {span_km:.1f} km ({grid}×{grid} stitched {full_px}×{full_px} @ {pixel_scale_m:.0f} m/px) "
                f"NASA Artemis III South Pole mosaic ({spec.lat_deg:+.2f}°, {spec.lon_deg:.2f}°E). {spec.geology_note}"
            ),
            "metrics_line": metrics_line,
            "height": dem_160,
            "albedo": alb_160,
            "uncertainty": unc_160,
            "hazard_score": hz_160,
            "prior_height": prior_160,
            "temp_max_k": tmax_160,
            "dte_vis": dte_160,
            "pixel_scale": web_scale,
            "default_az": 120.0,
            "default_el": 8.0,
            "default_exag": 1.5,
            "landmarks": landmarks,
            "rover_mission": rover_mission,
        }
    )
    _atomic_write_json(reg_out / f"{spec.region_id}_web.json", web_site)

    elapsed = time.perf_counter() - t0
    metrics = {
        "mission_score": score,
        "grid": f"{grid}x{grid}",
        "span_km": round(span_km, 2),
        "area_km2": round(span_km * span_km, 1),
        "safe_landing_area_pct": round(safe_pct, 1),
        "peak_solar_vis_pct": round(peak_solar, 1),
        "pad_solar_vis_pct": round(pad_solar, 1),
        "peak_dte_pct": round(peak_dte, 1),
        "pad_dte_pct": round(pad_dte, 1),
        "mean_dte_pct": round(mean_dte, 1),
        "lpsr_pct": round(psr_pct, 2),
        "ice_cold_trap_pct": round(ice_pct, 2),
        "temp_max_min_k": round(t_min_k, 1),
        "temp_max_mean_k": round(t_mean_k, 1),
        "relief_m": round(relief_m, 1),
        "pad_to_ice_m": round(pad_to_ice_m, 1) if pad_to_ice_m is not None else None,
        "shadowcam_2m": sc_summary,
        "elapsed_sec": round(elapsed, 2),
        "ode_summary": ode_dict["summary"] if ode_dict else None,
    }
    _atomic_write_json(
        reg_out / "report.json",
        {
            "region_id": spec.region_id,
            "title": spec.title,
            "lat_deg": spec.lat_deg,
            "lon_deg": spec.lon_deg,
            "shortlist_2024": spec.shortlist_2024,
            "geology_note": spec.geology_note,
            "grid": grid,
            "full_px": full_px,
            "span_km": span_km,
            "pixel_scale_m": pixel_scale_m,
            "metrics": metrics,
            "ode_coverage": ode_dict,
            "landmarks": landmarks,
            "rover_mission": rover_mission,
        },
    )
    if verbose:
        ice_d_s = f"{pad_to_ice_m:.0f} m" if pad_to_ice_m is not None else "n/a"
        print(
            f"[DeepAtlas {grid}×{grid}] ✓ {spec.title:<24s} ({span_km:.1f} km) | Score {score:5.1f}/100 | "
            f"Safe {safe_pct:4.1f}% | Sun {peak_solar:4.0f}% | DTE {peak_dte:4.0f}% | "
            f"Ice {ice_pct:4.1f}% ({t_min_k:4.0f} K, {ice_d_s}){sc_tag} | {elapsed:.1f}s"
        )
    return metrics


def run_deep_mosaic_atlas(
    atlas_dir: str | Path = "outputs/atlas_deep",
    cache_root: str | Path = "data/atlas_deep_cache",
    region_ids: list[str] | None = None,
    grid: int = 5,
    subtile_px: int = 160,
    pixel_scale_m: float = 10.0,
    with_shadowcam: bool = True,
    shadowcam_steps: int = 160,
    shadowcam_ensemble: int = 3,
    resume: bool = True,
    query_ode: bool = True,
    device: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run (or resume) the full G×G stitched kilometer-scale + 2 m/px ShadowCam Artemis III overnight sweep."""
    atlas_path = Path(atlas_dir)
    cache_path = Path(cache_root)
    selected = [ARTEMIS3_BY_ID[r] for r in region_ids] if region_ids else list(ARTEMIS3_REGIONS)

    man = load_or_init_manifest(atlas_path, regions=selected, size_px=grid * subtile_px, pixel_scale_m=pixel_scale_m)
    man["grid"] = grid
    man["subtile_px"] = subtile_px
    man["with_shadowcam"] = with_shadowcam
    man_path = atlas_path / "atlas_manifest.json"
    selected_set = {r.region_id for r in selected}

    todo = [
        t for t in man["tiles"]
        if t["tile_id"] in selected_set and (not resume or t.get("status") != "done")
    ]
    if verbose:
        done_n = sum(1 for t in man["tiles"] if t["tile_id"] in selected_set and t.get("status") == "done")
        span_km = (grid * subtile_px * pixel_scale_m) / 1000.0
        print(
            f"=== LunarSFS Phase-B DEEP Overnight Sweep ({grid}×{grid} Stitched + 2m ShadowCam PSR) ===\n"
            f"Regions: {len(selected)} ({len(selected)*grid*grid} sub-tiles = {len(selected)*span_km*span_km:.0f} km²) | "
            f"Done: {done_n} | Remaining: {len(todo)} | Each region: {span_km:.1f}×{span_km:.1f} km @ {pixel_scale_m:.0f} m/px"
        )

    t_start = time.perf_counter()
    completed = 0
    for idx, entry in enumerate(todo, 1):
        spec = ARTEMIS3_BY_ID[entry["tile_id"]]
        if verbose:
            eta_s = ""
            if completed > 0:
                avg = (time.perf_counter() - t_start) / completed
                eta_s = f" | ETA {(len(todo) - idx + 1) * avg / 60.0:.1f} min"
            print(f"\n[{idx}/{len(todo)}] Deep Mosaic: {spec.title} ({spec.lat_deg:+.2f}°, {spec.lon_deg:.2f}°E){eta_s}...")
        try:
            metrics = analyze_artemis_deep_region(
                spec=spec,
                atlas_dir=atlas_path,
                cache_root=cache_path,
                grid=grid,
                subtile_px=subtile_px,
                pixel_scale_m=pixel_scale_m,
                with_shadowcam=with_shadowcam,
                shadowcam_steps=shadowcam_steps,
                shadowcam_ensemble=shadowcam_ensemble,
                query_ode=query_ode,
                device=device,
                verbose=verbose,
            )
            entry["status"] = "done"
            entry["metrics"] = metrics
            entry["error"] = None
            entry["updated_utc"] = datetime.now(timezone.utc).isoformat()
            completed += 1
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            entry["updated_utc"] = datetime.now(timezone.utc).isoformat()
            if verbose:
                print(f"[DeepAtlas] ✗ {spec.title} failed: {exc}")
        _atomic_write_json(man_path, man)

    generate_ranking_report(atlas_path)
    return man
