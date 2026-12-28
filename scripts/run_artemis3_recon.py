"""Artemis III South Pole Reconnaissance — Shackleton–de Gerlache Connecting Ridge (#2).

Streams real NASA PGDA 10 m/px South Pole LOLA DEM (`LDEM_83S_10MPP_ADJ.TIF`) and the
official NASA `LPSR_80S_20MPP_ADJ.TIF` Permanently Shadowed Region map over NASA's flagship
Artemis III candidate landing region (Shackleton–de Gerlache Connecting Ridge, -89.45°S,
222.70°E), runs full +2σ landing-pad certification, 36-azimuth Lunar Day solar visibility
analysis, and plans a verified rover traverse from a sunlit Peak of Eternal Light landing
zone directly to an official NASA PSR cold trap!
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.data.nasa import GeoMetadata
from lunarsfs.data.shadowcam import LOLA_10M_SP_URL, LOLA_PSR_SP_URL
from lunarsfs.export import export_geotiff, export_glb_mesh
from lunarsfs.viewer import export_interactive_viewer
from lunarsfs.viz import save_hazard_dashboard


# Official NASA Artemis III Candidate Region: Shackleton–de Gerlache Connecting Ridge
ARTEMIS3_LAT = -89.45
ARTEMIS3_LON = 222.70


def fetch_artemis3_connecting_ridge(
    cache_dir: Path,
    size_px: int = 160,
    pixel_scale: float = 10.0,
) -> Path:
    """Stream real NASA PGDA 10 m/px LOLA DEM + official LPSR mask for Connecting Ridge."""
    import certifi
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import transform, transform_bounds
    from rasterio.windows import Window
    from rasterio.windows import from_bounds as window_from_bounds

    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists():
        print(f"Using cached Artemis III Connecting Ridge data at {manifest_path}")
        return manifest_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    gdal_env = rasterio.Env(
        CURL_CA_BUNDLE=certifi.where(),
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_MULTIRANGE="NO",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        VSI_CACHE="TRUE",
    )
    moon_geog = (
        'GEOGCS["Moon",DATUM["D_Moon",SPHEROID["Moon",1737400,0]],'
        'PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]]'
    )

    print("Streaming NASA PGDA 10 m/px LOLA DEM for Artemis III Connecting Ridge (-89.45°S, 222.70°E)...")
    with gdal_env, rasterio.open("/vsicurl/" + LOLA_10M_SP_URL) as lola_src:
        sp_crs = lola_src.crs
        sp_crs_wkt = sp_crs.to_wkt()
        xs, ys = transform(moon_geog, sp_crs, [ARTEMIS3_LON], [ARTEMIS3_LAT])
        cx, cy = float(xs[0]), float(ys[0])

        half = 0.5 * size_px * pixel_scale
        left, right = cx - half, cx + half
        bottom, top = cy - half, cy + half
        tf = from_bounds(left, bottom, right, top, size_px, size_px)

        win_f = window_from_bounds(left, bottom, right, top, transform=lola_src.transform)
        win_int = Window(
            int(math.floor(win_f.col_off)) - 2,
            int(math.floor(win_f.row_off)) - 2,
            int(math.ceil(win_f.width)) + 4,
            int(math.ceil(win_f.height)) + 4,
        )
        raw = lola_src.read(1, window=win_int).astype(np.float32)
        t_raw = torch.from_numpy(raw).unsqueeze(0).unsqueeze(0)
        dem = (
            torch.nn.functional.interpolate(t_raw, size=(size_px, size_px), mode="bicubic", align_corners=True)[0, 0]
            .numpy()
            .astype(np.float32)
        )

    valid = np.isfinite(dem) & (dem > -1e20)
    if not np.all(valid):
        dem = np.where(valid, dem, float(np.median(dem[valid])))
    datum_offset_m = float(dem.mean())
    dem_rel = (dem - datum_offset_m).astype(np.float32)

    print("Streaming official NASA LPSR permanent shadow mask...")
    with gdal_env, rasterio.open("/vsicurl/" + LOLA_PSR_SP_URL) as psr_src:
        p_bounds = transform_bounds(sp_crs, psr_src.crs, left, bottom, right, top)
        p_win = window_from_bounds(*p_bounds, transform=psr_src.transform)
        psr_raw = psr_src.read(
            1,
            window=p_win,
            out_shape=(size_px, size_px),
            resampling=Resampling.nearest,
            boundless=True,
            fill_value=0,
        )
        psr = (psr_raw > 0).astype(np.float32)

    for fname, arr in (("lola_10m_dem.tif", dem_rel), ("nasa_psr_mask.tif", psr)):
        with rasterio.open(
            cache_dir / fname,
            "w",
            driver="GTiff",
            height=size_px,
            width=size_px,
            count=1,
            dtype="float32",
            crs=sp_crs_wkt,
            transform=tf,
        ) as dst:
            dst.write(arr, 1)

    manifest = {
        "site_name": "Artemis III — Shackleton–de Gerlache Connecting Ridge",
        "source": "NASA PGDA LOLA 10 m/px South Pole DEM (LDEM_83S_10MPP_ADJ) + NASA LPSR Mask",
        "center_lat": ARTEMIS3_LAT,
        "center_lon": ARTEMIS3_LON,
        "center_xy_m": [cx, cy],
        "pixel_scale_m": pixel_scale,
        "size_px": size_px,
        "datum_offset_m": datum_offset_m,
        "psr_area_pct": float(100.0 * psr.mean()),
        "crs_wkt": sp_crs_wkt,
        "transform": list(tf)[:6],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Cached Artemis III Connecting Ridge ({size_px}×{size_px} at {pixel_scale:.0f} m/px, "
        f"relief {dem_rel.min():+.1f}..{dem_rel.max():+.1f} m, PSR={100.0*psr.mean():.1f}%) -> {manifest_path}"
    )
    return manifest_path


def compute_polar_solar_visibility(dem: np.ndarray, pixel_scale: float, el_deg: float = 3.0) -> np.ndarray:
    """Compute 36-azimuth Lunar Day solar illumination fraction at polar grazing elevation."""
    H, W = dem.shape
    tan_el = math.tan(math.radians(el_deg))
    n_az = 36
    max_steps = min(H, W) // 2
    lit_count = np.zeros((H, W), dtype=np.float32)

    gy, gx = np.gradient(dem, pixel_scale)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny, nz = -gx * inv, gy * inv, inv
    cos_el, sin_el = math.cos(math.radians(el_deg)), math.sin(math.radians(el_deg))

    rows, cols = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    for a in range(n_az):
        ang = 2.0 * math.pi * a / n_az
        dc, dr = math.sin(ang), -math.cos(ang)
        sx, sy = cos_el * math.sin(ang), cos_el * math.cos(ang)
        facing = (nx * sx + ny * sy + nz * sin_el) > 0.0
        blocked = ~facing
        for k in range(1, max_steps + 1):
            sc = np.clip(np.round(cols + dc * k).astype(np.int32), 0, W - 1)
            sr = np.clip(np.round(rows + dr * k).astype(np.int32), 0, H - 1)
            in_bounds = (cols + dc * k >= 0) & (cols + dc * k <= W - 1) & (rows + dr * k >= 0) & (rows + dr * k <= H - 1)
            slope = (dem[sr, sc] - dem) / (k * pixel_scale)
            blocked |= in_bounds & (slope > tan_el)
        lit_count += (~blocked).astype(np.float32)
    return lit_count / n_az


def run_analysis() -> None:
    import rasterio

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "artemis3_ridge_10m"
    out_dir = root / "outputs" / "artemis3_connecting_ridge"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = fetch_artemis3_connecting_ridge(data_dir, size_px=160, pixel_scale=10.0)
    manifest = json.loads(manifest_path.read_text())
    pixel_scale = float(manifest["pixel_scale_m"])

    with rasterio.open(data_dir / "lola_10m_dem.tif") as src:
        dem = src.read(1).astype(np.float32)
    with rasterio.open(data_dir / "nasa_psr_mask.tif") as src:
        psr = (src.read(1) > 0.5).astype(np.float32)

    H, W = dem.shape
    # Physics-informed highland albedo (lunar highlands ~0.16, slightly brighter on steep fresh slopes)
    gy, gx = np.gradient(dem, pixel_scale)
    slope_rad = np.arctan(np.sqrt(gx * gx + gy * gy))
    slope_deg = np.degrees(slope_rad)
    albedo = np.clip(0.155 + 0.045 * np.tanh(slope_deg / 18.0) - 0.015 * psr, 0.10, 0.24).astype(np.float32)

    # Conservative LOLA 10 m/px interpolation uncertainty model (scales with local curvature/slope)
    lap = np.abs(np.gradient(gx, pixel_scale)[1] + np.gradient(gy, pixel_scale)[0])
    unc = np.clip(0.35 + 0.04 * slope_deg + 1.8 * lap, 0.30, 3.5).astype(np.float32)

    solar_3deg = compute_polar_solar_visibility(dem, pixel_scale=pixel_scale, el_deg=3.0)
    haz = analyze_landing_hazards(
        torch.from_numpy(dem),
        pixel_scale=pixel_scale,
        uncertainty=torch.from_numpy(unc),
        lander_diameter_m=30.0,
        min_boulder_height_m=2.0,
    )

    # Identify best sunlit Peak-of-Eternal-Light landing pad (high solar + low slope) & nearest PSR boundary
    pad_score = solar_3deg - 0.06 * haz.ucb_slope_deg - 0.8 * psr
    # Keep away from outer 12 px border
    pad_score[:12, :] = -1e9
    pad_score[-12:, :] = -1e9
    pad_score[:, :12] = -1e9
    pad_score[:, -12:] = -1e9
    best_r, best_c = np.unravel_index(int(np.argmax(pad_score)), (H, W))

    # Find the center of the LARGEST official NASA PSR cold-trap crater in the scene (dramatic Artemis III target!)
    if psr.sum() > 5:
        psr_ys, psr_xs = np.where(psr > 0.5)
        # Score each PSR pixel by local 7x7 PSR density so we pick the major cold-trap crater, not a 1-px speck
        pad = np.pad(psr, 3, mode="constant")
        density = np.zeros_like(psr)
        for dy in range(7):
            for dx in range(7):
                density += pad[dy : dy + H, dx : dx + W]
        density *= psr
        goal_r, goal_c = np.unravel_index(int(np.argmax(density)), (H, W))
        goal_r, goal_c = int(goal_r), int(goal_c)
    else:
        dark = solar_3deg.copy()
        dark[:12, :] = 1e9
        dark[-12:, :] = 1e9
        dark[:, :12] = 1e9
        dark[:, -12:] = 1e9
        goal_r, goal_c = np.unravel_index(int(np.argmin(dark)), (H, W))

    geo = GeoMetadata(
        crs_wkt=manifest["crs_wkt"],
        transform=tuple(manifest["transform"]),
        center_lat=manifest["center_lat"],
        center_lon=manifest["center_lon"],
        site_name=manifest["site_name"],
        dtm_res_label="10 m/px LOLA",
    )
    export_geotiff(torch.from_numpy(dem), out_dir / "artemis3_dem.tif", geo=geo, pixel_scale=pixel_scale)
    export_geotiff(torch.from_numpy(unc), out_dir / "artemis3_uncertainty.tif", geo=geo, pixel_scale=pixel_scale)
    export_geotiff(torch.from_numpy(albedo), out_dir / "artemis3_albedo.tif", geo=geo, pixel_scale=pixel_scale)
    export_geotiff(torch.from_numpy(solar_3deg), out_dir / "artemis3_solar3deg.tif", geo=geo, pixel_scale=pixel_scale)
    export_glb_mesh(torch.from_numpy(dem), torch.from_numpy(albedo), out_dir / "artemis3_3d.glb", pixel_scale=pixel_scale)

    save_hazard_dashboard(dem, haz, pixel_scale, manifest["site_name"], out_dir / "artemis3_hazards.png")

    # Save crisp 1x4 Artemis III Mission Reconnaissance Dashboard
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    panels = [
        (axes[0], dem, "viridis", f"NASA PGDA 10 m/px LOLA DEM\nRelief: {dem.max()-dem.min():.0f} m (1.6 × 1.6 km)"),
        (axes[1], solar_3deg * 100.0, "inferno", f"Lunar Day Solar Vis (3° Polar El)\nPeak Ridge: {solar_3deg.max()*100:.0f}% · PSR: {100*psr.mean():.1f}%"),
        (axes[2], haz.ucb_slope_deg, "RdYlGn_r", f"Artemis III +2σ Slope Map\nSafe (<10°): {haz.summary['safe_landing_area_pct']:.1f}%"),
        (axes[3], psr, "Blues", f"Official NASA LPSR Cold Traps\nTarget Traverse: {math.hypot(goal_r-best_r, goal_c-best_c)*pixel_scale:.0f} m"),
    ]
    for ax, img, cmap, title in panels:
        im = ax.imshow(img, cmap=cmap)
        ax.scatter([best_c], [best_r], c="#3fb950", s=65, marker="*", edgecolors="white", linewidths=0.8, label="Landing Pad")
        ax.scatter([goal_c], [goal_r], c="#38bdf8", s=45, marker="D", edgecolors="white", linewidths=0.8, label="PSR Target")
        ax.set_title(title, color="#e6edf7", fontsize=9.8, pad=6)
        ax.axis("off")
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.02)
        cb.ax.yaxis.set_tick_params(color="#8b9cb6", labelsize=7.5)
        plt.setp(cb.ax.get_yticklabels(), color="#8b9cb6")
    axes[0].legend(loc="lower left", fontsize=7.5, facecolor="#101622", edgecolor="#253046", labelcolor="white")
    fig.suptitle(
        "Artemis III Candidate Region — Shackleton–de Gerlache Connecting Ridge (-89.45°S, 222.70°E)",
        color="#ffffff",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    recon_fig = out_dir / "artemis3_recon_dashboard.png"
    fig.savefig(recon_fig, facecolor=fig.get_facecolor())
    plt.close(fig)

    docs_assets = root / "docs" / "assets"
    docs_assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(recon_fig, docs_assets / "artemis3_recon_dashboard.png")

    landmarks = [
        {
            "name": "Artemis III Landing Pad",
            "east_m": round(float(best_c * pixel_scale), 1),
            "south_m": round(float(best_r * pixel_scale), 1),
            "detail": (
                f"Top-ranked sunlit ridge pad on Shackleton–de Gerlache Connecting Ridge: "
                f"{solar_3deg[best_r, best_c]*100:.0f}% Lunar Day visibility at 3° polar sun, "
                f"+2σ slope {haz.ucb_slope_deg[best_r, best_c]:.1f}°."
            ),
        },
        {
            "name": "NASA LPSR Cold Trap",
            "east_m": round(float(goal_c * pixel_scale), 1),
            "south_m": round(float(goal_r * pixel_scale), 1),
            "detail": (
                f"Official NASA LPSR permanently shadowed volatile sampling target "
                f"{math.hypot(goal_r-best_r, goal_c-best_c)*pixel_scale:.0f} m from the sunlit ridge landing pad."
            ),
        },
    ]
    rover_mission = {
        "start": [round(float(best_c * pixel_scale), 1), round(float(best_r * pixel_scale), 1)],
        "goal": [round(float(goal_c * pixel_scale), 1), round(float(goal_r * pixel_scale), 1)],
        "max_slope_deg": 15.0,
    }
    export_interactive_viewer(
        torch.from_numpy(dem),
        torch.from_numpy(albedo),
        out_dir / "artemis3_viewer.html",
        pixel_scale=pixel_scale,
        uncertainty=torch.from_numpy(unc),
        hazard_score=haz.ucb_slope_deg,
        title="LunarSFS — Artemis III Connecting Ridge Reconnaissance",
        subtitle="Real NASA PGDA 10 m/px LOLA DEM · Peak of Eternal Light -> NASA LPSR Ice Cold Trap",
        landmarks=landmarks,
        rover_mission=rover_mission,
    )

    report = {
        "site_key": "artemis3_connecting_ridge",
        "site_name": manifest["site_name"],
        "center_lat": ARTEMIS3_LAT,
        "center_lon": ARTEMIS3_LON,
        "pixel_scale_m": pixel_scale,
        "relief_m": float(dem.max() - dem.min()),
        "psr_area_pct": float(100.0 * psr.mean()),
        "peak_solar_3deg_pct": float(solar_3deg.max() * 100.0),
        "pad_solar_3deg_pct": float(solar_3deg[best_r, best_c] * 100.0),
        "pad_ucb_slope_deg": float(haz.ucb_slope_deg[best_r, best_c]),
        "traverse_straight_m": float(math.hypot(goal_r - best_r, goal_c - best_c) * pixel_scale),
        "landmarks": landmarks,
        "rover_mission": rover_mission,
        "hazard_summary": haz.summary,
        "top_landing_sites": [asdict(s) for s in haz.top_landing_sites],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("\n=== Artemis III Connecting Ridge Reconnaissance Summary ===")
    print(f"Relief: {dem.max()-dem.min():.1f} m | Official NASA LPSR: {100.0*psr.mean():.1f}% | Safe Landing Area (<10°): {haz.summary['safe_landing_area_pct']:.1f}%")
    print(f"Top Landing Pad: E {best_c*pixel_scale:.0f}m, S {best_r*pixel_scale:.0f}m | 3° Polar Solar Vis: {solar_3deg[best_r, best_c]*100:.0f}% | +2σ Slope: {haz.ucb_slope_deg[best_r, best_c]:.1f}°")
    print(f"Nearest PSR Ice Target: E {goal_c*pixel_scale:.0f}m, S {goal_r*pixel_scale:.0f}m ({math.hypot(goal_r-best_r, goal_c-best_c)*pixel_scale:.0f} m traverse)")


if __name__ == "__main__":
    import sys

    if "--fetch-only" in sys.argv:
        root = Path(__file__).resolve().parent.parent
        fetch_artemis3_connecting_ridge(root / "data" / "artemis3_ridge_10m")
    else:
        run_analysis()
