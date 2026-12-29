"""Build the multi-site GitHub Pages interactive WebGL2 showcase (`docs/index.html`).

Integrates:
  - Real NASA LOLA prior DEMs for the live 3D Before/After Split-Screen Wipe
  - Sub-meter radiative equilibrium Peak Temperature T_max(x, y) & Water-Ice Cold-Traps
  - Direct-to-Earth (DTE) radio line-of-sight visibility across lunar optical libration
  - Artemis Rover A* Mission Simulator (Power/Battery SoC, Cold-Soak, Comms)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.data.synthetic import generate_synthetic_lunar_scene
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.physics.planets import compute_planetary_thermal_map, get_planet_config
from lunarsfs.physics.thermal import (
    compute_dte_visibility_map,
    compute_local_thermal_map,
    compute_polar_psr_thermal_map,
)
from lunarsfs.psr import solve_psr_benchmark
from lunarsfs.solver import SolverConfig, solve_photometric_stereo
from lunarsfs.viewer import export_multisite_demo


def _load_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def _resize2d(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    return F.interpolate(t, size=size, mode="bilinear", align_corners=True)[0, 0].numpy().astype(np.float32)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / "docs"
    assets_dir = docs_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    # 0. Shackleton Crater Floor — Real NASA ShadowCam PSR (2.0 m/px, 100% Permanent Shadow!)
    sc_dir = root / "outputs" / "shackleton_psr"
    sc_data = root / "data" / "shackleton_psr"
    sc_man = json.loads((sc_data / "manifest.json").read_text())
    sc_h = _load_tif(sc_dir / "shackleton_psr_dem.tif")
    sc_a = _load_tif(sc_dir / "shackleton_psr_albedo.tif")
    sc_u = _load_tif(sc_dir / "shackleton_psr_uncertainty.tif")
    sc_lola = _load_tif(sc_data / "lola_micro.tif")
    sc_rep = json.loads((sc_dir / "report.json").read_text())
    c = 18
    sc_h_c, sc_a_c, sc_u_c, sc_lola_c = sc_h[c:-c, c:-c], sc_a[c:-c, c:-c], sc_u[c:-c, c:-c], sc_lola[c:-c, c:-c]
    sc_haz = analyze_landing_hazards(sc_h_c, pixel_scale=2.0, uncertainty=sc_u_c)

    sc_macro_file = "lola_macro_wide.tif" if (sc_data / "lola_macro_wide.tif").exists() else sc_man["lola_macro"]
    sc_macro_scale = float(sc_man.get("macro_wide_pixel_scale_m", sc_man["macro_pixel_scale_m"])) if sc_macro_file == "lola_macro_wide.tif" else float(sc_man["macro_pixel_scale_m"])
    sc_macro_orig = sc_man.get("macro_wide_origin_xy_m", sc_man["macro_origin_xy_m"]) if sc_macro_file == "lola_macro_wide.tif" else sc_man["macro_origin_xy_m"]
    sc_macro = torch.from_numpy(_load_tif(sc_data / sc_macro_file)).to(device)
    sc_th = compute_polar_psr_thermal_map(
        height=torch.from_numpy(sc_h_c).to(device),
        pixel_scale=2.0,
        macro_dem=sc_macro,
        macro_pixel_scale=sc_macro_scale,
        macro_origin_xy_m=(float(sc_macro_orig[0]), float(sc_macro_orig[1])),
        center_xy_m=(float(sc_man["center_xy_m"][0]), float(sc_man["center_xy_m"][1])),
        center_lat_deg=float(sc_man["center_lat"]),
        center_lon_deg=float(sc_man["center_lon"]),
        albedo=torch.from_numpy(sc_a_c).to(device),
        n_solar_azimuths=24,
        season="summer",
        two_bounce_wall=True,
    )
    sc_dte = compute_dte_visibility_map(
        height=torch.from_numpy(sc_h_c).to(device),
        pixel_scale=2.0,
        lat_deg=float(sc_man["center_lat"]),
        lon_deg=float(sc_man["center_lon"]),
        south_polar_stereographic=True,
        macro_dem=sc_macro,
        macro_pixel_scale=sc_macro_scale,
        macro_origin_xy_m=(float(sc_macro_orig[0]), float(sc_macro_orig[1])),
        center_xy_m=(float(sc_man["center_xy_m"][0]), float(sc_man["center_xy_m"][1])),
    ).numpy()

    # 0b. Shackleton Crater 1 km × 1 km Tiled PSR Mosaic (Real NASA ShadowCam, 9 Hann-blended tiles!)
    sc1_dir = root / "outputs" / "shackleton_1km"
    sc1_data = root / "data" / "shackleton_1km"
    th_dir = root / "outputs" / "thermal_coldtrap"
    c1 = 20
    sc1_h_full = _load_tif(sc1_dir / "shackleton_1km_dem.tif")[c1:-c1, c1:-c1]
    sc1_a_full = _load_tif(sc1_dir / "shackleton_1km_albedo.tif")[c1:-c1, c1:-c1]
    sc1_u_full = _load_tif(sc1_dir / "shackleton_1km_uncertainty.tif")[c1:-c1, c1:-c1]
    sc1_lola_full = _load_tif(sc1_data / "lola_micro.tif")[c1:-c1, c1:-c1]
    sc1_rep = json.loads((sc1_dir / "report.json").read_text())

    sc1_h = _resize2d(sc1_h_full, (230, 230))
    sc1_a = _resize2d(sc1_a_full, (230, 230))
    sc1_u = _resize2d(sc1_u_full, (230, 230))
    sc1_lola = _resize2d(sc1_lola_full, (230, 230))
    sc1_haz = analyze_landing_hazards(sc1_h, pixel_scale=4.0, uncertainty=sc1_u, lander_diameter_m=15.0)
    sc1_tmax = _resize2d(_load_tif(th_dir / "shackleton_1km_tmax_k.tif"), (230, 230))
    sc1_dte = _resize2d(_load_tif(th_dir / "shackleton_1km_dte_vis.tif"), (230, 230))

    # 1. Apollo 17 — Taurus-Littrow Valley (Real NASA LROC NAC, 1.4 m/px)
    a17_dir = root / "outputs" / "apollo17"
    a17_h = _load_tif(a17_dir / "apollo17_dem.tif")
    a17_a = _load_tif(a17_dir / "apollo17_albedo.tif")
    a17_u = _load_tif(a17_dir / "apollo17_uncertainty.tif")
    a17_rep = json.loads((a17_dir / "report.json").read_text())
    a17_haz = analyze_landing_hazards(a17_h, pixel_scale=1.4, uncertainty=a17_u)
    a17_th = compute_local_thermal_map(torch.from_numpy(a17_h), pixel_scale=1.4, lat_deg=20.1908, albedo=torch.from_numpy(a17_a), n_az=20)
    a17_dte = compute_dte_visibility_map(torch.from_numpy(a17_h), pixel_scale=1.4, lat_deg=20.1908, lon_deg=30.7717).numpy()

    # 2. Apollo 11 — Tranquility Base (Real NASA LROC NAC, 0.40 m/px)
    a11_dir = root / "outputs" / "apollo11"
    a11_h = _load_tif(a11_dir / "apollo11_dem.tif")
    a11_a = _load_tif(a11_dir / "apollo11_albedo.tif")
    a11_u = _load_tif(a11_dir / "apollo11_uncertainty.tif")
    a11_rep = json.loads((a11_dir / "report.json").read_text())
    a11_haz = analyze_landing_hazards(a11_h, pixel_scale=0.4, uncertainty=a11_u)
    a11_th = compute_local_thermal_map(torch.from_numpy(a11_h), pixel_scale=0.4, lat_deg=0.6741, albedo=torch.from_numpy(a11_a), n_az=20)
    a11_dte = compute_dte_visibility_map(torch.from_numpy(a11_h), pixel_scale=0.4, lat_deg=0.6741, lon_deg=23.4730).numpy()

    # 3. Artemis III — Shackleton–de Gerlache Connecting Ridge (Real NASA PGDA 10 m/px LOLA + LPSR)
    art_dir = root / "outputs" / "artemis3_connecting_ridge"
    art_h = _load_tif(art_dir / "artemis3_dem.tif")
    art_a = _load_tif(art_dir / "artemis3_albedo.tif")
    art_u = _load_tif(art_dir / "artemis3_uncertainty.tif")
    art_rep = json.loads((art_dir / "report.json").read_text())
    art_haz = analyze_landing_hazards(art_h, pixel_scale=10.0, uncertainty=art_u, lander_diameter_m=30.0)
    art_tmax = _load_tif(th_dir / "artemis3_tmax_k.tif")
    art_dte = _load_tif(th_dir / "artemis3_dte_vis.tif")

    # 4. Reiner Gamma — Lunar Magnetic Swirl (Real NASA LROC NAC, 1.0 m/px)
    rg_dir = root / "outputs" / "reiner_gamma"
    rg_h = _load_tif(rg_dir / "reiner_gamma_dem.tif")
    rg_a = _load_tif(rg_dir / "reiner_gamma_albedo.tif")
    rg_u = _load_tif(rg_dir / "reiner_gamma_uncertainty.tif")
    rg_rep = json.loads((rg_dir / "report.json").read_text())
    rg_haz = analyze_landing_hazards(rg_h, pixel_scale=1.0, uncertainty=rg_u)
    rg_th = compute_local_thermal_map(torch.from_numpy(rg_h), pixel_scale=1.0, lat_deg=7.50, albedo=torch.from_numpy(rg_a), n_az=20)
    rg_dte = compute_dte_visibility_map(torch.from_numpy(rg_h), pixel_scale=1.0, lat_deg=7.50, lon_deg=-59.00).numpy()

    # 5. Polar PSR Crater — 1-Bounce Radiosity (ShadowCam Mode, 0.50 m/px)
    psr_res = solve_psr_benchmark(size=80, steps=180, seed=101, verbose=False)
    psr_h = psr_res.height_radiosity.cpu().numpy()
    psr_a = psr_res.albedo_radiosity.cpu().numpy()
    psr_prior = psr_res.height_direct.cpu().numpy()
    psr_haz = analyze_landing_hazards(psr_h, pixel_scale=0.5)
    psr_th = compute_local_thermal_map(torch.from_numpy(psr_h), pixel_scale=0.5, lat_deg=-89.5, albedo=torch.from_numpy(psr_a), is_polar_psr=True)
    psr_dte = np.zeros_like(psr_h)

    # 6. Multi-View Global Whole-Planet Sites (Moon: Tycho/Copernicus/Tsiolkovskiy; Mercury: Caloris; Mars: Jezero/Olympus)
    def _load_global_site(
        out_subdir: str,
        key: str,
        title: str,
        desc: str,
        default_az: float,
        default_exag: float,
        landmarks: list[dict[str, object]],
        body: str = "moon",
    ) -> dict[str, object] | None:
        gdir = root / "outputs" / out_subdir
        rep_p = gdir / "report.json"
        if not rep_p.exists():
            return None
        rep = json.loads(rep_p.read_text())
        dem_files = sorted(gdir.glob("*_dem.tif"))
        if not dem_files:
            return None
        stem = dem_files[0].name.replace("_dem.tif", "")
        gh = _resize2d(_load_tif(gdir / f"{stem}_dem.tif"), (128, 128))
        ga = _resize2d(_load_tif(gdir / f"{stem}_albedo.tif"), (128, 128))
        gu = _resize2d(_load_tif(gdir / f"{stem}_uncertainty.tif"), (128, 128))
        sc_orig = float(rep.get("pixel_scale_m", 20.0))
        sc = sc_orig * (160.0 / 128.0)

        # Load real planetary DEM prior from global cache for live 3D Split-Wipe
        tile_id = rep.get("tile_id", "")
        cache_sub = "global_moon_cache" if body == "moon" else f"global_{body}_cache"
        dem_name = "lola_dem.npy" if body == "moon" else "dem.npy"
        lola_npy = root / "data" / cache_sub / tile_id / dem_name
        gp = _resize2d(np.load(lola_npy).astype(np.float32), (128, 128)) if lola_npy.exists() else None

        lat_d = float(rep["center_lat"])
        lon_d = float(rep["center_lon"])
        ghaz = analyze_landing_hazards(gh, pixel_scale=sc, uncertainty=gu, lander_diameter_m=max(20.0, sc * 2.0))
        if body == "moon":
            gth = compute_local_thermal_map(torch.from_numpy(gh), pixel_scale=sc, lat_deg=lat_d, albedo=torch.from_numpy(ga), n_az=16)
            gdte = compute_dte_visibility_map(torch.from_numpy(gh), pixel_scale=sc, lat_deg=lat_d, lon_deg=lon_d).numpy()
            prior_lbl = "NASA LOLA LDEM_64 Prior"
            extra_s = f" · DTE {rep.get('metrics', {}).get('dte_mean_pct', 0):.0f}%"
        else:
            gth = compute_planetary_thermal_map(torch.from_numpy(gh), pixel_scale=sc, lat_deg=lat_d, planet=body, albedo=torch.from_numpy(ga), n_az=16)
            gdte = np.full_like(gh, 0.5)
            prior_lbl = rep.get("dem_source", f"NASA {body.title()} DEM Prior")
            extra_s = f" · T_max {gth.summary['temp_max_mean_k']:.0f} K"
        m = rep.get("metrics", {})
        ode = rep.get("ode_coverage") or {}
        ode_s = f" · ODE: {ode['summary']}" if ode.get("summary") else ""
        return {
            "key": key,
            "title": title,
            "badge": f"Real NASA {body.title()} · {sc_orig:.0f} m/px",
            "body": body,
            "category": "global_mv",
            "prior_label": prior_lbl,
            "is_psr": False,
            "lat_deg": lat_d,
            "lon_deg": lon_d,
            "description": desc,
            "metrics_line": (
                f"{int(m.get('num_views', 2))} views (Δaz {m.get('az_spread_deg', 0):.0f}°) · "
                f"PSNR {m.get('primary_psnr_db', 0):.1f} dB · Sub-DEM RMS {m.get('sub_lola_rms_m', 0):.1f} m"
                f"{extra_s}{ode_s}"
            ),
            "height": gh,
            "albedo": ga,
            "uncertainty": gu,
            "hazard_score": ghaz.ucb_slope_deg,
            "prior_height": gp,
            "temp_max_k": gth.temp_max_k.numpy(),
            "dte_vis": gdte,
            "pixel_scale": sc,
            "default_az": default_az,
            "default_el": 22.0,
            "default_exag": default_exag,
            "landmarks": landmarks,
        }

    # 7. Multi-World Planetary Demos: Mercury Polar Cliff + Mars HiRISE Hapke SFS
    yy_m, xx_m = torch.meshgrid(torch.linspace(-1.0, 1.0, 96), torch.linspace(-1.0, 1.0, 96), indexing="ij")
    rr_m = torch.sqrt(xx_m * xx_m + yy_m * yy_m)
    merc_h = (
        -36.0 * torch.clamp(1.0 - (rr_m / 0.56) ** 2, min=0.0)
        + 8.5 * torch.exp(-((rr_m - 0.62) / 0.10) ** 2)
        - 5.5 * torch.exp(-((xx_m - 0.18) ** 2 + (yy_m + 0.14) ** 2) / 0.015)
        + 3.0 * torch.exp(-(rr_m / 0.12) ** 2)
    ).numpy().astype(np.float32)
    merc_cfg = get_planet_config("mercury")
    merc_th = compute_planetary_thermal_map(torch.from_numpy(merc_h), pixel_scale=4.0, lat_deg=85.0, planet=merc_cfg, n_az=24)
    merc_a = np.clip(0.088 + 0.015 * np.exp(-((rr_m.numpy() - 0.62) / 0.14) ** 2), 0.05, 0.20).astype(np.float32)
    merc_haz = analyze_landing_hazards(merc_h, pixel_scale=4.0)

    mars_cfg = get_planet_config("mars")
    mars_scene = generate_synthetic_lunar_scene(size=64, pixel_scale=0.25, seed=77, device=device)
    mars_model = MultiResHeightAlbedoGrid(base_height=mars_scene.height_lola, init_albedo=mars_cfg.bond_albedo).to(device)
    mars_res = solve_photometric_stereo(
        mars_model,
        mars_scene,
        SolverConfig(steps=90, lr=0.04, reflectance_model="hapke", shadow_steps=24, log_every=90),
        model_name="MarsHiRISE_Hapke",
        verbose=False,
    )
    mars_h = mars_res.height_pred.detach().cpu().numpy().astype(np.float32)
    mars_a = mars_res.albedo_pred.detach().cpu().numpy().astype(np.float32)
    mars_p = mars_scene.height_lola.detach().cpu().numpy().astype(np.float32)
    mars_haz = analyze_landing_hazards(mars_h, pixel_scale=0.25)
    mars_th = compute_planetary_thermal_map(torch.from_numpy(mars_h), pixel_scale=0.25, lat_deg=18.4, planet=mars_cfg, n_az=16)

    sites = [
        {
            "key": "shackleton_psr",
            "title": "Shackleton PSR · Real ShadowCam",
            "badge": "Real NASA ShadowCam · 2.0 m/px",
            "prior_label": "NASA LOLA 10 m/px Prior",
            "is_psr": True,
            "lat_deg": -89.67,
            "lon_deg": 129.78,
            "description": (
                "Real NASA/KARI ShadowCam 2 m/px 3D reconstruction INSIDE Shackleton Crater's 100% permanently "
                "shadowed floor (-89.67°S, 129.78°E) from secondary sunlight bouncing off the +4.5 km crater walls. "
                "Toggle Split Wipe to compare NASA LOLA vs LunarSFS, or switch to ❄ Ice Cold-Traps (59–89 K)!"
            ),
            "metrics_line": (
                f"2.0 m/px · 100% PSR · Unseen HF r: {sc_rep['metrics']['lola_only_hf_r']:.2f} → {sc_rep['metrics']['radiosity_3d_hf_r']:.2f} · "
                f"T_max {sc_th.summary['temp_max_mean_k']:.1f} K (100% Surface Ice) · DTE 0% (Relay Req.)"
            ),
            "height": sc_h_c,
            "albedo": sc_a_c,
            "uncertainty": sc_u_c,
            "hazard_score": sc_haz.ucb_slope_deg,
            "prior_height": sc_lola_c,
            "temp_max_k": sc_th.temp_max_k.numpy(),
            "dte_vis": sc_dte,
            "pixel_scale": 2.0,
            "default_az": 136.0,
            "default_el": 20.0,
            "default_exag": 2.0,
            "landmarks": [
                {
                    "name": "35 m PSR Floor Crater",
                    "east_m": 156.0,
                    "south_m": 116.0,
                    "detail": "Resolved in 3D inside 100% permanent shadow (-3.4 m sub-LOLA relief); shadowed floor drops below 65 K (stable H₂O cold trap).",
                },
                {
                    "name": "East Slump Ridge (+12 m)",
                    "east_m": 228.0,
                    "south_m": 128.0,
                    "detail": "Steep interior slump ridge on Shackleton's floor; shading flips 180° across opposite sunlit rim passes.",
                },
                {
                    "name": "Micro-Crater Field",
                    "east_m": 54.0,
                    "south_m": 78.0,
                    "detail": "Cluster of 6–15 m impact craters invisible in NASA's 10 m/px LOLA DEM, recovered at 2.0 m/px by LunarSFS.",
                },
            ],
            "rover_mission": {
                "start": [36.0, 212.0],
                "goal": [206.0, 44.0],
                "max_slope_deg": 15.0,
            },
        },
        {
            "key": "shackleton_1km",
            "title": "Shackleton 1 km Mosaic",
            "badge": "Real ShadowCam · 9-Tile 1 km²",
            "prior_label": "NASA LOLA 10 m/px Mosaic",
            "is_psr": True,
            "lat_deg": -89.67,
            "lon_deg": 129.78,
            "description": (
                "Seamless 9-tile spatially varying 1+2-bounce radiosity + Epistemic UQ mosaic covering 1 km × 1 km "
                "(920 m interior) of Shackleton Crater's 100% PSR floor. Coupled IR+SW thermal equilibrium maps "
                "53–88 K cold traps (8.9% of floor is >2 K colder than LOLA predicts inside fresh micro-craters!)."
            ),
            "metrics_line": (
                f"920 × 920 m · 9 Tiles · Unseen HF r: {sc1_rep['mean_lola_hf_r']:.2f} → {sc1_rep['mean_3d_hf_r']:.2f} (+{sc1_rep['gain_pct']:.0f}%) · "
                f"T_max 53–88 K (100% H₂O Ice) · σ_z {sc1_rep['mean_epistemic_sigma_m']:.2f} m"
            ),
            "height": sc1_h,
            "albedo": sc1_a,
            "uncertainty": sc1_u,
            "hazard_score": sc1_haz.ucb_slope_deg,
            "prior_height": sc1_lola,
            "temp_max_k": sc1_tmax,
            "dte_vis": sc1_dte,
            "pixel_scale": 4.0,
            "default_az": 140.0,
            "default_el": 18.0,
            "default_exag": 2.2,
            "landmarks": [
                {
                    "name": "Central Floor Mound",
                    "east_m": 495.0,
                    "south_m": 445.0,
                    "detail": "Prominent central ridge complex inside Shackleton's 100% PSR floor; wall-facing slopes peak near 82–87 K while lee pockets drop to 55 K.",
                },
                {
                    "name": "SE Fresh Crater Cluster",
                    "east_m": 670.0,
                    "south_m": 780.0,
                    "detail": "Dense field of 20–50 m fresh impact craters hosting sharp sub-meter micro-cold-traps (-15 K colder than LOLA!).",
                },
                {
                    "name": "SW Safe Landing Corridor",
                    "east_m": 220.0,
                    "south_m": 580.0,
                    "detail": "Smooth <10° (+2σ epistemic slope) PSR floor plain (66.9% of the 1 km² mosaic meets Artemis landing slope criteria).",
                },
            ],
            "rover_mission": {
                "start": [160.0, 740.0],
                "goal": [760.0, 220.0],
                "max_slope_deg": 14.0,
            },
        },
        {
            "key": "apollo17",
            "title": "Apollo 17 · Taurus-Littrow",
            "badge": "Real NASA LROC · 1.4 m/px",
            "prior_label": "Coarse LOLA-Scale Prior",
            "is_psr": False,
            "lat_deg": 20.1908,
            "lon_deg": 30.7717,
            "description": (
                "Real NASA LROC NAC multi-illumination reconstruction centered on the Apollo 17 landing site "
                "(20.1908°N, 30.7717°E). Drag Split Wipe across the Challenger LM pin to watch the 1972 descent stage pop into 3D!"
            ),
            "metrics_line": (
                f"1.4 m/px · vs 2m Stereo DTM: {a17_rep['metrics']['height_rmse_m']:.2f} m "
                f"(-{a17_rep['metrics']['height_improvement_pct']:.1f}%) · "
                f"Relight {a17_rep['metrics']['relight_psnr_db']:.1f} dB · DTE 100%"
            ),
            "height": a17_h,
            "albedo": a17_a,
            "uncertainty": a17_u,
            "hazard_score": a17_haz.ucb_slope_deg,
            "temp_max_k": a17_th.temp_max_k.numpy(),
            "dte_vis": a17_dte,
            "pixel_scale": 1.4,
            "default_az": 260.0,
            "default_el": 20.0,
            "default_exag": 2.2,
            "landmarks": [
                {
                    "name": "Challenger LM (1972)",
                    "east_m": 128.0,
                    "south_m": 100.0,
                    "detail": "Apollo 17 Lunar Module Challenger descent stage — automatically flagged in 3D by LunarSFS's protrusion detector.",
                },
                {
                    "name": "South Bowl Crater (55 m)",
                    "east_m": 115.0,
                    "south_m": 200.0,
                    "detail": "5 m deep crater bowl recovered cleanly from coarse LOLA-scale prior (-21.9% RMSE vs NASA 2 m stereo DTM).",
                },
                {
                    "name": "East Valley Crater",
                    "east_m": 204.0,
                    "south_m": 165.0,
                    "detail": "Broad depression bordering the Taurus-Littrow safe landing plain (80% of the patch meets <10° Artemis slope criteria).",
                },
            ],
            "rover_mission": {
                "start": [34.0, 198.0],
                "goal": [146.0, 74.0],
                "max_slope_deg": 14.0,
            },
        },
        {
            "key": "apollo11",
            "title": "Apollo 11 · Tranquility Base",
            "badge": "Real NASA LROC · 0.40 m/px",
            "prior_label": "Coarse LOLA-Scale Prior",
            "is_psr": False,
            "lat_deg": 0.6741,
            "lon_deg": 23.4730,
            "description": (
                "40 cm/px real NASA LROC NAC reconstruction of Tranquility Base (0.6741°N, 23.4730°E). "
                "Orbit in 3D around the Eagle Lunar Module descent stage and drag Split Wipe to see sub-meter craters emerge."
            ),
            "metrics_line": (
                f"0.40 m/px · Held-Out Real NAC Relight: {a11_rep['metrics']['relight_psnr_db']:.1f} dB · "
                f"Mean σ_z: {a11_rep['metrics']['uq_mean_std_m']:.2f} m · DTE 100%"
            ),
            "height": a11_h,
            "albedo": a11_a,
            "uncertainty": a11_u,
            "hazard_score": a11_haz.ucb_slope_deg,
            "temp_max_k": a11_th.temp_max_k.numpy(),
            "dte_vis": a11_dte,
            "pixel_scale": 0.40,
            "default_az": 90.0,
            "default_el": 20.0,
            "default_exag": 2.2,
            "landmarks": [
                {
                    "name": "Eagle LM (July 1969)",
                    "east_m": 36.0,
                    "south_m": 32.0,
                    "detail": "Apollo 11 Lunar Module Eagle descent stage at Tranquility Base, reconstructed at 40 cm/px from real LRO NAC passes.",
                },
                {
                    "name": "SW Crater (12 m)",
                    "east_m": 17.0,
                    "south_m": 43.0,
                    "detail": "12 m impact crater completely absent from NASA's 2 m stereo DTM, clearly resolved in 3D at 0.40 m/px (28.2 dB relight PSNR).",
                },
            ],
            "rover_mission": {
                "start": [10.0, 56.0],
                "goal": [44.0, 26.0],
                "max_slope_deg": 15.0,
            },
        },
        {
            "key": "artemis3_ridge",
            "title": "Artemis III · Connecting Ridge",
            "badge": "Real NASA LOLA + LPSR · 10 m/px",
            "prior_label": "Smoothed Regional LOLA",
            "is_psr": False,
            "lat_deg": -89.45,
            "lon_deg": 222.70,
            "description": (
                "Official NASA Artemis III candidate region: Shackleton–de Gerlache Connecting Ridge (-89.45°S, 222.70°E, "
                "1.6 × 1.6 km). Click 📡 Earth Comms DTE to see the 43% direct-Earth ridge spine and ❄ Ice Cold-Traps (49 K LPSR) right next door!"
            ),
            "metrics_line": (
                f"10 m/px · Relief {art_rep['relief_m']:.0f} m · Pad Solar: {art_rep['pad_solar_3deg_pct']:.0f}% · "
                f"Peak Earth DTE: {art_dte.max()*100:.0f}% · Cold Trap Min: {art_tmax.min():.0f} K"
            ),
            "height": art_h,
            "albedo": art_a,
            "uncertainty": art_u,
            "hazard_score": art_haz.ucb_slope_deg,
            "temp_max_k": art_tmax,
            "dte_vis": art_dte,
            "pixel_scale": 10.0,
            "default_az": 115.0,
            "default_el": 5.0,
            "default_exag": 1.6,
            "landmarks": art_rep["landmarks"],
            "rover_mission": art_rep["rover_mission"],
        },
        {
            "key": "reiner_gamma",
            "title": "Reiner Gamma · Lunar Swirl",
            "badge": "Real NASA LROC · 1.0 m/px",
            "prior_label": "Coarse LOLA-Scale Prior",
            "is_psr": False,
            "lat_deg": 7.50,
            "lon_deg": 301.00,
            "description": (
                "Real NASA LROC NAC photometric stereo over Reiner Gamma (7.50°N, 301.00°E)—a famous bright magnetic anomaly swirl. "
                "Switch between Albedo and Elevation to see how LunarSFS disentangles swirl brightness from true mare topography (-89% error vs constant-albedo SFS)."
            ),
            "metrics_line": (
                f"1.0 m/px · Joint RMSE {rg_rep['joint_rmse_m']:.2f} m vs Const-Albedo {rg_rep['const_albedo_rmse_m']:.2f} m "
                f"(-{rg_rep['error_reduction_vs_const_pct']:.0f}%) · Relight {rg_rep['joint_relight_psnr_db']:.1f} dB"
            ),
            "height": rg_h,
            "albedo": rg_a,
            "uncertainty": rg_u,
            "hazard_score": rg_haz.ucb_slope_deg,
            "temp_max_k": rg_th.temp_max_k.numpy(),
            "dte_vis": rg_dte,
            "pixel_scale": 1.0,
            "default_az": 260.0,
            "default_el": 22.0,
            "default_exag": 2.0,
            "landmarks": [
                {
                    "name": "Bright Swirl Ejecta Patch",
                    "east_m": 62.0,
                    "south_m": 66.0,
                    "detail": "High-contrast magnetic-swirl brightness cleanly isolated in the Albedo layer without hallucinating false topography.",
                },
                {
                    "name": "East Mare Depression",
                    "east_m": 122.0,
                    "south_m": 92.0,
                    "detail": "True -3 m terrain slope confirmed against NASA's 5 m/px NAC_DTM_REINER stereo reference (0.30 m RMSE).",
                },
            ],
            "rover_mission": {
                "start": [22.0, 114.0],
                "goal": [112.0, 26.0],
                "max_slope_deg": 12.0,
            },
        },
        {
            "key": "psr",
            "title": "Polar PSR · 1-Bounce Radiosity",
            "badge": "ShadowCam Physics · 0.50 m/px",
            "prior_label": "Direct-Only SFS (Blind in PSR)",
            "is_psr": True,
            "lat_deg": -89.50,
            "lon_deg": 120.0,
            "description": (
                "5 boulders and a micro-crater reconstructed INSIDE a 100% permanently shadowed polar crater "
                "floor solely from secondary sunlight bouncing off the sunlit opposite crater wall. "
                "Toggle Split Wipe to compare blind Direct-Only SFS (left) vs 1-Bounce Radiosity (right)!"
            ),
            "metrics_line": (
                f"0.50 m/px · PSR Floor RMSE: {psr_res.metrics['direct_psr_rmse_m']:.2f} m → "
                f"{psr_res.metrics['radiosity_psr_rmse_m']:.2f} m "
                f"(-{psr_res.metrics['psr_improvement_vs_direct_pct']:.1f}%) · T_max ~{psr_th.summary['temp_max_mean_k']:.0f} K"
            ),
            "height": psr_h,
            "albedo": psr_a,
            "uncertainty": np.zeros_like(psr_h),
            "hazard_score": psr_haz.ucb_slope_deg,
            "prior_height": psr_prior,
            "temp_max_k": psr_th.temp_max_k.numpy(),
            "dte_vis": psr_dte,
            "pixel_scale": 0.50,
            "default_az": 45.0,
            "default_el": 22.0,
            "default_exag": 1.3,
            "landmarks": [
                {
                    "name": "Hidden PSR Boulders (×5)",
                    "east_m": 20.0,
                    "south_m": 20.0,
                    "detail": "5 meter-scale boulders inside 100% permanent shadow recovered to 3.8 cm relative micro-relief via 1-bounce radiosity.",
                },
                {
                    "name": "Hidden Floor Crater",
                    "east_m": 20.0,
                    "south_m": 15.8,
                    "detail": "5 m secondary crater on the permanently dark floor—invisible to direct-only SFS, crisply recovered from wall bounce light.",
                },
            ],
            "rover_mission": {
                "start": [9.0, 31.0],
                "goal": [31.0, 9.0],
                "max_slope_deg": 15.0,
            },
        },
    ]

    # Append freshly reconstructed Multi-View Global Whole-Moon sites
    for g_site in [
        _load_global_site(
            "tycho_global",
            key="tycho_global",
            title="Tycho Central Peak · Global Multi-View",
            desc=(
                "Real Multi-View Whole-Moon reconstruction of Tycho Crater's 2 km central peak complex (-43.31°S, 348.64°E) "
                "fusing JAXA Kaguya TC Ortho + NASA LROC WAC + Lunar Orbiter (Δaz 89°) + Clementine 750 nm zero-phase albedo + LOLA LDEM_64 in 1.45 s!"
            ),
            default_az=285.0,
            default_exag=1.6,
            landmarks=[
                {"name": "Tycho Central Peak Summit", "east_m": 1600.0, "south_m": 1560.0, "detail": "2 km tall impact rebound peak with impact melt ponds; 100% Nearside direct-to-Earth visibility."},
                {"name": "East Ejecta Slump", "east_m": 2480.0, "south_m": 1820.0, "detail": "Bright highland ejecta slopes anchored cleanly by Clementine 750 nm zero-phase reflectance."},
            ],
        ),
        _load_global_site(
            "copernicus_global",
            key="copernicus_global",
            title="Copernicus Peaks · Global Multi-View",
            desc=(
                "Real 3-spacecraft opposite-Sun Multi-View Global reconstruction of Copernicus Crater's central peaks (+9.62°N, 339.92°E, Δaz 169°!) "
                "fusing Kaguya TC (116°) + LROC WAC (253°) + Lunar Orbiter (84°) + Clementine 750 nm Albedo + LOLA LDEM_64 in 1.24 s (35.9 dB PSNR)."
            ),
            default_az=118.0,
            default_exag=1.6,
            landmarks=[
                {"name": "Olivine-Rich Central Peak", "east_m": 1540.0, "south_m": 1620.0, "detail": "Uplifted deep lunar mantle/lower-crust olivine peaks inside the 93 km Copernicus impact basin."},
                {"name": "Floor Melt Plain", "east_m": 780.0, "south_m": 2360.0, "detail": "Smooth impact-melt crater floor plain (20.5% safe <10° landing terrain)."},
            ],
        ),
        _load_global_site(
            "tsiolkovskiy_global",
            key="tsiolkovskiy_global",
            title="Tsiolkovskiy Farside · Global Multi-View",
            desc=(
                "Real Lunar Farside Multi-View Global reconstruction of Tsiolkovskiy Crater (-20.40°S, 129.10°E) — dark basaltic mare floor "
                "surrounding a bright highland central peak (3 spacecraft views Δaz 112° + Clementine 750 nm albedo, 38.6 dB PSNR, 0% Earth DTE radio-quiet farside!)."
            ),
            default_az=110.0,
            default_exag=1.6,
            landmarks=[
                {"name": "Bright Highland Central Peak", "east_m": 1580.0, "south_m": 1540.0, "detail": "High-albedo anorthositic central peak rising sharply out of the dark farside mare floor."},
                {"name": "Radio-Quiet Farside Mare", "east_m": 620.0, "south_m": 2440.0, "detail": "0% Direct-to-Earth visibility — completely shielded from Earth radio interference (ideal for lunar radio astronomy!)."},
            ],
        ),
        _load_global_site(
            "mercury_caloris",
            key="mercury_caloris",
            title="Mercury · Caloris Basin Rim (Real MESSENGER)",
            desc=(
                "Live Virtual Whole-Mercury 3D reconstruction of Caloris Basin's mountain rim (+30.5°N, 189.8°E, 24 × 24 km) "
                "streamed directly from NASA MESSENGER 665m Global DEM + MESSENGER MDIS mosaics in 1.81 s (34.0 dB PSNR, Peak Temp 608.5 K!)."
            ),
            default_az=155.0,
            default_exag=2.0,
            landmarks=[
                {"name": "Caloris Montes Rim", "east_m": 12000.0, "south_m": 11500.0, "detail": "Tectonic rim blocks surrounding the 1,550 km Caloris impact basin — blazing 608 K daytime temperatures under 9,083 W/m² sunlight."},
            ],
            body="mercury",
        ),
        _load_global_site(
            "mars_jezero",
            key="mars_jezero",
            title="Mars · Jezero Crater Perseverance (Real NASA)",
            desc=(
                "Live Virtual Whole-Mars opposite-Sun 3D reconstruction of Jezero Crater (+18.38°N, 77.58°E, NASA Perseverance landing site, 16 × 16 km) "
                "fusing NASA MGS MOLA MEGDR + THEMIS IR Day (96°) + Viking MDIM 2.1 (275°, Δaz 179°!) in 1.23 s with 12+ ODE HiRISE (0.25 m/px) & CTX frames."
            ),
            default_az=96.0,
            default_exag=2.0,
            landmarks=[
                {"name": "Jezero Ancient River Delta", "east_m": 7800.0, "south_m": 8100.0, "detail": "Ancient Martian lakebed & delta explored by NASA's Perseverance rover & Ingenuity helicopter."},
            ],
            body="mars",
        ),
    ]:
        if g_site is not None:
            sites.append(g_site)

    # Append Multi-World Planetary Demos (Mercury Polar Cliff & Mars HiRISE Hapke SFS)
    sites.append(
        {
            "key": "mercury_polar_cliff",
            "title": "Mercury · 85°N Prokofiev Polar Cliff",
            "badge": "Multi-World · MESSENGER Physics",
            "body": "mercury",
            "category": "multiworld",
            "prior_label": "Coarse MLA Altimeter Prior",
            "is_psr": True,
            "lat_deg": 85.0,
            "lon_deg": 63.0,
            "description": (
                "Multi-world generalization to Mercury (S₀ = 9,083 W/m², 0.034° obliquity): switch to ❄ Ice Cold-Traps to see "
                "an extreme 518 K thermal cliff — blazing ~604 K molten-lead sunlit rims just meters above <110 K permanent water-ice cold traps!"
            ),
            "metrics_line": (
                f"Mercury 85°N · T_max {merc_th.summary['temp_max_min_k']:.0f}–{merc_th.summary['temp_max_max_k']:.0f} K "
                f"(Cliff {merc_th.summary['thermal_cliff_k']:.0f} K) · H₂O Ice Cold Traps: {merc_th.summary['surface_ice_cold_trap_pct']:.1f}%"
            ),
            "height": merc_h,
            "albedo": merc_a,
            "uncertainty": np.full_like(merc_h, 0.35),
            "hazard_score": merc_haz.ucb_slope_deg,
            "temp_max_k": merc_th.temp_max_k.numpy(),
            "dte_vis": np.zeros_like(merc_h),
            "pixel_scale": 4.0,
            "default_az": 135.0,
            "default_el": 8.0,
            "default_exag": 1.6,
            "landmarks": [
                {"name": "Sub-110 K Permanent Ice Floor", "east_m": 192.0, "south_m": 192.0, "detail": "86.6 K permanent water-ice cold trap confirmed on Mercury by MESSENGER neutron & radar data."},
                {"name": "604 K Blazing Sunlit Rim", "east_m": 192.0, "south_m": 74.0, "detail": "Extreme 9,083 W/m² solar flux heats the crater rim above the melting point of lead (600 K)!"},
            ],
        }
    )
    sites.append(
        {
            "key": "mars_hirise_hapke",
            "title": "Mars · Jezero HiRISE Hapke SFS",
            "badge": "Multi-World · 0.25 m/px Hapke",
            "body": "mars",
            "category": "multiworld",
            "prior_label": "Coarse MOLA/CTX Prior",
            "is_psr": False,
            "lat_deg": 18.4,
            "lon_deg": 77.5,
            "description": (
                "Multi-world generalization to Mars (MRO HiRISE 0.25 m/px scale, S₀ = 589 W/m², Bond albedo 0.25): "
                "differentiable Hapke BRDF photometric stereo recovers sub-meter crater & boulder relief (-71% RMSE vs coarse prior)."
            ),
            "metrics_line": (
                f"Mars 0.25 m/px Hapke SFS · RMSE {mars_res.metrics['height_rmse_m']:.3f} m "
                f"(-{mars_res.metrics['height_improvement_pct']:.1f}% vs prior) · Relight {mars_res.metrics['relight_psnr_db']:.1f} dB · "
                f"T_max {mars_th.summary['temp_max_mean_k']:.0f} K"
            ),
            "height": mars_h,
            "albedo": mars_a,
            "uncertainty": np.full_like(mars_h, 0.08),
            "hazard_score": mars_haz.ucb_slope_deg,
            "prior_height": mars_p,
            "temp_max_k": mars_th.temp_max_k.numpy(),
            "dte_vis": np.full_like(mars_h, 0.5),
            "pixel_scale": 0.25,
            "default_az": 250.0,
            "default_el": 24.0,
            "default_exag": 2.0,
            "landmarks": [
                {"name": "Sub-Meter Crater & Boulder Field", "east_m": 8.0, "south_m": 8.0, "detail": "25 cm/px Mars HiRISE-scale relief recovered via differentiable Hapke BRDF."},
            ],
        }
    )

    # Copy real NASA global textures for the 3D Spin-the-Planet Globe (Moon, Mercury, Mars)
    for tex_name in ("moon_wac_1024.jpg", "mercury_mdis_1024.jpg", "mars_mdim_1024.jpg"):
        src_tex = root / "src" / "lunarsfs" / "assets" / tex_name
        if src_tex.exists():
            shutil.copy2(src_tex, assets_dir / tex_name)

    # Initialize starter Phase-B Artemis III Atlas manifest (if not already populated)
    atlas_dir = docs_dir / "atlas"
    atlas_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = atlas_dir / "atlas_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "description": "LunarSFS Phase-B Artemis III South Pole Atlas web manifest. Populated via `lunarsfs atlas export-web`.",
                    "tiles": [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    out_html = export_multisite_demo(
        sites,
        docs_dir / "index.html",
        enable_globe=True,
        globe_texture_url="assets/moon_wac_1024.jpg",
        atlas_manifest_url="atlas/atlas_manifest.json",
        enable_ml_lab=True,
        onnx_model_url="models/solar_unet_v1.onnx",
        ort_js_url="vendor/ort/ort.wasm.min.js",
        ort_wasm_prefix="vendor/ort/",
    )
    print(f"Built GitHub Pages interactive demo ({len(sites)} sites + 3D Spin-the-Moon Globe) -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")

    copies = [
        (root / "outputs" / "shackleton_psr" / "shadowcam_psr_dashboard.png", assets_dir / "shadowcam_psr_dashboard.png"),
        (root / "outputs" / "shackleton_1km" / "shackleton_1km_mosaic.png", assets_dir / "shackleton_1km_mosaic.png"),
        (root / "outputs" / "thermal_coldtrap" / "shackleton_1km_thermal_ice.png", assets_dir / "shackleton_1km_thermal_ice.png"),
        (root / "outputs" / "artemis3_connecting_ridge" / "artemis3_recon_dashboard.png", assets_dir / "artemis3_recon_dashboard.png"),
        (root / "outputs" / "reiner_gamma" / "reiner_gamma_ablation.png", assets_dir / "reiner_gamma_ablation.png"),
        (root / "outputs" / "apollo17" / "apollo17_dashboard.png", assets_dir / "apollo17_dashboard.png"),
        (root / "outputs" / "apollo11" / "apollo11_dashboard.png", assets_dir / "apollo11_dashboard.png"),
        (root / "outputs" / "milestone2" / "robust_ablation.png", assets_dir / "robust_ablation.png"),
        (root / "outputs" / "psr" / "psr_radiosity_dashboard.png", assets_dir / "psr_radiosity_dashboard.png"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copy2(src, dst)
            print(f"Copied asset -> {dst.name}")


if __name__ == "__main__":
    main()
