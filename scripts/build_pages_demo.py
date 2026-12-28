"""Build the multi-site GitHub Pages interactive WebGL2 showcase (`docs/index.html`)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import rasterio

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.psr import solve_psr_benchmark
from lunarsfs.viewer import export_multisite_demo


def _load_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / "docs"
    assets_dir = docs_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 0. Shackleton Crater Floor — Real NASA ShadowCam PSR (2.0 m/px, 100% Permanent Shadow!)
    sc_dir = root / "outputs" / "shackleton_psr"
    sc_h = _load_tif(sc_dir / "shackleton_psr_dem.tif")
    sc_a = _load_tif(sc_dir / "shackleton_psr_albedo.tif")
    sc_u = _load_tif(sc_dir / "shackleton_psr_uncertainty.tif")
    sc_rep = json.loads((sc_dir / "report.json").read_text())
    # Crop outer 18 px taper margin so the WebGL showcase shows pure spotless interior PSR relief!
    c = 18
    sc_h_c, sc_a_c, sc_u_c = sc_h[c:-c, c:-c], sc_a[c:-c, c:-c], sc_u[c:-c, c:-c]
    sc_haz = analyze_landing_hazards(sc_h_c, pixel_scale=2.0, uncertainty=sc_u_c)

    # 0b. Shackleton Crater 1 km × 1 km Tiled PSR Mosaic (Real NASA ShadowCam, 9 Hann-blended tiles!)
    sc1_dir = root / "outputs" / "shackleton_1km"
    import torch
    c1 = 20
    sc1_h_full = _load_tif(sc1_dir / "shackleton_1km_dem.tif")[c1:-c1, c1:-c1]
    sc1_a_full = _load_tif(sc1_dir / "shackleton_1km_albedo.tif")[c1:-c1, c1:-c1]
    sc1_u_full = _load_tif(sc1_dir / "shackleton_1km_uncertainty.tif")[c1:-c1, c1:-c1]
    sc1_rep = json.loads((sc1_dir / "report.json").read_text())
    # Clean 2x downsample (460 -> 230 px at 4.0 m/px) for compact 60 FPS WebGL2 payload
    sc1_h = torch.nn.functional.interpolate(torch.from_numpy(sc1_h_full)[None, None], size=(230, 230), mode="bilinear", align_corners=True)[0, 0].numpy()
    sc1_a = torch.nn.functional.interpolate(torch.from_numpy(sc1_a_full)[None, None], size=(230, 230), mode="bilinear", align_corners=True)[0, 0].numpy()
    sc1_u = torch.nn.functional.interpolate(torch.from_numpy(sc1_u_full)[None, None], size=(230, 230), mode="bilinear", align_corners=True)[0, 0].numpy()
    sc1_haz = analyze_landing_hazards(sc1_h, pixel_scale=4.0, uncertainty=sc1_u, lander_diameter_m=15.0)

    # 1. Apollo 17 — Taurus-Littrow Valley (Real NASA LROC NAC, 1.4 m/px)
    a17_dir = root / "outputs" / "apollo17"
    a17_h = _load_tif(a17_dir / "apollo17_dem.tif")
    a17_a = _load_tif(a17_dir / "apollo17_albedo.tif")
    a17_u = _load_tif(a17_dir / "apollo17_uncertainty.tif")
    a17_rep = json.loads((a17_dir / "report.json").read_text())
    a17_haz = analyze_landing_hazards(a17_h, pixel_scale=1.4, uncertainty=a17_u)

    # 2. Apollo 11 — Tranquility Base (Real NASA LROC NAC, 0.40 m/px)
    a11_dir = root / "outputs" / "apollo11"
    a11_h = _load_tif(a11_dir / "apollo11_dem.tif")
    a11_a = _load_tif(a11_dir / "apollo11_albedo.tif")
    a11_u = _load_tif(a11_dir / "apollo11_uncertainty.tif")
    a11_rep = json.loads((a11_dir / "report.json").read_text())
    a11_haz = analyze_landing_hazards(a11_h, pixel_scale=0.4, uncertainty=a11_u)

    # 3. Artemis III — Shackleton–de Gerlache Connecting Ridge (Real NASA PGDA 10 m/px LOLA + LPSR)
    art_dir = root / "outputs" / "artemis3_connecting_ridge"
    art_h = _load_tif(art_dir / "artemis3_dem.tif")
    art_a = _load_tif(art_dir / "artemis3_albedo.tif")
    art_u = _load_tif(art_dir / "artemis3_uncertainty.tif")
    art_rep = json.loads((art_dir / "report.json").read_text())
    art_haz = analyze_landing_hazards(art_h, pixel_scale=10.0, uncertainty=art_u, lander_diameter_m=30.0)

    # 4. Reiner Gamma — Lunar Magnetic Swirl (Real NASA LROC NAC, 1.0 m/px)
    rg_dir = root / "outputs" / "reiner_gamma"
    rg_h = _load_tif(rg_dir / "reiner_gamma_dem.tif")
    rg_a = _load_tif(rg_dir / "reiner_gamma_albedo.tif")
    rg_u = _load_tif(rg_dir / "reiner_gamma_uncertainty.tif")
    rg_rep = json.loads((rg_dir / "report.json").read_text())
    rg_haz = analyze_landing_hazards(rg_h, pixel_scale=1.0, uncertainty=rg_u)

    # 5. Polar PSR Crater — 1-Bounce Radiosity (ShadowCam Mode, 0.50 m/px)
    psr_res = solve_psr_benchmark(size=80, steps=180, seed=101, verbose=False)
    psr_h = psr_res.height_radiosity.cpu().numpy()
    psr_a = psr_res.albedo_radiosity.cpu().numpy()
    psr_haz = analyze_landing_hazards(psr_h, pixel_scale=0.5)

    sites = [
        {
            "key": "shackleton_psr",
            "title": "Shackleton PSR · Real ShadowCam",
            "badge": "Real NASA ShadowCam · 2.0 m/px",
            "description": (
                "Real NASA/KARI ShadowCam 2 m/px 3D reconstruction INSIDE Shackleton Crater's 100% permanently "
                "shadowed floor (-89.67°S, 129.78°E) from secondary sunlight bouncing off the +4.5 km crater walls."
            ),
            "metrics_line": (
                f"2.0 m/px · 100% Permanent Shadow · Unseen ShadowCam HF Corr r: "
                f"{sc_rep['metrics']['lola_only_hf_r']:.2f} (LOLA) → {sc_rep['metrics']['radiosity_3d_hf_r']:.2f} (3D Radiosity)"
            ),
            "height": sc_h_c,
            "albedo": sc_a_c,
            "uncertainty": sc_u_c,
            "hazard_score": sc_haz.ucb_slope_deg,
            "pixel_scale": 2.0,
            "default_az": 136.0,
            "default_el": 20.0,
            "default_exag": 2.0,
            "landmarks": [
                {
                    "name": "35 m PSR Floor Crater",
                    "east_m": 156.0,
                    "south_m": 116.0,
                    "detail": "Resolved in 3D inside 100% permanent shadow from secondary crater-wall bounce light (-3.4 m sub-LOLA relief).",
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
            "description": (
                "Seamless 9-tile spatially varying 1+2-bounce radiosity + Epistemic UQ mosaic covering 1 km × 1 km "
                "(920 m interior) of Shackleton Crater's 100% permanently shadowed floor. Every tile computes its own "
                "physical crater-wall bounce field!"
            ),
            "metrics_line": (
                f"920 × 920 m · 9 Hann Tiles · Relief {sc1_rep['relief_m']:.1f} m · "
                f"Unseen HF r: {sc1_rep['mean_lola_hf_r']:.2f} (LOLA) → {sc1_rep['mean_3d_hf_r']:.2f} (+{sc1_rep['gain_pct']:.0f}%) · "
                f"Epistemic σ_z {sc1_rep['mean_epistemic_sigma_m']:.2f} m"
            ),
            "height": sc1_h,
            "albedo": sc1_a,
            "uncertainty": sc1_u,
            "hazard_score": sc1_haz.ucb_slope_deg,
            "pixel_scale": 4.0,
            "default_az": 140.0,
            "default_el": 18.0,
            "default_exag": 2.2,
            "landmarks": [
                {
                    "name": "Central Floor Mound",
                    "east_m": 495.0,
                    "south_m": 445.0,
                    "detail": "Prominent central ridge complex inside Shackleton's 100% PSR floor, resolved cleanly across overlapping tiles.",
                },
                {
                    "name": "SE Fresh Crater Cluster",
                    "east_m": 670.0,
                    "south_m": 780.0,
                    "detail": "Dense field of 20–50 m fresh impact craters with sharp raised rims recovered solely from secondary wall bounce light.",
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
            "description": (
                "Real NASA LROC NAC multi-illumination reconstruction centered on the Apollo 17 landing site "
                "(20.1908°N, 30.7717°E). Click the Challenger LM pin to inspect the 1972 descent stage in 3D!"
            ),
            "metrics_line": (
                f"1.4 m/px · vs 2m Stereo DTM: {a17_rep['metrics']['height_rmse_m']:.2f} m "
                f"(-{a17_rep['metrics']['height_improvement_pct']:.1f}%) · "
                f"Relight {a17_rep['metrics']['relight_psnr_db']:.1f} dB"
            ),
            "height": a17_h,
            "albedo": a17_a,
            "uncertainty": a17_u,
            "hazard_score": a17_haz.ucb_slope_deg,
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
            "description": (
                "40 cm/px real NASA LROC NAC reconstruction of Tranquility Base (0.6741°N, 23.4730°E). "
                "Orbit in 3D around the Eagle Lunar Module descent stage and surrounding meter-scale craters."
            ),
            "metrics_line": (
                f"0.40 m/px · Held-Out Real NAC Relight: {a11_rep['metrics']['relight_psnr_db']:.1f} dB · "
                f"Mean σ_z: {a11_rep['metrics']['uq_mean_std_m']:.2f} m"
            ),
            "height": a11_h,
            "albedo": a11_a,
            "uncertainty": a11_u,
            "hazard_score": a11_haz.ucb_slope_deg,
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
            "description": (
                "Official NASA Artemis III candidate region: Shackleton–de Gerlache Connecting Ridge (-89.45°S, 222.70°E, "
                "1.6 × 1.6 km). Click Demo Traverse to route a rover along the sunlit ridge spine to an official NASA LPSR cold trap, "
                "and toggle ☀ Lunar Day Vis % at 3°–6° elevation to see the Peak of Eternal Light glow!"
            ),
            "metrics_line": (
                f"10 m/px · Relief {art_rep['relief_m']:.0f} m · Pad Solar (3° el): {art_rep['pad_solar_3deg_pct']:.0f}% · "
                f"Pad +2σ Slope: {art_rep['pad_ucb_slope_deg']:.1f}° · Traverse {art_rep['traverse_straight_m']:.0f} m"
            ),
            "height": art_h,
            "albedo": art_a,
            "uncertainty": art_u,
            "hazard_score": art_haz.ucb_slope_deg,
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
            "description": (
                "Real NASA LROC NAC photometric stereo over Reiner Gamma (7.50°N, 301.00°E)—a famous bright magnetic anomaly swirl. "
                "Switch between Albedo and Elevation layers to see how LunarSFS cleanly disentangles swirl brightness from true mare shape (-89% error vs constant-albedo SFS)."
            ),
            "metrics_line": (
                f"1.0 m/px · Joint RMSE {rg_rep['joint_rmse_m']:.2f} m vs Const-Albedo {rg_rep['const_albedo_rmse_m']:.2f} m "
                f"(-{rg_rep['error_reduction_vs_const_pct']:.0f}%) · Relight {rg_rep['joint_relight_psnr_db']:.1f} dB"
            ),
            "height": rg_h,
            "albedo": rg_a,
            "uncertainty": rg_u,
            "hazard_score": rg_haz.ucb_slope_deg,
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
            "description": (
                "5 boulders and a micro-crater reconstructed INSIDE a 100% permanently shadowed polar crater "
                "floor solely from secondary sunlight bouncing off the sunlit opposite crater wall."
            ),
            "metrics_line": (
                f"0.50 m/px · PSR Floor RMSE: {psr_res.metrics['direct_psr_rmse_m']:.2f} m → "
                f"{psr_res.metrics['radiosity_psr_rmse_m']:.2f} m "
                f"(-{psr_res.metrics['psr_improvement_vs_direct_pct']:.1f}%)"
            ),
            "height": psr_h,
            "albedo": psr_a,
            "uncertainty": np.zeros_like(psr_h),
            "hazard_score": psr_haz.ucb_slope_deg,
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

    out_html = export_multisite_demo(sites, docs_dir / "index.html")
    print(f"Built GitHub Pages interactive demo -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")

    # Copy curated PNG dashboards into docs/assets/ for README showcase
    copies = [
        (root / "outputs" / "shackleton_psr" / "shadowcam_psr_dashboard.png", assets_dir / "shadowcam_psr_dashboard.png"),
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
