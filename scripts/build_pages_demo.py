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

    # 3. Polar PSR Crater — 1-Bounce Radiosity (ShadowCam Mode, 0.50 m/px)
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
        },
        {
            "key": "apollo17",
            "title": "Apollo 17 · Taurus-Littrow",
            "badge": "Real NASA LROC · 1.4 m/px",
            "description": (
                "Real NASA LROC NAC multi-illumination reconstruction centered on the Apollo 17 landing site "
                "(20.1908°N, 30.7717°E). Hover near E 128 m, S 100 m to inspect the Challenger LM descent stage!"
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
        },
        {
            "key": "apollo11",
            "title": "Apollo 11 · Tranquility Base",
            "badge": "Real NASA LROC · 0.40 m/px",
            "description": (
                "40 cm/px real NASA LROC NAC reconstruction of Tranquility Base (0.6741°N, 23.4730°E). "
                "Drag the Sun across the Eagle Lunar Module descent stage (E 36 m, S 32 m) and adjacent crater."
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
        },
    ]

    out_html = export_multisite_demo(sites, docs_dir / "index.html")
    print(f"Built GitHub Pages interactive demo -> {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")

    # Copy curated PNG dashboards into docs/assets/ for README showcase
    copies = [
        (root / "outputs" / "shackleton_psr" / "shadowcam_psr_dashboard.png", assets_dir / "shadowcam_psr_dashboard.png"),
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
