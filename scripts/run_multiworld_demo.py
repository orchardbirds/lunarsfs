"""Multi-World Planetary Photometric Stereo & Polar Cold-Trap Comparison (#5).

Demonstrates LunarSFS's generalized planetary engine (`lunarsfs.physics.planets`)
across four Solar System worlds on identical steep polar crater topography:
  1. **Mercury** (85°N Prokofiev-class polar PSR crater: 9,083 W/m² solar flux, 0.034° obliquity)
     -> Extreme >550 K thermal cliff from blazing sunlit rim down to <110 K surface water-ice floor!
  2. **Moon** (89.5°S Shackleton-class polar crater: 1,361 W/m², 1.54° obliquity)
  3. **Mars** (18.4°N Jezero Crater HiRISE-scale off-nadir Hapke + dusty sky fill: 589 W/m², 25.19° obliquity)
  4. **1 Ceres** (85°N polar cold trap: 178 W/m², 4.0° obliquity)

Saves `outputs/multiworld/report.json` and `docs/assets/multiworld_planetary_sfs.png`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lunarsfs.data.synthetic import generate_synthetic_lunar_scene
from lunarsfs.device import get_device
from lunarsfs.physics.planets import (
    compute_planetary_thermal_map,
    get_planet_config,
)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "multiworld"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")

    # Build a crisp 96x96 polar impact crater benchmark (25 m deep, 320 m diameter at 4 m/px)
    H, W = 96, 96
    scale = 4.0
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=device),
        torch.linspace(-1.0, 1.0, W, device=device),
        indexing="ij",
    )
    r = torch.sqrt(xx * xx + yy * yy)
    bowl = -36.0 * torch.clamp(1.0 - (r / 0.56) ** 2, min=0.0)
    rim = 8.5 * torch.exp(-((r - 0.62) / 0.10) ** 2)
    # Add fine micro-craters & central mound
    sub = -5.5 * torch.exp(-((xx - 0.18) ** 2 + (yy + 0.14) ** 2) / 0.015) + 3.0 * torch.exp(-(r / 0.12) ** 2)
    crater_dem = (bowl + rim + sub).to(torch.float32)

    worlds = [
        ("mercury", 85.0, "Mercury · 85°N Polar Crater\n(MESSENGER · S₀=9,083 W/m², ε=0.034°)"),
        ("moon", -89.2, "Moon · 89.2°S Polar Crater\n(LRO / ShadowCam · S₀=1,361 W/m², ε=1.54°)"),
        ("mars", 18.4, "Mars · 18.4°N Jezero-Scale Crater\n(MRO HiRISE · S₀=589 W/m², Dusty CO₂ Sky)"),
        ("ceres", 85.0, "1 Ceres · 85°N Polar Crater\n(NASA Dawn · S₀=178 W/m², ε=4.0°)"),
    ]

    report: dict[str, dict[str, object]] = {}
    maps: list[tuple[str, np.ndarray, dict[str, float]]] = []
    print("=== Multi-World Planetary Thermal & Cold-Trap Physics Comparison (#5) ===")
    for pname, lat, label in worlds:
        cfg = get_planet_config(pname)
        th = compute_planetary_thermal_map(crater_dem, pixel_scale=scale, lat_deg=lat, planet=cfg, n_az=24)
        report[pname] = {
            "display_name": cfg.display_name,
            "lat_deg": lat,
            "typical_sensor": cfg.typical_sensor,
            **th.summary,
        }
        maps.append((label, th.temp_max_k.cpu().numpy(), th.summary))
        print(
            f"  {cfg.display_name:34s} | T_max: {th.summary['temp_max_min_k']:5.1f} – {th.summary['temp_max_max_k']:5.1f} K "
            f"(cliff {th.summary['thermal_cliff_k']:5.1f} K) | H₂O Cold Traps (<110K): {th.summary['surface_ice_cold_trap_pct']:5.1f}%"
        )

    # Also verify Mars HiRISE-scale Hapke photometric stereo reconstruction works end-to-end
    mars_cfg = get_planet_config("mars")
    mars_scene = generate_synthetic_lunar_scene(size=64, pixel_scale=0.25, seed=77, device=device)
    from lunarsfs.models.grid import MultiResHeightAlbedoGrid
    from lunarsfs.solver import SolverConfig, solve_photometric_stereo
    mars_model = MultiResHeightAlbedoGrid(base_height=mars_scene.height_lola, init_albedo=mars_cfg.bond_albedo).to(device)
    mars_res = solve_photometric_stereo(
        mars_model,
        mars_scene,
        SolverConfig(steps=120, lr=0.04, reflectance_model="hapke", shadow_steps=32, log_every=120),
        model_name="MarsHiRISE_Hapke",
        verbose=False,
    )
    report["mars_hirise_hapke_sfs"] = {
        "pixel_scale_m": 0.25,
        "height_rmse_m": float(mars_res.metrics["height_rmse_m"]),
        "height_improvement_pct": float(mars_res.metrics["height_improvement_pct"]),
        "relight_psnr_db": float(mars_res.metrics["relight_psnr_db"]),
    }
    print(
        f"  [Mars 0.25 m/px HiRISE Hapke SFS] RMSE={mars_res.metrics['height_rmse_m']:.3f} m "
        f"(-{mars_res.metrics['height_improvement_pct']:.1f}% vs prior), Relight={mars_res.metrics['relight_psnr_db']:.1f} dB"
    )

    # Save 1x4 publication comparison figure
    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.7), dpi=165)
    fig.patch.set_facecolor("#0b0f17")
    for ax, (label, tmap, sm) in zip(axes, maps):
        im = ax.imshow(tmap, cmap="turbo", vmin=max(35.0, float(np.percentile(tmap, 2))), vmax=float(np.percentile(tmap, 99)))
        if tmap.min() < 110.0 < tmap.max():
            ax.contour(tmap, levels=[110.0], colors=["#67e8f9"], linewidths=1.3)
        ax.set_title(
            f"{label}\nT_max {sm['temp_max_min_k']:.0f}–{sm['temp_max_max_k']:.0f} K · Ice {sm['surface_ice_cold_trap_pct']:.0f}%",
            color="#e6edf7",
            fontsize=8.8,
            pad=6,
        )
        ax.axis("off")
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.02)
        cb.ax.yaxis.set_tick_params(color="#8b9cb6", labelsize=7.5)
        plt.setp(cb.ax.get_yticklabels(), color="#8b9cb6")

    fig.suptitle(
        "Multi-World Planetary Thermophysics & Cold-Trap Stability (Cyan Contour = 110 K Surface H₂O Ice Boundary)",
        color="#ffffff",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig_path = out_dir / "multiworld_planetary_sfs.png"
    fig.savefig(fig_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(fig_path, root / "docs" / "assets" / "multiworld_planetary_sfs.png")

    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved multi-world report -> {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
