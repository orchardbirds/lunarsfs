"""Multi-Site Real NASA ShadowCam South Pole PSR Benchmark (#3).

Evaluates 4 physical reflectance & radiosity models on held-out unseen real KPLO ShadowCam
passes across THREE 100%-permanently-shadowed lunar South Pole craters:
  1. Shackleton Crater Floor (-89.67°S, 129.78°E; +4.5 km rim walls; 8 ShadowCam passes)
  2. Faustini Crater Floor   (-87.18°S,  84.31°E; +3.3 km rim walls; 4 ShadowCam passes)
  3. Shoemaker Crater Floor  (-88.14°S,  45.91°E; +2.1 km rim walls; 6 ShadowCam passes)

Models compared per site:
  - M1: NASA LOLA 10 m/px Only
  - M2: LOLA 10 m/px + Learned 2D Albedo Only (frozen LOLA topography)
  - M3: LunarSFS 1-Bounce Lambertian Macro-Wall Radiosity 3D
  - M4: LunarSFS Anisotropic Lunar-Lambert Wall+Floor Radiosity + Bounce Residual 3D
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

from lunarsfs.data.shadowcam import load_shadowcam_psr_stack
from lunarsfs.device import get_device
from lunarsfs.shadowcam_psr import solve_real_shadowcam_psr


SITES = [
    ("shackleton", "Shackleton Crater PSR", "data/shackleton_psr", -89.67, 129.78),
    ("faustini", "Faustini Crater PSR", "data/faustini_psr", -87.18, 84.31),
    ("shoemaker", "Shoemaker Crater PSR", "data/shoemaker_psr", -88.14, 45.91),
]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "multisite_psr_benchmark"
    fig_dir = root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = get_device("auto")
    print(f"Multi-Site Real ShadowCam PSR Benchmark | device={device}\n")

    results_summary: list[dict[str, object]] = []
    vis_payload: list[dict[str, np.ndarray | str | float]] = []

    for key, label, rel_dir, lat, lon in SITES:
        manifest_path = root / rel_dir / "manifest.json"
        if not manifest_path.exists():
            print(f"Skipping {label} (missing {manifest_path})")
            continue

        print(f"======================================================================")
        print(f"SITE: {label} ({lat:+.2f}°, {lon:.2f}°E)")
        print(f"======================================================================")
        data = load_shadowcam_psr_stack(manifest_path, device=device)

        # M1, M2, M3: Standard 1-Bounce Lambertian Macro-Wall Radiosity
        res_iso = solve_real_shadowcam_psr(
            data,
            steps=180,
            ensemble_size=2,
            seed=42,
            verbose=True,
            anisotropic_wall=False,
            anisotropic_floor=False,
            learn_bounce_residual=False,
        )

        # M4: Anisotropic Lunar-Lambert Wall+Floor Radiosity + Learned Bounce Residual
        res_aniso = solve_real_shadowcam_psr(
            data,
            steps=180,
            ensemble_size=2,
            seed=42,
            verbose=True,
            anisotropic_wall=True,
            anisotropic_floor=True,
            learn_bounce_residual=True,
        )

        mi = res_iso.metrics
        ma = res_aniso.metrics
        wall_h = float(data.macro_dem.max().item())

        row = {
            "key": key,
            "label": label,
            "lat": lat,
            "lon": lon,
            "psr_area_pct": mi["psr_area_pct"],
            "macro_wall_max_m": wall_h,
            "n_train": int(mi["n_train_views"]),
            "n_test": int(mi["n_test_views"]),
            "lola_only_hf_r": mi["lola_only_hf_r"],
            "lola_only_r": mi["lola_only_pearson_r"],
            "lola_only_psnr": mi["lola_only_psnr_db"],
            "albedo_only_hf_r": mi["albedo_only_hf_r"],
            "albedo_only_r": mi["albedo_only_pearson_r"],
            "albedo_only_psnr": mi["albedo_only_psnr_db"],
            "iso_3d_hf_r": mi["radiosity_3d_hf_r"],
            "iso_3d_r": mi["radiosity_3d_pearson_r"],
            "iso_3d_psnr": mi["radiosity_3d_psnr_db"],
            "iso_relief_rms_m": mi["sub_lola_relief_rms_m"],
            "iso_unc_m": mi["mean_uncertainty_m"],
            "aniso_3d_hf_r": ma["radiosity_3d_hf_r"],
            "aniso_3d_r": ma["radiosity_3d_pearson_r"],
            "aniso_3d_psnr": ma["radiosity_3d_psnr_db"],
            "aniso_relief_rms_m": ma["sub_lola_relief_rms_m"],
            "aniso_unc_m": ma["mean_uncertainty_m"],
            "shift_rms_px": ma["mean_recovered_shift_px"],
        }
        results_summary.append(row)

        # Save interior crops for publication visualization
        c = 24
        vis_payload.append(
            {
                "label": label,
                "obs": data.test_images[0, c:-c, c:-c].cpu().numpy(),
                "pred_lola": res_iso.test_pred_lola[0, c:-c, c:-c].cpu().numpy(),
                "pred_3d": res_aniso.test_pred_3d[0, c:-c, c:-c].cpu().numpy(),
                "dz": (res_aniso.height_mean - data.height_lola)[c:-c, c:-c].cpu().numpy(),
                "unc": res_aniso.height_std[c:-c, c:-c].cpu().numpy(),
                "lola_hf": mi["lola_only_hf_r"],
                "iso_hf": mi["radiosity_3d_hf_r"],
                "aniso_hf": ma["radiosity_3d_hf_r"],
            }
        )

    # Print aggregate multi-site table
    print("\n================ MULTI-SITE REAL SHADOWCAM PSR BENCHMARK ================")
    hdr = f"{'Crater (100% PSR)':<23} | {'LOLA HF r':>9} | {'Alb-Only':>8} | {'Iso 1-B':>8} | {'Aniso+Res':>9} | {'Gain vs LOLA':>12}"
    print(hdr)
    print("-" * len(hdr))
    for r in results_summary:
        best_3d = max(float(r["iso_3d_hf_r"]), float(r["aniso_3d_hf_r"]))
        gain_pct = 100.0 * (best_3d - float(r["lola_only_hf_r"])) / max(abs(float(r["lola_only_hf_r"])), 1e-4)
        print(
            f"{str(r['label']):<23} | {float(r['lola_only_hf_r']):>9.3f} | "
            f"{float(r['albedo_only_hf_r']):>8.3f} | {float(r['iso_3d_hf_r']):>8.3f} | "
            f"{float(r['aniso_3d_hf_r']):>9.3f} | {gain_pct:>+11.1f}%"
        )

    mean_lola = float(np.mean([r["lola_only_hf_r"] for r in results_summary]))
    mean_alb = float(np.mean([r["albedo_only_hf_r"] for r in results_summary]))
    mean_iso = float(np.mean([r["iso_3d_hf_r"] for r in results_summary]))
    mean_aniso = float(np.mean([r["aniso_3d_hf_r"] for r in results_summary]))
    print("-" * len(hdr))
    print(
        f"{'3-CRATER MEAN':<23} | {mean_lola:>9.3f} | {mean_alb:>8.3f} | "
        f"{mean_iso:>8.3f} | {mean_aniso:>9.3f} | {100.0*(mean_aniso-mean_lola)/max(abs(mean_lola),1e-4):>+11.1f}%"
    )

    summary_json = {
        "sites": results_summary,
        "aggregate": {
            "mean_lola_hf_r": mean_lola,
            "mean_albedo_hf_r": mean_alb,
            "mean_iso_3d_hf_r": mean_iso,
            "mean_aniso_3d_hf_r": mean_aniso,
            "mean_gain_iso_pct": 100.0 * (mean_iso - mean_lola) / max(abs(mean_lola), 1e-4),
            "mean_gain_aniso_pct": 100.0 * (mean_aniso - mean_lola) / max(abs(mean_lola), 1e-4),
        },
    }
    (out_dir / "multisite_benchmark.json").write_text(json.dumps(summary_json, indent=2))

    # --- Publication Figure 1: 3-Crater Visual Comparison Grid ---
    n_sites = len(vis_payload)
    fig, axes = plt.subplots(n_sites, 4, figsize=(15.5, 3.8 * n_sites), dpi=170)
    if n_sites == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.patch.set_facecolor("#0b0f17")

    for i, vp in enumerate(vis_payload):
        obs = vp["obs"]
        lo, hi = np.percentile(obs, [2, 98])
        dz = vp["dz"]
        dlim = max(1.0, float(np.percentile(np.abs(dz), 98)))

        row_specs = [
            (obs, "gray", f"{vp['label']}\nUnseen Real ShadowCam", lo, hi),
            (vp["pred_lola"], "gray", f"LOLA 10 m/px Prediction\nHF Corr r = {vp['lola_hf']:.3f}", lo, hi),
            (vp["pred_3d"], "gray", f"LunarSFS Aniso 3D Prediction\nHF Corr r = {vp['aniso_hf']:.3f}", lo, hi),
            (dz, "RdBu_r", f"Recovered Sub-LOLA 3D Relief\n(2.0 m/px Δz inside 100% PSR)", -dlim, dlim),
        ]
        for j, (arr, cmap, title, vmin, vmax) in enumerate(row_specs):
            ax = axes[i, j]
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title, color="#e6edf7", fontsize=9.8, pad=5)
            ax.axis("off")
            cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.02)
            cb.ax.yaxis.set_tick_params(color="#8b9cb6", labelsize=7.5)
            plt.setp(cb.ax.get_yticklabels(), color="#8b9cb6")

    fig.suptitle(
        "Multi-Site Real NASA ShadowCam PSR Benchmark — Unseen-View 3D Micro-Topography Recovery (100% Permanent Shadow)",
        color="#ffffff",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_path = fig_dir / "multisite_psr_visual.png"
    fig.savefig(fig1_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    # --- Publication Figure 2: Grouped Bar Chart Across All 3 Craters ---
    fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=170)
    fig.patch.set_facecolor("#0b0f17")
    ax.set_facecolor("#101622")
    names = [str(r["label"]).replace(" Crater PSR", "") for r in results_summary] + ["3-Crater Mean"]
    x = np.arange(len(names))
    w = 0.19

    m_lola = [float(r["lola_only_hf_r"]) for r in results_summary] + [mean_lola]
    m_alb = [float(r["albedo_only_hf_r"]) for r in results_summary] + [mean_alb]
    m_iso = [float(r["iso_3d_hf_r"]) for r in results_summary] + [mean_iso]
    m_aniso = [float(r["aniso_3d_hf_r"]) for r in results_summary] + [mean_aniso]

    bars = [
        ax.bar(x - 1.5 * w, m_lola, w, label="1. NASA LOLA 10 m/px Only", color="#64748b"),
        ax.bar(x - 0.5 * w, m_alb, w, label="2. LOLA + 2D Albedo Only", color="#f59e0b"),
        ax.bar(x + 0.5 * w, m_iso, w, label="3. LunarSFS 1-Bounce Lambertian 3D", color="#38bdf8"),
        ax.bar(x + 1.5 * w, m_aniso, w, label="4. LunarSFS Aniso Lunar-Lambert + Res 3D", color="#3fb950"),
    ]
    for grp in bars:
        for b in grp:
            h_v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h_v + 0.012, f"{h_v:.2f}", ha="center", va="bottom", color="#e6edf7", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, color="#e6edf7", fontsize=10.5)
    ax.set_ylabel("Unseen ShadowCam High-Freq Corr (HF r)", color="#e6edf7", fontsize=10.5)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", color="#222e44", linestyle="--", alpha=0.7)
    ax.tick_params(colors="#8b9cb6")
    for sp in ax.spines.values():
        sp.set_color("#222e44")
    ax.legend(facecolor="#0b1019", edgecolor="#222e44", labelcolor="#e6edf7", fontsize=8.5, loc="upper center", ncol=2)
    ax.set_title("Held-Out Real ShadowCam Micro-Topography Validation Across Three South Pole PSR Craters", color="#ffffff", fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    fig2_path = fig_dir / "multisite_psr_bars.png"
    fig.savefig(fig2_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    shutil.copy2(fig1_path, root / "docs" / "assets" / "multisite_psr_visual.png")
    shutil.copy2(fig2_path, root / "docs" / "assets" / "multisite_psr_bars.png")
    print(f"\nSaved publication figures -> {fig1_path}, {fig2_path}")


if __name__ == "__main__":
    main()
