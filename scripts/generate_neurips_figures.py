"""Generate publication-grade NeurIPS Datasets & Benchmarks figures for LunarSFS-Bench v1.0.

Produces 4 crisp vector PDF + 300-DPI PNG figures in `paper/figures/`:
  1. `neurips_fig1_qualitative.{pdf,png}` — Real unseen NASA LROC NAC qualitative hillshades
     (Apollo 11, King Crater, Reiner Gamma): Input | Coarse Prior | Self-Sup U-Net | LunarSFS-Hybrid | NASA GT DTM
  2. `neurips_fig2_pareto_scaling.{pdf,png}` — 6-Family Accuracy-vs-Runtime Pareto frontier + K=1..6 view scaling
  3. `neurips_fig3_psr_uq_safety.{pdf,png}` — Track 2 Real KPLO ShadowCam PSR gains + Epistemic UQ Failure Detection (AUROC=1.000)
  4. `neurips_fig4_multiworld_transfer.{pdf,png}` — Moon-Only vs. 7-World Foundation transfer (incl. 100% unseen Enceladus)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch

from lunarsfs.benchmark.baselines import (
    evaluate_reconstruction,
    infer_neural_model,
    solve_hybrid_neural_physics,
)
from lunarsfs.benchmark.dataset import LunarSFSBenchDataset
from lunarsfs.models.neural_prior import load_neural_prior
from lunarsfs.physics.normals import height_to_normals

# Clean NeurIPS publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito inspired palette
C_GRAY = "#64748b"
C_ORANGE = "#e69f00"
C_SKY = "#56b4e9"
C_GREEN = "#009e73"
C_BLUE = "#0072b2"
C_VERM = "#d55e00"
C_PURPLE = "#9333ea"
C_PINK = "#cc79a7"


def _hillshade(h: np.ndarray, pixel_scale: float, az_deg: float = 315.0, el_deg: float = 28.0) -> np.ndarray:
    """Compute crisp Lambertian hillshade of a DEM for clean visual topography inspection."""
    t = torch.from_numpy(h.astype(np.float32))
    n = height_to_normals(t, pixel_scale=pixel_scale)
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    sx = float(np.cos(el) * np.sin(az))
    sy = float(np.cos(el) * np.cos(az))
    sz = float(np.sin(el))
    shade = (n[..., 0] * sx + n[..., 1] * sy + n[..., 2] * sz).clamp(0.0, 1.0).numpy()
    p2, p98 = np.percentile(shade, [2, 98])
    return np.clip((shade - p2) / max(p98 - p2, 1e-5), 0.0, 1.0)


def make_fig1_qualitative(root: Path, out_dir: Path) -> None:
    """Generate Fig 1: Live qualitative micro-topography on 3 strictly unseen NASA LROC sites."""
    ds_te = LunarSFSBenchDataset(root / "data" / "lunarsfs_bench", split="test")
    # Pick 1 representative tile per unseen test site: apollo11, king_crater, reiner_gamma
    chosen = {}
    for i in range(len(ds_te)):
        smp = ds_te[i]
        sk = smp["site_key"]
        if sk not in chosen:
            chosen[sk] = smp
        if len(chosen) == 3:
            break

    order = [
        ("apollo11", "Apollo 11\n(Mare Tranquillitatis)"),
        ("king_crater", "King Crater\n(Highland Melt Pond)"),
        ("reiner_gamma", "Reiner Gamma\n(Magnetic Swirl)"),
    ]
    dev = torch.device("cpu")
    model = load_neural_prior(root / "outputs" / "neural_prior" / "solar_unet_v1.pt", device=dev)

    fig, axes = plt.subplots(3, 5, figsize=(11.2, 6.7), gridspec_kw={"wspace": 0.06, "hspace": 0.14})
    col_titles = [
        "Real NASA LROC NAC\n(Input View 1 + Sun)",
        "Coarse Prior\n(LOLA-Scale Blur)",
        "SolarConditionedUNet\n(0-GT, 4 ms)",
        "LunarSFS-Hybrid\n(0-GT + 45-Step INR)",
        "NASA Stereo DTM\n(Held-Out Ground Truth)",
    ]

    for row, (sk, label) in enumerate(order):
        smp = chosen[sk]
        px = float(smp["pixel_scale"])
        img0 = smp["images_train"][0].numpy()
        sv0 = smp["sun_train"][0].numpy()
        h_prior = smp["prior_lola"].numpy()
        h_gt = smp["dtm_gt"].numpy()

        # Run zero-shot neural prior + 45-step Hybrid BARF-INR live
        h_nn_t, a_nn_t, dt_nn = infer_neural_model(model, smp, device=dev)
        h_hyb_t, a_hyb_t, dt_hyb = solve_hybrid_neural_physics(
            model,
            smp,
            refine_steps=45,
            seed=42,
            device=dev,
        )
        m_prior = evaluate_reconstruction(smp["prior_lola"], torch.full_like(h_nn_t, 0.14), smp, 0.0)
        m_nn = evaluate_reconstruction(h_nn_t, a_nn_t, smp, dt_nn)
        m_hyb = evaluate_reconstruction(h_hyb_t, a_hyb_t, smp, dt_hyb)

        # Render consistent directional hillshades
        hs_prior = _hillshade(h_prior, px)
        hs_nn = _hillshade(h_nn_t.numpy(), px)
        hs_hyb = _hillshade(h_hyb_t.numpy(), px)
        hs_gt = _hillshade(h_gt, px)

        # Normalize input image
        p2, p98 = np.percentile(img0, [2, 98])
        img_vis = np.clip((img0 - p2) / max(p98 - p2, 1e-5), 0.0, 1.0)

        panels = [
            (img_vis, f"{px:.2f} m/px · K={smp['images_train'].shape[0]}"),
            (hs_prior, f"RMSE {m_prior['height_rmse_m']:.2f} m\nHF r 0.00"),
            (hs_nn, f"RMSE {m_nn['height_rmse_m']:.2f} m\nHF r {m_nn['hf_corr_r']:.2f}"),
            (hs_hyb, f"RMSE {m_hyb['height_rmse_m']:.2f} m\nHF r {m_hyb['hf_corr_r']:.2f}"),
            (hs_gt, f"Δz span {float(np.ptp(h_gt)):.1f} m"),
        ]

        for col, (arr, badge) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(arr, cmap="gray", vmin=0.0, vmax=1.0, interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.7 if col != 3 else 1.5)
                sp.set_edgecolor("#cbd5e1" if col != 3 else C_PURPLE)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9.2, fontweight="bold", pad=6,
                             color=(C_PURPLE if col == 3 else "#0f172a"))
            if col == 0:
                ax.set_ylabel(label, fontsize=9.0, fontweight="bold", labelpad=6, color="#0f172a")
                # Draw Sun illumination vector arrow on input photo
                H, W = arr.shape
                ax.annotate(
                    "",
                    xy=(W * 0.16 + float(sv0[0]) * W * 0.16, H * 0.18 - float(sv0[1]) * H * 0.16),
                    xytext=(W * 0.16, H * 0.18),
                    arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.8),
                )
            # Crisp bottom-left metric pill
            ax.text(
                0.04, 0.05, badge,
                transform=ax.transAxes,
                fontsize=7.3,
                color="white",
                va="bottom",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", alpha=0.78, edgecolor="none"),
            )
            # Adaptive scale bar on Ground Truth column (never overflows narrow 0.4 m/px Apollo 11 tiles!)
            if col == 4:
                bar_m = 20.0 if px < 0.7 else 50.0
                bar_px = bar_m / px
                H, W = arr.shape
                x0 = W - bar_px - 8
                y0 = H - 10
                ax.plot([x0, x0 + bar_px], [y0, y0], color="#facc15", lw=2.2)
                ax.text(x0 + bar_px / 2, y0 - 4, f"{int(bar_m)} m", color="#facc15", fontsize=7.0,
                        ha="center", va="bottom", fontweight="bold")

    fig.suptitle(
        "Qualitative Micro-Topography Reconstruction on Strictly Unseen Real NASA LROC Sites (Zero Ground-Truth Training)",
        fontsize=11.0,
        fontweight="bold",
        y=0.995,
    )
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"neurips_fig1_qualitative.{ext}")
    plt.close(fig)
    print("Saved neurips_fig1_qualitative.{pdf,png}")


def make_fig2_pareto_scaling(bench: dict, out_dir: Path) -> None:
    """Generate Fig 2: 6-family accuracy-vs-runtime Pareto frontier & K=1..6 view scaling."""
    t1 = bench["track1_summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"wspace": 0.30})

    # Panel A: Pareto scatter (log runtime vs RMSE, bubble size = PSNR)
    items = [
        ("2. Frankot-Chellappa PS", "Frankot-Chellappa", C_GRAY, "s", (10, -4)),
        ("3. Diff. Physics SFS (Lunar-Lambert)", "Diff. SFS (L-L)", C_SKY, "D", (-82, -14)),
        ("4. Diff. Physics SFS (Hapke BRDF)", "Diff. SFS (Hapke)", C_BLUE, "D", (-80, 14)),
        ("5. Coordinate INR (BARF MLP)", "BARF-INR (150-step)", C_ORANGE, "^", (-28, -22)),
        ("6. Supervised ResUNet (DTM GT)", "Supervised ResUNet (GT)", C_VERM, "o", (12, -10)),
        ("7. Attention-PS Transformer (Self-Sup)", "Attn-PS Transf. (0-GT)", C_PINK, "P", (8, 22)),
        ("8. SolarConditionedUNet (Self-Sup, 0-GT)", "SolarUNet (0-GT)", C_GREEN, "o", (14, -4)),
        ("9. LunarSFS-Hybrid (Self-Sup + 45-step BARF-INR)", "LunarSFS-Hybrid\n(0-GT + 45-step INR)", C_PURPLE, "*", (-52, 42)),
    ]
    prior_rmse = t1["1. Coarse Prior (LOLA-scale)"]["height_rmse_m"]["mean"]
    ax1.axhline(prior_rmse, color="#475569", ls="--", lw=1.1, zorder=1)
    ax1.text(2.95, prior_rmse + 0.004, f"Coarse Prior ({prior_rmse:.3f} m)",
             fontsize=7.4, color="#475569", style="italic", ha="right")

    for key, short, col, mk, offset in items:
        rec = t1[key]
        rt = max(rec["runtime_sec"]["mean"], 0.0038)
        rmse = rec["height_rmse_m"]["mean"]
        err = rec["height_rmse_m"]["std"]
        psnr = rec["relight_psnr_db"]["mean"]
        sz = 195 if mk == "*" else max(55, (psnr - 14.0) * 6.5)
        ax1.errorbar(rt, rmse, yerr=err, fmt="none", ecolor=col, elinewidth=1.1, capsize=2.5, zorder=2)
        ax1.scatter(rt, rmse, s=sz, c=col, marker=mk, edgecolor="#0f172a", linewidth=0.7, zorder=3)
        ax1.annotate(
            f"{short} ({psnr:.1f} dB)",
            xy=(rt, rmse),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.3,
            fontweight=("bold" if mk == "*" else "normal"),
            color=("#3b0764" if mk == "*" else "#1e293b"),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65),
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.0025, 3.2)
    ax1.set_ylim(0.188, 0.43)
    ax1.set_xlabel("Per-Tile Inference / Solve Time (s, log) — Faster ←")
    ax1.set_ylabel("Unseen Site Height RMSE (m) ↓")
    ax1.set_title("(a) Accuracy vs. Runtime Pareto Frontier (3 Seeds)", fontweight="bold", pad=8)
    ax1.grid(True, which="major", ls=":", alpha=0.45)

    # Panel B: View scaling K = 1, 2, 4, 6
    ks = [1, 2, 4, 6]
    kv = bench["k_view_scaling_rmse_m"]
    styles = [
        ("Supervised ResUNet", "Supervised ResUNet (DTM GT)", C_VERM, "o", "-"),
        ("SolarConditionedUNet (Self-Sup)", "SolarConditionedUNet (0-GT Self-Sup)", C_GREEN, "s", "-"),
        ("Attention-PS Transformer", "Attention-PS Transformer (0-GT Self-Sup)", C_PINK, "^", "--"),
    ]
    ax2.axhline(prior_rmse, color="#475569", ls="--", lw=1.1, label=f"Coarse Prior ({prior_rmse:.3f} m)")
    hyb_rmse = t1["9. LunarSFS-Hybrid (Self-Sup + 45-step BARF-INR)"]["height_rmse_m"]["mean"]
    ax2.axhline(hyb_rmse, color=C_PURPLE, ls=":", lw=1.4, label=f"LunarSFS-Hybrid K=6 ({hyb_rmse:.3f} m, 0-GT)")
    for key, lbl, col, mk, ls in styles:
        ys = [kv[key][str(k)] for k in ks]
        ax2.plot(ks, ys, marker=mk, ls=ls, color=col, lw=1.9, markersize=6.0, label=lbl)
        for k_val, y_val in zip(ks, ys):
            if key == "Supervised ResUNet":
                dy = -0.0036
            elif key == "SolarConditionedUNet (Self-Sup)":
                dy = 0.0022 if k_val == 2 else -0.0036
            else:
                dy = -0.0036 if k_val == 2 else 0.0022
            ax2.text(k_val, y_val + dy, f"{y_val:.3f}", fontsize=7.2, ha="center", color=col, fontweight="bold")

    ax2.set_xticks(ks)
    ax2.set_xticklabels(["K=1\n(Single Image)", "K=2", "K=4", "K=6\n(Full Stack)"])
    ax2.set_ylim(0.205, 0.264)
    ax2.set_xlabel("Number of Input Orbital Sun Views ($K$)")
    ax2.set_ylabel("Unseen Site Height RMSE (m) ↓")
    ax2.set_title("(b) Multi-View Scaling & Single-Image ($K=1$) Recovery", fontweight="bold", pad=8)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#e2e8f0", fontsize=7.3)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"neurips_fig2_pareto_scaling.{ext}")
    plt.close(fig)
    print("Saved neurips_fig2_pareto_scaling.{pdf,png}")


def make_fig3_psr_uq_safety(bench: dict, out_dir: Path) -> None:
    """Generate Fig 3: Track 2 Real KPLO ShadowCam PSR improvements + Epistemic UQ Failure Detection."""
    t2 = bench["track2_psr_uq"]
    recs = sorted(t2["records"], key=lambda r: r["delta_hf_r"], reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.45), gridspec_kw={"wspace": 0.30})

    # Panel A: Grouped horizontal bars (LOLA vs 1+2-Bounce Radiosity HF r)
    names = [r["crater"].replace(" PSR", "") for r in recs]
    lola_r = [r["lola_hf_r"] for r in recs]
    rad_r = [r["radiosity_hf_r"] for r in recs]
    y = np.arange(len(recs))
    h = 0.36

    ax1.barh(y + h / 2, lola_r, height=h, color="#94a3b8", edgecolor="#475569", lw=0.6)
    bar_cols = [C_GREEN if r["delta_hf_r"] > 0 else C_VERM for r in recs]
    ax1.barh(y - h / 2, rad_r, height=h, color=bar_cols, edgecolor="#0f172a", lw=0.6)

    for i, r in enumerate(recs):
        d = r["delta_hf_r"]
        x_pos = max(0.0, r["lola_hf_r"], r["radiosity_hf_r"]) + 0.03
        ax1.text(x_pos, i - 0.03, f"{d:+.3f}", va="center", ha="left", fontsize=7.8,
                 fontweight="bold", color=(C_GREEN if d > 0 else C_VERM))

    ax1.axvline(0.0, color="#334155", lw=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.20, 1.04)
    ax1.set_ylim(len(recs) - 0.35, -0.65)
    ax1.set_xlabel("Held-Out ShadowCam Micro-Topo Correlation (HF $r$ ↑)")
    ax1.set_title("(a) Real South Pole PSR Reconstruction ($n=8$ Craters)", fontweight="bold", pad=8)
    ax1.grid(True, axis="x", ls=":", alpha=0.45)

    p_lola = mpatches.Patch(color="#94a3b8", label="LOLA Prior (Mean 0.221)")
    p_ok = mpatches.Patch(color=C_GREEN, label="1+2-Bounce Improved (6/8, Mean 0.405)")
    p_bad = mpatches.Patch(color=C_VERM, label="Degraded (2/8, Auto-Flagged)")
    ax1.legend(handles=[p_lola, p_ok, p_bad], loc="upper center", bbox_to_anchor=(0.50, -0.18),
               ncol=1, frameon=True, framealpha=0.94, fontsize=7.5)

    # Panel B: Epistemic σ_z vs ΔHF r failure detection scatter
    sig = np.array([r["mean_sigma_z_m"] for r in recs])
    dhf = np.array([r["delta_hf_r"] for r in recs])
    ax2.axvspan(0.60, 0.88, color="#fee2e2", alpha=0.55, zorder=0)
    ax2.axvline(0.60, color=C_VERM, ls="--", lw=1.2, zorder=1)
    ax2.axhline(0.0, color="#475569", ls=":", lw=1.0, zorder=1)

    # Linear fit
    m_sl, b_int = np.polyfit(sig, dhf, 1)
    xs = np.linspace(0.20, 0.83, 50)
    ax2.plot(xs, m_sl * xs + b_int, color="#334155", ls="-.", lw=1.1, alpha=0.75)

    offsets = {
        "Nobile Rim 2": (10, -3),
        "Haworth": (10, 2),
        "Shackleton Floor": (-52, -18),
        "Nobile Rim 1": (10, 6),
        "Connecting Ridge": (-54, -18),
        "De Gerlache Kocher": (8, 12),
        "De Gerlache Rim 1": (-28, 16),
        "Amundsen Rim": (-68, -14),
    }
    for r in recs:
        nm = r["crater"].replace(" PSR", "")
        ok = r["delta_hf_r"] > 0
        ax2.scatter(
            r["mean_sigma_z_m"],
            r["delta_hf_r"],
            s=75,
            c=(C_GREEN if ok else C_VERM),
            marker=("o" if ok else "X"),
            edgecolor="#0f172a",
            lw=0.8,
            zorder=3,
        )
        dx, dy = offsets.get(nm, (6, 4))
        ax2.annotate(
            nm,
            xy=(r["mean_sigma_z_m"], r["delta_hf_r"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            fontweight=("bold" if not ok else "normal"),
            color=("#7f1d1d" if not ok else "#0f172a"),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6),
        )

    ax2.text(
        0.03, 0.05,
        f"Spearman $\\rho$ = {t2['spearman_sigma_vs_delta_hf_r']:.3f}\n"
        f"Failure AUROC = {t2['auroc_sigma_failure_detection']:.3f}",
        transform=ax2.transAxes,
        va="bottom", ha="left",
        fontsize=8.2,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
    )
    ax2.text(0.618, 0.57, "High-$\\sigma_z$ Rejection\nZone ($>0.60$ m)", fontsize=7.6, color="#991b1b", fontweight="bold")
    ax2.set_xlim(0.18, 0.87)
    ax2.set_ylim(-0.20, 0.69)
    ax2.set_xlabel("Epistemic Physics-Perturbed Uncertainty $\\sigma_z$ (m)")
    ax2.set_ylabel("Micro-Topo Gain $\\Delta$HF $r$ (Radiosity $-$ LOLA)")
    ax2.set_title("(b) Zero-Label PSR Failure Detection via Epistemic $\\sigma_z$", fontweight="bold", pad=8)
    ax2.grid(True, ls=":", alpha=0.45)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"neurips_fig3_psr_uq_safety.{ext}")
    plt.close(fig)
    print("Saved neurips_fig3_psr_uq_safety.{pdf,png}")


def make_fig4_multiworld_transfer(mw_res: dict, v1_v2: dict, out_dir: Path) -> None:
    """Generate Fig 4: Multi-World Planetary Foundation Transfer (3 Seeds + v1→v2 upgrade)."""
    summ = mw_res["summary"]
    worlds = [
        ("Moon (Unseen NAC)", "Moon\n(12 Unseen NAC)"),
        ("Mars (Jezero+Gale)", "Mars\n(Jezero, Gale)"),
        ("Mercury (Caloris+Prokofiev)", "Mercury\n(Caloris, Prok.)"),
        ("Enceladus (UNSEEN WORLD)", "Enceladus\n(Unseen World)"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35), gridspec_kw={"wspace": 0.30})

    x = np.arange(len(worlds))
    w = 0.24

    # Panel A: Relight PSNR (dB) across 3 regimes (mean ± std)
    regimes = [
        ("Moon-Only (100/0)", "Moon-Only (100/0)", C_GRAY),
        ("Multi-World Balanced (70/30)", "Multi-World (70/30)", C_BLUE),
        ("Multi-World Equal (50/50)", "Multi-World (50/50)", C_PURPLE),
    ]
    for idx, (rk, rlbl, col) in enumerate(regimes):
        means = [summ[rk][wk]["relight_psnr_db_mean"] for wk, _ in worlds]
        stds = [summ[rk][wk]["relight_psnr_db_std"] for wk, _ in worlds]
        pos = x + (idx - 1) * w
        ax1.bar(pos, means, width=w, yerr=stds, capsize=2.8, color=col, edgecolor="#0f172a", lw=0.6, label=rlbl)
        if idx == 2:
            for xi, (wk, _) in enumerate(worlds):
                diff = summ["Multi-World Equal (50/50)"][wk]["relight_psnr_db_mean"] - summ["Moon-Only (100/0)"][wk]["relight_psnr_db_mean"]
                if diff > 0.5:
                    ax1.text(pos[xi], means[xi] + stds[xi] + 0.65, f"+{diff:.1f} dB",
                             ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_PURPLE)

    ax1.set_xticks(x)
    ax1.set_xticklabels([wl for _, wl in worlds], fontsize=8.2)
    ax1.set_ylim(10, 44.5)
    ax1.set_ylabel("Zero-Shot Relighting PSNR (dB) ↑")
    ax1.set_title("(a) Photometric Relighting Fidelity (3 Seeds)", fontweight="bold", pad=8)
    ax1.grid(True, axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=3, frameon=True, framealpha=0.94, fontsize=7.5)

    # Panel B: Relative RMSE Change (%) — Old v1 (Synthetic+Moon) vs Moon-Only vs Multi-World Foundation v2
    rmse_v1 = [v1_v2["v1_old"][wk]["rmse_m"] for wk, _ in worlds]
    rmse_mo = [summ["Moon-Only (100/0)"][wk]["rmse_m_mean"] for wk, _ in worlds]
    rmse_mw = [v1_v2["mw_70_30_420"][wk]["rmse_m"] for wk, _ in worlds]

    norm_v1 = [100.0] * len(worlds)
    norm_mo = [100.0 * m / v for m, v in zip(rmse_mo, rmse_v1)]
    norm_mw = [100.0 * m / v for m, v in zip(rmse_mw, rmse_v1)]

    ax2.bar(x - w, norm_v1, width=w, color="#cbd5e1", edgecolor="#475569", lw=0.6, label="Legacy v1 (Synth+Moon)")
    ax2.bar(x, norm_mo, width=w, color=C_ORANGE, edgecolor="#0f172a", lw=0.6, label="Real Moon-Only (0-GT)")
    ax2.bar(x + w, norm_mw, width=w, color=C_GREEN, edgecolor="#0f172a", lw=0.6, label="Multi-World v2 (Live)")

    for xi in range(len(worlds)):
        red = norm_mw[xi] - 100.0
        ax2.text(
            x[xi] + w,
            norm_mw[xi] + 2.2,
            f"{red:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#065f46",
        )

    ax2.axhline(100.0, color="#475569", ls="--", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([wl for _, wl in worlds], fontsize=8.2)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Relative RMSE (% of Legacy v1) ↓")
    ax2.set_title("(b) Cross-World Error Reduction (v1 → Multi-World v2)", fontweight="bold", pad=8)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=3, frameon=True, framealpha=0.94, fontsize=7.4)

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"neurips_fig4_multiworld_transfer.{ext}")
    plt.close(fig)
    print("Saved neurips_fig4_multiworld_transfer.{pdf,png}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = json.loads((root / "paper" / "benchmark" / "benchmark_results.json").read_text(encoding="utf-8"))
    mw_res = json.loads((root / "paper" / "benchmark" / "multiworld_foundation_results.json").read_text(encoding="utf-8"))
    v1_v2 = json.loads((root / "paper" / "benchmark" / "foundation_v2_vs_v1.json").read_text(encoding="utf-8"))

    make_fig1_qualitative(root, out_dir)
    make_fig2_pareto_scaling(bench, out_dir)
    make_fig3_psr_uq_safety(bench, out_dir)
    make_fig4_multiworld_transfer(mw_res, v1_v2, out_dir)
    print("All 4 publication-grade NeurIPS figures generated cleanly!")


if __name__ == "__main__":
    main()
