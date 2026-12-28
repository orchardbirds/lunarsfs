"""Diagnostic visualizations for lunar 3D reconstruction & relighting validation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lunarsfs.data.synthetic import SyntheticLunarScene
from lunarsfs.models.uncertainty import EnsembleUQResult
from lunarsfs.solver import ReconstructionResult


def save_diagnostic_dashboard(
    scene: SyntheticLunarScene,
    result: ReconstructionResult,
    out_path: str | Path,
) -> Path:
    """Save a 3x3 diagnostic figure comparing GT, LOLA prior, prediction, and held-out relighting."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h_gt = scene.height_gt.detach().cpu().numpy()
    h_lola = scene.height_lola.detach().cpu().numpy()
    h_pr = result.height_pred.detach().cpu().numpy()
    h_err = h_pr - h_gt

    a_gt = scene.albedo_gt.detach().cpu().numpy()
    a_pr = result.albedo_pred.detach().cpu().numpy()

    rel_gt = scene.test_images[0].detach().cpu().numpy()
    rel_pr = result.relight_pred[0].detach().cpu().numpy()
    rel_err = np.abs(rel_pr - rel_gt)

    extent = [0, h_gt.shape[1] * scene.pixel_scale, h_gt.shape[0] * scene.pixel_scale, 0]
    h_vmin, h_vmax = float(np.percentile(h_gt, 1)), float(np.percentile(h_gt, 99))
    a_vmin, a_vmax = float(a_gt.min()), float(a_gt.max())
    err_lim = max(0.5, float(np.percentile(np.abs(h_err[4:-4, 4:-4]), 99)))

    fig, axes = plt.subplots(3, 3, figsize=(14, 12.5), constrained_layout=True)
    m = result.metrics
    fig.suptitle(
        f"LunarSFS — {result.model_name} | "
        f"Height RMSE: {m['height_rmse_m']:.3f} m (LOLA: {m['lola_baseline_rmse_m']:.3f} m, "
        f"-{m['height_improvement_pct']:.1f}%) | "
        f"Boulders: {m['boulder_rmse_m']:.3f} m | "
        f"Relight PSNR: {m['relight_psnr_db']:.1f} dB | {result.elapsed_sec:.1f}s",
        fontsize=12,
        fontweight="bold",
    )

    # Row 1: Elevation maps
    im0 = axes[0, 0].imshow(h_gt, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 0].set_title("Ground Truth Elevation (m)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(h_lola, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 1].set_title(f"Coarse LOLA Prior (RMSE {m['lola_baseline_rmse_m']:.2f} m)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(h_pr, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 2].set_title(f"Reconstructed 3D Elevation (RMSE {m['height_rmse_m']:.3f} m)")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    # Row 2: Elevation error & Albedo disentanglement
    im3 = axes[1, 0].imshow(h_err, cmap="RdBu_r", vmin=-err_lim, vmax=err_lim, extent=extent)
    axes[1, 0].set_title("Elevation Error (Pred - GT, m)")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im4 = axes[1, 1].imshow(a_gt, cmap="gray", vmin=a_vmin, vmax=a_vmax, extent=extent)
    axes[1, 1].set_title("Ground Truth Albedo")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)

    im5 = axes[1, 2].imshow(a_pr, cmap="gray", vmin=a_vmin, vmax=a_vmax, extent=extent)
    axes[1, 2].set_title(f"Recovered Albedo (RMSE {m['albedo_rmse']:.4f})")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)

    # Row 3: Held-out novel sun-angle relighting check
    az, el = scene.test_sun_az_el[0]
    img_vmax = float(np.percentile(rel_gt, 99.5))

    im6 = axes[2, 0].imshow(rel_gt, cmap="gray", vmin=0.0, vmax=img_vmax, extent=extent)
    axes[2, 0].set_title(f"Held-Out Real View (Az {az:.0f}°, El {el:.0f}°)")
    fig.colorbar(im6, ax=axes[2, 0], fraction=0.046, pad=0.04)

    im7 = axes[2, 1].imshow(rel_pr, cmap="gray", vmin=0.0, vmax=img_vmax, extent=extent)
    axes[2, 1].set_title(f"Predicted Relighting (PSNR {m['relight_psnr_db']:.1f} dB)")
    fig.colorbar(im7, ax=axes[2, 1], fraction=0.046, pad=0.04)

    im8 = axes[2, 2].imshow(rel_err, cmap="inferno", vmin=0.0, vmax=max(0.03, img_vmax * 0.2), extent=extent)
    axes[2, 2].set_title("Held-Out Relighting |Error|")
    fig.colorbar(im8, ax=axes[2, 2], fraction=0.046, pad=0.04)

    for ax in axes.flat:
        ax.set_xlabel("East (m)")
        ax.set_ylabel("South (m)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_model_comparison(
    scene: SyntheticLunarScene,
    results: list[ReconstructionResult],
    out_path: str | Path,
) -> Path:
    """Save convergence curves and a 1D elevation cross-section through the crater & boulders."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)

    # Left: Height RMSE convergence over training steps
    ax = axes[0]
    lola_rmse = results[0].metrics["lola_baseline_rmse_m"]
    ax.axhline(lola_rmse, color="gray", linestyle="--", label=f"LOLA Prior ({lola_rmse:.3f} m)")
    for res in results:
        ax.plot(
            res.history["step"],
            res.history["height_rmse_m"],
            linewidth=2.0,
            label=f"{res.model_name} (final {res.metrics['height_rmse_m']:.3f} m, {res.elapsed_sec:.1f}s)",
        )
    ax.set_title("3D Elevation Error Convergence")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Height RMSE (m)")
    ax.grid(alpha=0.3)
    ax.legend()

    # Right: Elevation transect across the middle of the scene
    ax = axes[1]
    row = int(scene.height_gt.shape[0] * 0.48)
    x_m = np.arange(scene.height_gt.shape[1]) * scene.pixel_scale
    ax.plot(x_m, scene.height_gt[row].detach().cpu().numpy(), color="black", linewidth=2.4, label="Ground Truth")
    ax.plot(
        x_m,
        scene.height_lola[row].detach().cpu().numpy(),
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="Coarse LOLA Prior",
    )
    for res in results:
        ax.plot(
            x_m,
            res.height_pred[row].detach().cpu().numpy(),
            linewidth=1.7,
            alpha=0.9,
            label=res.model_name,
        )
    ax.set_title(f"Crater & Rim Elevation Profile (y = {row * scene.pixel_scale:.1f} m)")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("Elevation (m)")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_robust_ablation_dashboard(
    scene: SyntheticLunarScene,
    naive_result: ReconstructionResult,
    uq_result: EnsembleUQResult,
    out_path: str | Path,
) -> Path:
    """Save a 2x3 dashboard comparing Naive SFS vs. Self-Calibrating Ensemble UQ."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h_gt = scene.height_gt.detach().cpu().numpy()
    h_naive = naive_result.height_pred.detach().cpu().numpy()
    h_ens = uq_result.height_mean.detach().cpu().numpy()
    h_std = uq_result.height_std.detach().cpu().numpy()
    h_abs_err = np.abs(h_ens - h_gt)

    extent = [0, h_gt.shape[1] * scene.pixel_scale, h_gt.shape[0] * scene.pixel_scale, 0]
    h_vmin, h_vmax = float(np.percentile(h_gt, 1)), float(np.percentile(h_gt, 99))

    m_n = naive_result.metrics
    m_u = uq_result.metrics

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), constrained_layout=True)
    fig.suptitle(
        f"LunarSFS Milestone 2 — Self-Calibrating Photometric Stereo & Uncertainty\n"
        f"Naive RMSE: {m_n['height_rmse_m']:.3f} m (Boulders {m_n['boulder_rmse_m']:.3f} m)  →  "
        f"Self-Calibrated Ensemble RMSE: {m_u['height_rmse_m']:.3f} m (Boulders {m_u['boulder_rmse_m']:.3f} m) | "
        f"Shift Error: {m_u['init_shift_rmse_px']:.2f} px → {m_u['final_shift_rmse_px']:.2f} px",
        fontsize=11.5,
        fontweight="bold",
    )

    # Row 1: Ground truth vs Naive vs Self-Calibrated Ensemble Mean
    im0 = axes[0, 0].imshow(h_gt, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 0].set_title("Ground Truth Elevation (m)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(h_naive, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 1].set_title(
        f"Naive SFS (No Alignment)\nRMSE {m_n['height_rmse_m']:.3f} m | Relight {m_n['relight_psnr_db']:.1f} dB"
    )
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(h_ens, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 2].set_title(
        f"Self-Calibrated Ensemble Mean\nRMSE {m_u['height_rmse_m']:.3f} m | Relight {m_u['relight_psnr_db']:.1f} dB"
    )
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    for ax in axes[0]:
        ax.set_xlabel("East (m)")
        ax.set_ylabel("South (m)")

    # Row 2, Col 0: Per-image shift recovery (True vs Recovered dx/dy)
    ax_al = axes[1, 0]
    true_dx = scene.true_shift_dx_px.detach().cpu().numpy()
    true_dy = scene.true_shift_dy_px.detach().cpu().numpy()
    # Average recovered shifts across ensemble members
    rec_dx = np.mean([m.pred_shift_dx_px.cpu().numpy() for m in uq_result.members if m.pred_shift_dx_px is not None], axis=0)
    rec_dy = np.mean([m.pred_shift_dy_px.cpu().numpy() for m in uq_result.members if m.pred_shift_dy_px is not None], axis=0)
    rec_dx -= rec_dx.mean() - true_dx.mean()
    rec_dy -= rec_dy.mean() - true_dy.mean()

    idx = np.arange(len(true_dx))
    ax_al.scatter(true_dx, true_dy, s=75, color="black", marker="o", label="True Shift (px)", zorder=3)
    ax_al.scatter(rec_dx, rec_dy, s=60, color="#1f77b4", marker="x", linewidths=2.2, label="Recovered Shift (px)", zorder=4)
    for k in idx:
        ax_al.plot([true_dx[k], rec_dx[k]], [true_dy[k], rec_dy[k]], color="crimson", alpha=0.65, linewidth=1.2)
    lim = max(2.2, float(max(np.abs(true_dx).max(), np.abs(true_dy).max())) * 1.25)
    ax_al.set_xlim(-lim, lim)
    ax_al.set_ylim(-lim, lim)
    ax_al.axhline(0, color="gray", lw=0.7, alpha=0.5)
    ax_al.axvline(0, color="gray", lw=0.7, alpha=0.5)
    ax_al.set_aspect("equal")
    ax_al.grid(alpha=0.3)
    ax_al.set_xlabel("Shift Δx (px)")
    ax_al.set_ylabel("Shift Δy (px)")
    ax_al.set_title(
        f"Sub-Pixel Alignment Recovery\n{m_u['init_shift_rmse_px']:.2f} px → {m_u['final_shift_rmse_px']:.2f} px | "
        f"Gain RMSE {m_u['final_gain_rmse']:.4f}"
    )
    ax_al.legend(loc="upper right", fontsize=8.5)

    # Row 2, Col 1: Predicted uncertainty (sigma_z)
    std_vmax = max(0.15, float(np.percentile(h_std[4:-4, 4:-4], 99)))
    im4 = axes[1, 1].imshow(h_std, cmap="magma", vmin=0.0, vmax=std_vmax, extent=extent)
    axes[1, 1].set_title(
        f"Predicted Uncertainty σ_z (m)\nSpearman ρ={m_u['uq_spearman_rho']:.2f} | Risk Ratio {m_u['uq_risk_ratio']:.2f}×"
    )
    axes[1, 1].set_xlabel("East (m)")
    axes[1, 1].set_ylabel("South (m)")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)

    # Row 2, Col 2: True absolute error
    err_vmax = max(0.25, float(np.percentile(h_abs_err[4:-4, 4:-4], 99)))
    im5 = axes[1, 2].imshow(h_abs_err, cmap="inferno", vmin=0.0, vmax=err_vmax, extent=extent)
    axes[1, 2].set_title(f"Actual |Elevation Error| (m)\nMean |err| = {float(h_abs_err[4:-4, 4:-4].mean()):.3f} m")
    axes[1, 2].set_xlabel("East (m)")
    axes[1, 2].set_ylabel("South (m)")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_uq_calibration_plot(
    scene: SyntheticLunarScene,
    naive_result: ReconstructionResult,
    uq_result: EnsembleUQResult,
    out_path: str | Path,
) -> Path:
    """Save UQ sparsification curve and 1D elevation profile with ±2σ confidence band."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    b = 4
    h_gt = scene.height_gt.detach().cpu().numpy()
    h_ens = uq_result.height_mean.detach().cpu().numpy()
    h_std = uq_result.height_std.detach().cpu().numpy()
    h_naive = naive_result.height_pred.detach().cpu().numpy()
    h_lola = scene.height_lola.detach().cpu().numpy()

    abs_err = np.abs(h_ens[b:-b, b:-b] - h_gt[b:-b, b:-b]).ravel()
    pred_std = h_std[b:-b, b:-b].ravel()

    # Sparsification curve: remove top p% most uncertain pixels and recompute RMSE
    fracs = np.linspace(0.0, 0.85, 35)
    order_pred = np.argsort(pred_std)  # ascending uncertainty
    order_oracle = np.argsort(abs_err)  # ascending true error
    n_tot = len(abs_err)

    rmse_pred = []
    rmse_oracle = []
    for f in fracs:
        keep = max(10, int(round(n_tot * (1.0 - f))))
        rmse_pred.append(float(np.sqrt(np.mean(abs_err[order_pred[:keep]] ** 2))))
        rmse_oracle.append(float(np.sqrt(np.mean(abs_err[order_oracle[:keep]] ** 2))))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), constrained_layout=True)

    # Left: Sparsification curve
    ax = axes[0]
    ax.plot(fracs * 100.0, rmse_pred, color="#1f77b4", lw=2.3, label="Ranked by Predicted σ_z (Ensemble UQ)")
    ax.plot(fracs * 100.0, rmse_oracle, color="black", lw=2.0, linestyle="--", label="Ideal Oracle Ranking")
    ax.axhline(rmse_pred[0], color="gray", lw=1.2, linestyle=":", label=f"Unfiltered RMSE ({rmse_pred[0]:.3f} m)")
    ax.set_title("Uncertainty Sparsification Curve (Risk Rejection)")
    ax.set_xlabel("Most Uncertain Pixels Filtered Out (%)")
    ax.set_ylabel("Remaining Height RMSE (m)")
    ax.grid(alpha=0.3)
    ax.legend()

    # Right: Elevation profile with ±2σ uncertainty corridor
    ax = axes[1]
    row = int(h_gt.shape[0] * 0.48)
    x_m = np.arange(h_gt.shape[1]) * scene.pixel_scale
    mean_row = h_ens[row]
    std_row = h_std[row]

    ax.fill_between(
        x_m,
        mean_row - 2.0 * std_row,
        mean_row + 2.0 * std_row,
        color="#1f77b4",
        alpha=0.25,
        label="Ensemble ±2σ Uncertainty",
    )
    ax.plot(x_m, h_gt[row], color="black", lw=2.2, label="Ground Truth")
    ax.plot(x_m, mean_row, color="#1f77b4", lw=1.8, label="Self-Calibrated Mean")
    ax.plot(x_m, h_naive[row], color="crimson", lw=1.4, linestyle="-.", alpha=0.8, label="Naive SFS (Misaligned)")
    ax.plot(x_m, h_lola[row], color="gray", lw=1.2, linestyle="--", alpha=0.8, label="Coarse LOLA Prior")
    ax.set_title(f"Crater & Boulder Profile with ±2σ Error Bars (y = {row * scene.pixel_scale:.1f} m)")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("Elevation (m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_apollo_dashboard(
    scene: SyntheticLunarScene,
    uq_result: EnsembleUQResult,
    site_name: str,
    out_path: str | Path,
) -> Path:
    """Save a 2x3 dashboard for real NASA LROC NAC + Stereo DTM validation."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h_ref = scene.height_gt.detach().cpu().numpy()
    h_lola = scene.height_lola.detach().cpu().numpy()
    h_pred = uq_result.height_mean.detach().cpu().numpy()
    h_std = uq_result.height_std.detach().cpu().numpy()
    a_pred = uq_result.albedo_mean.detach().cpu().numpy()

    rel_real = scene.test_images[0].detach().cpu().numpy()
    rel_pred = uq_result.relight_pred[0].detach().cpu().numpy()
    # Match global radiometric scale on real NAC I/F for clean visual comparison
    scale_fac = float(np.median(rel_real) / max(np.median(rel_pred), 1e-6))
    rel_pred_s = rel_pred * scale_fac

    extent = [0, h_ref.shape[1] * scene.pixel_scale, h_ref.shape[0] * scene.pixel_scale, 0]
    h_vmin, h_vmax = float(np.percentile(h_ref, 2)), float(np.percentile(h_ref, 98))
    m = uq_result.metrics
    az, el = scene.test_sun_az_el[0]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), constrained_layout=True)
    delta_str = (
        f"-{m['height_improvement_pct']:.1f}%"
        if m["height_improvement_pct"] >= 0
        else f"+{abs(m['height_improvement_pct']):.1f}%"
    )
    fig.suptitle(
        f"Real NASA Spacecraft Reconstruction — {site_name} ({scene.pixel_scale:.2f} m/px)\n"
        f"vs. NASA 2m Stereo DTM: Coarse Prior RMSE {m['lola_baseline_rmse_m']:.2f} m → "
        f"LunarSFS Ensemble RMSE {m['height_rmse_m']:.2f} m ({delta_str}) | "
        f"Held-Out Real NAC Relight PSNR: {m['relight_psnr_db']:.1f} dB",
        fontsize=11.5,
        fontweight="bold",
    )

    im0 = axes[0, 0].imshow(h_ref, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 0].set_title("NASA Stereo NAC DTM (2 m/px Ref)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(h_lola, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 1].set_title(f"Coarse LOLA-Scale Prior ({m['lola_baseline_rmse_m']:.2f} m RMSE)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(h_pred, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 2].set_title(f"LunarSFS {scene.pixel_scale:.2f} m/px DEM ({m['height_rmse_m']:.2f} m RMSE)")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    img_vmax = float(np.percentile(rel_real, 99.5))
    im3 = axes[1, 0].imshow(rel_real, cmap="gray", vmin=0.0, vmax=img_vmax, extent=extent)
    axes[1, 0].set_title(f"Held-Out Real LROC NAC (Az {az:.0f}°, El {el:.0f}°)")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im4 = axes[1, 1].imshow(rel_pred_s, cmap="gray", vmin=0.0, vmax=img_vmax, extent=extent)
    axes[1, 1].set_title(f"Predicted Relighting (PSNR {m['relight_psnr_db']:.1f} dB)")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)

    im5 = axes[1, 2].imshow(
        h_std, cmap="magma", vmin=0.0, vmax=max(0.25, float(np.percentile(h_std[4:-4, 4:-4], 98))), extent=extent
    )
    axes[1, 2].set_title(f"Ensemble Elevation Uncertainty σ_z (m)\nMean σ_z = {m['uq_mean_std_m']:.2f} m")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)

    for ax in axes.flat:
        ax.set_xlabel("East (m)")
        ax.set_ylabel("South (m)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_psr_dashboard(result, out_path: str | Path) -> Path:
    """Save a 2x3 dashboard demonstrating 3D reconstruction INSIDE a permanently shadowed crater."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sc = result.scene
    h_gt = sc.height_gt.detach().cpu().numpy()
    h_lola = sc.height_lola.detach().cpu().numpy()
    h_dir = result.height_direct.detach().cpu().numpy()
    h_rad = result.height_radiosity.detach().cpu().numpy()
    psr = sc.psr_mask.detach().cpu().numpy()
    sc_img0 = sc.shadowcam_images[0].detach().cpu().numpy()

    # Show fine PSR residual relief (h - h_lola) so hidden floor boulders pop visually!
    res_gt = np.where(psr, h_gt - h_lola, np.nan)
    res_dir = np.where(psr, h_dir - h_lola, np.nan)
    res_rad = np.where(psr, h_rad - h_lola, np.nan)

    extent = [0, h_gt.shape[1] * sc.pixel_scale, h_gt.shape[0] * sc.pixel_scale, 0]
    rlim = max(1.2, float(np.nanpercentile(np.abs(res_gt), 99)))
    m = result.metrics

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), constrained_layout=True)
    fig.suptitle(
        f"LunarSFS Research Extension — Seeing Inside Permanently Shadowed Regions (PSRs)\n"
        f"Direct-Only SFS Floor RMSE: {m['direct_psr_rmse_m']:.3f} m (blind)  →  "
        f"Differentiable 1-Bounce Radiosity SFS: {m['radiosity_psr_rmse_m']:.3f} m "
        f"(-{m['psr_improvement_vs_direct_pct']:.1f}%) | {m['psr_area_pct']:.0f}% Permanent Shadow",
        fontsize=11.5,
        fontweight="bold",
    )

    im0 = axes[0, 0].imshow(sc_img0, cmap="gray", vmin=0.0, vmax=float(np.percentile(sc_img0[psr], 99.5) * 1.4), extent=extent)
    axes[0, 0].contour(psr.astype(float), levels=[0.5], colors="cyan", linewidths=1.2, extent=extent, origin="upper")
    axes[0, 0].set_title("Simulated ShadowCam View (6° Polar Sun)\nCyan = 100% Permanently Shadowed Floor")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(h_gt, cmap="terrain", extent=extent)
    axes[0, 1].set_title("Ground Truth Polar Crater + Hidden Floor Boulders")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(h_rad, cmap="terrain", extent=extent)
    axes[0, 2].set_title("Reconstructed 3D Crater (1-Bounce Radiosity SFS)")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    cmap_res = plt.cm.RdBu_r.copy()
    cmap_res.set_bad("#141820")

    im3 = axes[1, 0].imshow(res_gt, cmap=cmap_res, vmin=-rlim, vmax=rlim, extent=extent)
    axes[1, 0].set_title("True Hidden PSR Relief (GT − LOLA, m)\n5 Boulders + 1 Micro-Crater in Total Darkness")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im4 = axes[1, 1].imshow(res_dir, cmap=cmap_res, vmin=-rlim, vmax=rlim, extent=extent)
    axes[1, 1].set_title(f"Direct-Only SFS PSR Relief (Blind)\nPSR Floor RMSE: {m['direct_psr_rmse_m']:.3f} m")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)

    im5 = axes[1, 2].imshow(res_rad, cmap=cmap_res, vmin=-rlim, vmax=rlim, extent=extent)
    axes[1, 2].set_title(f"Differentiable Radiosity SFS PSR Relief\nPSR Floor RMSE: {m['radiosity_psr_rmse_m']:.3f} m")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)

    for ax in axes.flat:
        ax.set_xlabel("East (m)")
        ax.set_ylabel("South (m)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_hazard_dashboard(
    height: np.ndarray,
    hazard_result,
    pixel_scale: float,
    site_name: str,
    out_path: str | Path,
) -> Path:
    """Save a 1x3 Artemis landing safety & 3D boulder catalog visualization."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    H, W = height.shape
    extent = [0, W * pixel_scale, H * pixel_scale, 0]
    s = hazard_result.summary

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), constrained_layout=True)
    fig.suptitle(
        f"Artemis / CLPS Landing Safety & 3D Boulder Analysis — {site_name}\n"
        f"Safe Area (<10° slope, <0.45m rock): {s['safe_landing_area_pct']:.1f}% | "
        f"3D Boulders Cataloged: {int(s['num_boulders_detected'])} "
        f"(Max Height {s['max_boulder_height_m']:.2f} m, Total Vol {s['total_boulder_volume_m3']:.1f} m³)",
        fontsize=11.5,
        fontweight="bold",
    )

    im0 = axes[0].imshow(hazard_result.ucb_slope_deg, cmap="RdYlGn_r", vmin=0.0, vmax=22.0, extent=extent)
    axes[0].set_title("Conservative +2σ Slope Map (deg)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(hazard_result.roughness_m, cmap="inferno", vmin=0.0, vmax=max(1.0, float(np.percentile(hazard_result.roughness_m, 99.5))), extent=extent)
    for b in hazard_result.boulders[:15]:
        circ = plt.Circle((b.east_m, b.south_m), b.diameter_m * 0.5, edgecolor="cyan", facecolor="none", lw=1.3)
        axes[1].add_patch(circ)
    axes[1].set_title(f"3D Roughness & Detected Boulders (n={len(hazard_result.boulders)})")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Safe touchdown pads overlay on terrain hillshade
    gy, gx = np.gradient(height, pixel_scale)
    shade = np.clip(0.65 - 0.5 * gx + 0.35 * gy, 0.0, 1.0)
    axes[2].imshow(shade, cmap="gray", extent=extent)
    safe_rgba = np.zeros((H, W, 4), dtype=np.float32)
    safe_rgba[hazard_result.safe_pad_mask] = [0.1, 0.85, 0.4, 0.38]
    axes[2].imshow(safe_rgba, extent=extent)
    for site in hazard_result.top_landing_sites:
        circ = plt.Circle((site.east_m, site.south_m), 4.0, edgecolor="#00ff88", facecolor="none", lw=2.2)
        axes[2].add_patch(circ)
        axes[2].text(
            site.east_m,
            site.south_m - 4.8,
            f"#{site.rank} ({site.max_slope_deg:.1f}°)",
            color="#00ff88",
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.65, edgecolor="none"),
        )
    axes[2].set_title("Safe Lander Pads (Green) & Top-3 Touchdown Sites")

    for ax in axes:
        ax.set_xlabel("East (m)")
        ax.set_ylabel("South (m)")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_real_shadowcam_dashboard(
    data,
    result,
    out_path: str | Path,
) -> Path:
    """Save a 2x3 scientific dashboard for real NASA ShadowCam Shackleton PSR reconstruction."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h_lola = data.height_lola.detach().cpu().numpy()
    h_pred = result.height_mean.detach().cpu().numpy()
    h_std = result.height_std.detach().cpu().numpy()
    dz = h_pred - h_lola
    macro_wall = result.bounce_test.macro_wall_radiance[0].detach().cpu().numpy()
    macro_dem = data.macro_dem.detach().cpu().numpy()

    gt_test = data.test_images[0].detach().cpu().numpy()
    pr_lola = result.test_pred_lola[0].detach().cpu().numpy()
    pr_3d = result.test_pred_3d[0].detach().cpu().numpy()

    extent = [0, h_pred.shape[1] * data.pixel_scale, h_pred.shape[0] * data.pixel_scale, 0]
    m_ext_km = data.macro_dem.shape[0] * data.macro_pixel_scale / 1000.0
    macro_extent = [-0.5 * m_ext_km, 0.5 * m_ext_km, 0.5 * m_ext_km, -0.5 * m_ext_km]

    m = result.metrics
    test_meta = data.test_meta[0]
    w_az, w_el = result.bounce_test.dominant_az_el[0]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.4), constrained_layout=True)
    fig.suptitle(
        f"Real NASA ShadowCam PSR 3D Reconstruction — Shackleton Crater Floor ({data.pixel_scale:.1f} m/px, {m['psr_area_pct']:.0f}% Permanent Shadow)\n"
        f"Held-Out Real ShadowCam Relighting: LOLA-Only {m['lola_only_psnr_db']:.1f} dB (HF r={m['lola_only_hf_r']:.2f})  →  "
        f"LOLA+Albedo {m['albedo_only_psnr_db']:.1f} dB (HF r={m['albedo_only_hf_r']:.2f})  →  "
        f"LunarSFS 3D Radiosity {m['radiosity_3d_psnr_db']:.1f} dB (HF r={m['radiosity_3d_hf_r']:.2f})",
        fontsize=11.0,
        fontweight="bold",
    )

    # Panel 0,0: Macro 28 km Shackleton Crater wall illumination for the held-out test view!
    axes[0, 0].imshow(macro_dem, cmap="terrain", alpha=0.55, extent=macro_extent)
    im0 = axes[0, 0].imshow(
        macro_wall,
        cmap="inferno",
        alpha=0.80,
        vmin=0.0,
        vmax=max(0.01, float(np.percentile(macro_wall, 99.5))),
        extent=macro_extent,
    )
    axes[0, 0].plot(0.0, 0.0, marker="+", color="cyan", markersize=11, markeredgewidth=2.0)
    axes[0, 0].set_title(
        f"28 km Shackleton Sunlit Rim Wall (LOLA)\nTarget Floor (+) Lit From Wall Az {w_az:.0f}°, El {w_el:.0f}°"
    )
    axes[0, 0].set_xlabel("South Polar X (km)")
    axes[0, 0].set_ylabel("South Polar Y (km)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    # Panel 0,1: Reconstructed 2 m/px PSR floor elevation
    h_vmin, h_vmax = float(np.percentile(h_pred, 2)), float(np.percentile(h_pred, 98))
    im1 = axes[0, 1].imshow(h_pred, cmap="terrain", vmin=h_vmin, vmax=h_vmax, extent=extent)
    axes[0, 1].set_title(f"Reconstructed 2 m/px PSR Elevation (m)\n(Anchored to NASA 10 m/px LOLA)")
    axes[0, 1].set_xlabel("X (m)")
    axes[0, 1].set_ylabel("Y (m)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # Panel 0,2: Recovered sub-LOLA 3D micro-topography (h_pred - h_lola)
    dz_lim = max(1.0, float(np.percentile(np.abs(dz[8:-8, 8:-8]), 99)))
    im2 = axes[0, 2].imshow(dz, cmap="RdBu_r", vmin=-dz_lim, vmax=dz_lim, extent=extent)
    axes[0, 2].set_title(
        f"Recovered Sub-LOLA 3D Relief (Δz, m)\nRMS={m['sub_lola_relief_rms_m']:.2f} m | Mean σ_z={m['mean_uncertainty_m']:.2f} m"
    )
    axes[0, 2].set_xlabel("X (m)")
    axes[0, 2].set_ylabel("Y (m)")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    # Row 2: Held-out unseen real ShadowCam image vs LOLA-only vs LunarSFS 3D Radiosity!
    vlo, vhi = float(np.percentile(gt_test[8:-8, 8:-8], 1)), float(np.percentile(gt_test[8:-8, 8:-8], 99))

    im3 = axes[1, 0].imshow(gt_test, cmap="gray", vmin=vlo, vmax=vhi, extent=extent)
    axes[1, 0].set_title(
        f"Held-Out Real ShadowCam ({test_meta['obs_id']})\nSun Lon {test_meta['subsolar_lon_deg']:+.0f}° (100% Permanent Shadow)"
    )
    axes[1, 0].set_xlabel("X (m)")
    axes[1, 0].set_ylabel("Y (m)")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im4 = axes[1, 1].imshow(pr_lola, cmap="gray", vmin=vlo, vmax=vhi, extent=extent)
    axes[1, 1].set_title(
        f"Predicted From LOLA 10 m/px Only\nPSNR {m['lola_only_psnr_db']:.1f} dB | HF Corr r={m['lola_only_hf_r']:.2f}"
    )
    axes[1, 1].set_xlabel("X (m)")
    axes[1, 1].set_ylabel("Y (m)")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)

    im5 = axes[1, 2].imshow(pr_3d, cmap="gray", vmin=vlo, vmax=vhi, extent=extent)
    axes[1, 2].set_title(
        f"Predicted From LunarSFS 3D Radiosity\nPSNR {m['radiosity_3d_psnr_db']:.1f} dB | HF Corr r={m['radiosity_3d_hf_r']:.2f}"
    )
    axes[1, 2].set_xlabel("X (m)")
    axes[1, 2].set_ylabel("Y (m)")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
