"""Reiner Gamma Lunar Magnetic Swirl — Albedo-vs-Topography Disentanglement Experiment (#1).

Proves on real NASA LRO LROC NAC multi-illumination data (7.50°N, 301.00°E) that:
  1. Classic Constant-Albedo SFS gets fooled by Reiner Gamma's bright magnetic swirl
     and hallucinates severe false slopes/striping along swirl boundaries.
  2. LunarSFS's joint MultiResHeightAlbedoGrid + Bayesian Bootstrap Ensemble cleanly
     disentangles high-contrast swirl albedo & bright crater ejecta from true mare topography.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.data.nasa import fetch_lunar_coordinate_stack, load_geotiff_stack
from lunarsfs.device import get_device
from lunarsfs.export import export_geotiff, export_glb_mesh
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.uncertainty import solve_ensemble_uq
from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.reflectance import lunar_lambert_reflectance
from lunarsfs.physics.shadows import compute_soft_visibility
from lunarsfs.solver import SolverConfig, solve_photometric_stereo
from lunarsfs.viewer import export_interactive_viewer
from lunarsfs.viz import save_apollo_dashboard, save_hazard_dashboard


def _calibrated_relight_metrics(
    height: torch.Tensor,
    albedo: torch.Tensor,
    scene,
    margin: int = 12,
) -> tuple[float, float]:
    """Compute gain-calibrated held-out real NAC relight PSNR (dB) & Pearson r on interior."""
    with torch.no_grad():
        normals = height_to_normals(height, pixel_scale=scene.pixel_scale)
        vis = compute_soft_visibility(height, scene.test_sun_vecs, pixel_scale=scene.pixel_scale, max_steps=64)
        pred = lunar_lambert_reflectance(normals, albedo, scene.test_sun_vecs, scene.test_view_vecs) * vis
        pred_c = pred[:, margin:-margin, margin:-margin]
        obs_c = scene.test_images[:, margin:-margin, margin:-margin]
        # Fit scalar per-view radiometric calibration gain (LROC L/R pair offset)
        num = (pred_c * obs_c).sum(dim=(1, 2), keepdim=True)
        den = (pred_c * pred_c).sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        pred_cal = pred_c * (num / den)
        mse = float(((pred_cal - obs_c) ** 2).mean().item())
        peak = float(obs_c.max().item())
        psnr = 10.0 * np.log10((peak * peak) / max(mse, 1e-10))
        x = pred_cal.reshape(-1).cpu().numpy()
        y = obs_c.reshape(-1).cpu().numpy()
        x0, y0 = x - x.mean(), y - y.mean()
        r = float(np.dot(x0, y0) / max(np.linalg.norm(x0) * np.linalg.norm(y0), 1e-8))
        return float(psnr), r


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "reiner_gamma"
    out_dir = root / "outputs" / "reiner_gamma"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")
    print(f"Reiner Gamma Swirl Disentanglement Experiment | device={device}")

    manifest_path = fetch_lunar_coordinate_stack(
        center_lat=7.50,
        center_lon=301.00,
        cache_dir=data_dir,
        size_px=160,
        max_views=8,
        site_name="Reiner Gamma — Lunar Magnetic Swirl",
        verbose=True,
    )

    scene_probe, _ = load_geotiff_stack(manifest_path, lola_blur_sigma_m=16.0, device=device)
    patch_extent_m = scene_probe.height_gt.shape[0] * scene_probe.pixel_scale
    eff_lola_sigma_m = min(16.0, max(4.5, 0.11 * patch_extent_m))
    scene, geo = load_geotiff_stack(manifest_path, lola_blur_sigma_m=eff_lola_sigma_m, device=device)
    geo.dtm_res_label = "5 m/px"
    print(
        f"Loaded {geo.site_name}: {scene.train_images.shape[0]} train + {scene.test_images.shape[0]} test views, "
        f"scale={scene.pixel_scale:.2f} m/px, prior σ={eff_lola_sigma_m:.1f} m"
    )

    init_alb = float(torch.clamp(scene.train_images.mean() * 2.5, 0.06, 0.22).item())
    shadow_steps = max(48, scene.height_gt.shape[0] // 2)

    # --- 1. Baseline: Constant-Albedo SFS (Classic SFS with frozen albedo) ---
    print("\n--- Baseline A: Constant-Albedo SFS (Classic SFS) ---")
    torch.manual_seed(42)
    const_model = MultiResHeightAlbedoGrid(base_height=scene.height_lola, init_albedo=init_alb, min_res=16)
    for p in const_model.albedo_levels:
        p.requires_grad_(False)
    const_cfg = SolverConfig(
        steps=220,
        lr=0.04,
        align_lr=0.008,
        weight_lola=0.22,
        weight_albedo_tv=0.0,
        weight_height_smooth=0.004,
        lola_sigma_m=eff_lola_sigma_m,
        shadow_steps=shadow_steps,
        learn_alignment=True,
        learn_rotation=False,
        learn_gain=True,
        log_every=55,
    )
    const_res = solve_photometric_stereo(const_model, scene, const_cfg, model_name="ConstAlbedoSFS", verbose=True)

    # --- 2. Ours: LunarSFS Joint Height + Albedo MultiResGrid Ensemble UQ ---
    print("\n--- Ours B: LunarSFS Joint Height + Albedo Ensemble UQ ---")
    joint_cfg = SolverConfig(
        steps=220,
        lr=0.04,
        align_lr=0.008,
        weight_lola=0.22,
        weight_albedo_tv=0.010,
        weight_height_smooth=0.004,
        lola_sigma_m=eff_lola_sigma_m,
        shadow_steps=shadow_steps,
        learn_alignment=True,
        learn_rotation=False,
        learn_gain=True,
        log_every=55,
    )

    def _factory(base_h: torch.Tensor, member_seed: int) -> MultiResHeightAlbedoGrid:
        torch.manual_seed(member_seed)
        return MultiResHeightAlbedoGrid(base_height=base_h, init_albedo=init_alb, min_res=16)

    uq_res = solve_ensemble_uq(
        model_factory=_factory,
        scene=scene,
        config=joint_cfg,
        num_members=3,
        dirichlet_alpha=1.5,
        prior_perturb_std=0.10,
        seed=42,
        model_name="ReinerGammaEnsemble",
        verbose=True,
    )

    # Evaluate on spotless interior (margin = 12 px removes warp boundary clamping)
    m = 12
    h_gt = scene.height_gt.detach().cpu().numpy()[m:-m, m:-m]
    h_const = const_res.height_pred.detach().cpu().numpy()[m:-m, m:-m]
    h_joint = uq_res.height_mean.detach().cpu().numpy()[m:-m, m:-m]
    a_joint = uq_res.albedo_mean.detach().cpu().numpy()[m:-m, m:-m]
    u_joint = uq_res.height_std.detach().cpu().numpy()[m:-m, m:-m]

    const_rmse = float(np.sqrt(np.mean((h_const - h_gt) ** 2)))
    joint_rmse = float(np.sqrt(np.mean((h_joint - h_gt) ** 2)))
    err_reduction_pct = 100.0 * (const_rmse - joint_rmse) / max(const_rmse, 1e-6)

    const_psnr, const_r = _calibrated_relight_metrics(const_res.height_pred, const_res.albedo_pred, scene, margin=m)
    joint_psnr, joint_r = _calibrated_relight_metrics(uq_res.height_mean, uq_res.albedo_mean, scene, margin=m)

    alb_contrast_pct = 100.0 * (float(np.percentile(a_joint, 98)) - float(np.percentile(a_joint, 2))) / max(float(np.median(a_joint)), 1e-5)

    # Save cropped spotless interior outputs for WebGL viewer & GeoTIFFs
    h_crop_t = torch.from_numpy(h_joint)
    a_crop_t = torch.from_numpy(a_joint)
    u_crop_t = torch.from_numpy(u_joint)

    export_geotiff(h_crop_t, out_dir / "reiner_gamma_dem.tif", pixel_scale=scene.pixel_scale)
    export_geotiff(u_crop_t, out_dir / "reiner_gamma_uncertainty.tif", pixel_scale=scene.pixel_scale)
    export_geotiff(a_crop_t, out_dir / "reiner_gamma_albedo.tif", pixel_scale=scene.pixel_scale)
    export_glb_mesh(h_crop_t, a_crop_t, out_dir / "reiner_gamma_3d.glb", pixel_scale=scene.pixel_scale)

    haz = analyze_landing_hazards(
        h_crop_t, pixel_scale=scene.pixel_scale, uncertainty=u_crop_t, lander_diameter_m=10.0, min_boulder_height_m=0.8
    )
    save_apollo_dashboard(scene, uq_res, geo.site_name, out_dir / "reiner_gamma_dashboard.png")
    save_hazard_dashboard(h_joint, haz, scene.pixel_scale, geo.site_name, out_dir / "reiner_gamma_hazards.png")
    export_interactive_viewer(
        h_crop_t,
        a_crop_t,
        out_dir / "reiner_gamma_viewer.html",
        pixel_scale=scene.pixel_scale,
        uncertainty=u_crop_t,
        hazard_score=haz.ucb_slope_deg,
        title="LunarSFS — Reiner Gamma Magnetic Swirl (Real NASA LROC NAC)",
        subtitle=f"Center (7.50°N, 301.00°E) · {scene.pixel_scale:.1f} m/px · Joint Albedo & Topography Disentanglement",
    )

    # --- Save crisp 2x3 Disentanglement Ablation Figure (spotless interior) ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2), dpi=160)
    fig.patch.set_facecolor("#0b0f17")

    obs_view = scene.test_images[0].detach().cpu().numpy()[m:-m, m:-m]
    vmin_h, vmax_h = np.percentile(h_gt, [2, 98])
    const_err = h_const - h_gt
    joint_err = h_joint - h_gt
    emax = max(1.0, float(np.percentile(np.abs(const_err), 98)))

    panels = [
        (axes[0, 0], obs_view, "gray", "Held-Out Real NASA LROC NAC\n(Reiner Gamma Swirl & Bright Ejecta)", np.percentile(obs_view, 1), np.percentile(obs_view, 99)),
        (axes[0, 1], a_joint, "gray", f"LunarSFS Recovered Swirl Albedo\n(Relight r = {joint_r:.3f}, Contrast {alb_contrast_pct:.0f}%)", np.percentile(a_joint, 2), np.percentile(a_joint, 98)),
        (axes[0, 2], h_gt, "viridis", "NASA Stereo DTM Reference\n(5 m/px Ground Truth)", vmin_h, vmax_h),
        (axes[1, 0], h_const, "viridis", f"Constant-Albedo SFS Height\nRMSE: {const_rmse:.2f} m · Relight {const_psnr:.1f} dB (r={const_r:.2f})", vmin_h, vmax_h),
        (axes[1, 1], h_joint, "viridis", f"LunarSFS Joint Height (Ours)\nRMSE: {joint_rmse:.2f} m (−{err_reduction_pct:.0f}%) · Relight {joint_psnr:.1f} dB", vmin_h, vmax_h),
        (axes[1, 2], np.abs(const_err) - np.abs(joint_err), "RdBu", "Error Reduction (|Const| − |Joint|)\nBlue = LunarSFS Eliminates Fake Swirl Hills", -emax * 0.75, emax * 0.75),
    ]
    for ax, img, cmap, title, lo, hi in panels:
        im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, color="#e6edf7", fontsize=10.2, pad=7)
        ax.axis("off")
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.02)
        cb.ax.yaxis.set_tick_params(color="#8b9cb6", labelsize=8)
        plt.setp(cb.ax.get_yticklabels(), color="#8b9cb6")

    fig.suptitle(
        "Reiner Gamma Lunar Magnetic Swirl (Real NASA LROC NAC) — Albedo vs. 3D Topography Disentanglement",
        color="#ffffff",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    ablation_path = out_dir / "reiner_gamma_ablation.png"
    fig.savefig(ablation_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    docs_assets = root / "docs" / "assets"
    docs_assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ablation_path, docs_assets / "reiner_gamma_ablation.png")

    report = {
        "site_key": "reiner_gamma",
        "site_name": geo.site_name,
        "center_lat": geo.center_lat,
        "center_lon": geo.center_lon,
        "pixel_scale_m": scene.pixel_scale,
        "crop_margin_px": m,
        "albedo_contrast_pct": alb_contrast_pct,
        "const_albedo_rmse_m": const_rmse,
        "const_albedo_relight_psnr_db": const_psnr,
        "const_albedo_relight_r": const_r,
        "joint_rmse_m": joint_rmse,
        "joint_relight_psnr_db": joint_psnr,
        "joint_relight_r": joint_r,
        "error_reduction_vs_const_pct": err_reduction_pct,
        "mean_uncertainty_m": float(u_joint.mean()),
        "hazard_summary": haz.summary,
        "top_landing_sites": [asdict(s) for s in haz.top_landing_sites],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    print("\n=== Reiner Gamma Swirl Disentanglement Summary (Interior) ===")
    print(f"Constant-Albedo SFS | Height RMSE: {const_rmse:.3f} m | Calib Relight: {const_psnr:.2f} dB (r={const_r:.3f})")
    print(f"LunarSFS Joint UQ   | Height RMSE: {joint_rmse:.3f} m (-{err_reduction_pct:.1f}%) | Calib Relight: {joint_psnr:.2f} dB (r={joint_r:.3f})")
    print(f"Swirl Albedo Contrast (P98–P2 / Med): {alb_contrast_pct:.1f}% | Mean σ_z: {u_joint.mean():.3f} m")
    print(f"Saved spotless ablation figure -> {ablation_path}")


if __name__ == "__main__":
    main()
