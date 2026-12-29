"""Command-line interface for LunarSFS (Milestones 1–4 + PSR Radiosity & Artemis Hazards)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.api import reconstruct_coordinates
from lunarsfs.data.nasa import (
    LUNAR_SITE_CATALOG,
    fetch_nasa_site_stack,
    load_geotiff_stack,
)
from lunarsfs.data.shadowcam import fetch_shackleton_shadowcam_stack, load_shadowcam_psr_stack
from lunarsfs.data.synthetic import generate_synthetic_lunar_scene
from lunarsfs.device import get_device
from lunarsfs.export import export_geotiff, export_glb_mesh
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.inr import FourierINR
from lunarsfs.models.uncertainty import solve_ensemble_uq
from lunarsfs.psr import solve_psr_benchmark
from lunarsfs.shadowcam_psr import solve_real_shadowcam_psr
from lunarsfs.solver import SolverConfig, solve_photometric_stereo
from lunarsfs.viewer import export_interactive_viewer
from lunarsfs.viz import (
    save_apollo_dashboard,
    save_diagnostic_dashboard,
    save_hazard_dashboard,
    save_model_comparison,
    save_psr_dashboard,
    save_real_shadowcam_dashboard,
    save_robust_ablation_dashboard,
    save_uq_calibration_plot,
)


def _run_demo(args: argparse.Namespace) -> None:
    device = get_device(args.device)
    print(f"LunarSFS Demo | device={device} | size={args.size}x{args.size} ({args.pixel_scale} m/px)")

    scene = generate_synthetic_lunar_scene(
        size=args.size,
        pixel_scale=args.pixel_scale,
        seed=args.seed,
        noise_std=args.noise_std,
        device=device,
    )
    print(
        f"Generated synthetic lunar scene: {len(scene.train_sun_az_el)} train views, "
        f"{len(scene.test_sun_az_el)} held-out relighting views."
    )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    models_to_run = ["grid", "inr"] if args.model == "both" else [args.model]

    for kind in models_to_run:
        if kind == "grid":
            model = MultiResHeightAlbedoGrid(base_height=scene.height_lola, init_albedo=0.12)
            cfg = SolverConfig(
                steps=args.steps,
                lr=0.04,
                shadow_steps=max(40, args.size // 2),
                log_every=max(1, args.steps // 5),
            )
            name = "MultiResGrid"
        elif kind == "inr":
            model = FourierINR(
                base_height=scene.height_lola,
                init_albedo=0.12,
                num_frequencies=96,
                max_freq_scale=18.0,
                hidden_dim=128,
                num_layers=4,
            )
            cfg = SolverConfig(
                steps=args.steps,
                lr=4e-3,
                shadow_steps=max(40, args.size // 2),
                log_every=max(1, args.steps // 5),
            )
            name = "FourierINR"
        else:
            raise ValueError(f"Unknown model choice: {kind!r}")

        print(f"\n--- Training {name} ---")
        res = solve_photometric_stereo(model, scene, cfg, model_name=name, verbose=True)
        results.append(res)

        dash_path = save_diagnostic_dashboard(scene, res, out_dir / f"{kind}_dashboard.png")
        print(f"Saved dashboard -> {dash_path}")

    if len(results) > 0:
        comp_path = save_model_comparison(scene, results, out_dir / "comparison.png")
        print(f"\nSaved comparison plot -> {comp_path}")

    print("\n=== Quantitative Summary ===")
    header = (
        f"{'Model':<14} | {'Height RMSE':>11} | {'vs LOLA':>8} | "
        f"{'Boulder RMSE':>12} | {'Normal MAE':>10} | {'Albedo RMSE':>11} | "
        f"{'Relight PSNR':>12} | {'Time':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        m = r.metrics
        print(
            f"{r.model_name:<14} | {m['height_rmse_m']:>9.3f} m | "
            f"{m['height_improvement_pct']:>6.1f}% | {m['boulder_rmse_m']:>10.3f} m | "
            f"{m['normal_mae_deg']:>8.2f}° | {m['albedo_rmse']:>11.4f} | "
            f"{m['relight_psnr_db']:>9.2f} dB | {r.elapsed_sec:>5.1f}s"
        )


def _run_robust(args: argparse.Namespace) -> None:
    """Milestone 2: Self-calibrating alignment + radiometric drift + Bayesian Bootstrap UQ."""
    device = get_device(args.device)
    print(
        f"LunarSFS Milestone 2 (Robust & UQ) | device={device} | "
        f"size={args.size}x{args.size} ({args.pixel_scale} m/px)"
    )
    print(
        f"Simulated degradations: shift=±{args.max_shift_px} px, rot=±{args.max_rot_deg}°, "
        f"gain_drift=±{args.gain_jitter * 100:.0f}%, noise={args.noise_std}, "
        f"outliers={args.outlier_frac * 100:.2f}%"
    )

    scene = generate_synthetic_lunar_scene(
        size=args.size,
        pixel_scale=args.pixel_scale,
        seed=args.seed,
        noise_std=args.noise_std,
        max_shift_px=args.max_shift_px,
        max_rot_deg=args.max_rot_deg,
        gain_jitter=args.gain_jitter,
        outlier_frac=args.outlier_frac,
        device=device,
    )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    shadow_steps = max(40, args.size // 2)

    print("\n=== Step 1: Naive SFS Baseline (No Alignment / Calibration) ===")
    naive_model = MultiResHeightAlbedoGrid(base_height=scene.height_lola, init_albedo=0.12)
    naive_cfg = SolverConfig(
        steps=args.steps,
        lr=0.04,
        shadow_steps=shadow_steps,
        learn_alignment=False,
        log_every=max(1, args.steps // 4),
    )
    naive_res = solve_photometric_stereo(
        naive_model, scene, naive_cfg, model_name="NaiveGrid", verbose=True
    )

    print(f"\n=== Step 2: Self-Calibrating Ensemble UQ ({args.ensemble_size} members) ===")
    robust_cfg = SolverConfig(
        steps=args.steps,
        lr=0.04,
        align_lr=0.05,
        shadow_steps=shadow_steps,
        learn_alignment=True,
        learn_rotation=args.max_rot_deg > 0.0,
        learn_gain=args.gain_jitter > 0.0,
        log_every=max(1, args.steps // 3),
    )

    def _factory(base_h: torch.Tensor, member_seed: int) -> MultiResHeightAlbedoGrid:
        torch.manual_seed(member_seed)
        return MultiResHeightAlbedoGrid(base_height=base_h, init_albedo=0.12)

    uq_res = solve_ensemble_uq(
        model_factory=_factory,
        scene=scene,
        config=robust_cfg,
        num_members=args.ensemble_size,
        dirichlet_alpha=1.2,
        prior_perturb_std=0.12,
        seed=args.seed + 50,
        model_name="RobustEnsemble",
        verbose=True,
    )

    ablation_path = save_robust_ablation_dashboard(
        scene, naive_res, uq_res, out_dir / "robust_ablation.png"
    )
    cal_path = save_uq_calibration_plot(
        scene, naive_res, uq_res, out_dir / "uq_calibration.png"
    )

    # Also run Artemis landing hazard analyzer & export interactive WebGL viewer + .glb mesh!
    haz = analyze_landing_hazards(
        uq_res.height_mean, pixel_scale=scene.pixel_scale, uncertainty=uq_res.height_std
    )
    haz_path = save_hazard_dashboard(
        uq_res.height_mean.cpu().numpy(), haz, scene.pixel_scale, "Synthetic Crater & Boulder Field", out_dir / "artemis_hazards.png"
    )
    glb_path = export_glb_mesh(
        uq_res.height_mean, uq_res.albedo_mean, out_dir / "terrain.glb", pixel_scale=scene.pixel_scale
    )
    viewer_path = export_interactive_viewer(
        uq_res.height_mean,
        uq_res.albedo_mean,
        out_dir / "viewer.html",
        pixel_scale=scene.pixel_scale,
        uncertainty=uq_res.height_std,
        hazard_score=haz.ucb_slope_deg,
        title="LunarSFS — Synthetic Lunar Crater & Boulder Field",
    )

    print(f"\nSaved ablation dashboard -> {ablation_path}")
    print(f"Saved UQ calibration plot -> {cal_path}")
    print(f"Saved Artemis hazard analysis -> {haz_path}")
    print(f"Exported 3D glTF mesh -> {glb_path}")
    print(f"Exported interactive WebGL viewer -> {viewer_path}")

    mn = naive_res.metrics
    mu = uq_res.metrics
    print("\n=== Milestone 2 Quantitative Ablation ===")
    header = (
        f"{'Method':<22} | {'Height RMSE':>11} | {'Boulder RMSE':>12} | "
        f"{'Normal MAE':>10} | {'Shift Err':>9} | {'Gain RMSE':>9} | {'Relight PSNR':>12}"
    )
    print(header)
    print("-" * len(header))
    print(
        f"{'Naive SFS (unaligned)':<22} | {mn['height_rmse_m']:>9.3f} m | "
        f"{mn['boulder_rmse_m']:>10.3f} m | {mn['normal_mae_deg']:>8.2f}° | "
        f"{mn['final_shift_rmse_px']:>6.2f} px | {mn['final_gain_rmse']:>9.4f} | "
        f"{mn['relight_psnr_db']:>9.2f} dB"
    )
    print(
        f"{'Self-Calib Ensemble':<22} | {mu['height_rmse_m']:>9.3f} m | "
        f"{mu['boulder_rmse_m']:>10.3f} m | {mu['normal_mae_deg']:>8.2f}° | "
        f"{mu['final_shift_rmse_px']:>6.2f} px | {mu['final_gain_rmse']:>9.4f} | "
        f"{mu['relight_psnr_db']:>9.2f} dB"
    )


def _run_sites(_args: argparse.Namespace) -> None:
    """List verified real NASA PDS multi-illumination lunar sites built into LunarSFS."""
    print("Built-in Real NASA PDS Lunar Sites (LRO LROC NAC_PHO + Stereo DTM):\n")
    print(f"{'Site Key':<15} | {'Coordinates':<20} | {'Stereo DTM':<10} | Description")
    print("-" * 100)
    for spec in LUNAR_SITE_CATALOG.values():
        dtm_str = spec.dtm_res_label if spec.dtm_rel_path else "LOLA-only"
        coords = f"{spec.lat_deg:+7.3f}°, {spec.lon_deg:7.3f}°E"
        print(f"{spec.key:<15} | {coords:<20} | {dtm_str:<10} | {spec.title} — {spec.description}")
    print("\nRun any site with:  lunarsfs site apollo11   (or apollo17, apollo16, reiner_gamma, ...)")


def _run_nasa_site(args: argparse.Namespace) -> None:
    """Milestones 3 & 4: Real NASA LROC NAC reconstruction + GeoTIFF/.glb/WebGL + Artemis Hazards."""
    device = get_device(args.device)
    site_key = getattr(args, "site_key", "apollo17")
    data_dir = args.data_dir or f"data/{site_key}"
    out_dir_str = args.output or f"outputs/{site_key}"
    print(f"LunarSFS Real NASA Reconstruction [{site_key}] | device={device}")

    manifest_path = fetch_nasa_site_stack(
        site_key=site_key,
        cache_dir=data_dir,
        center_lat=args.lat,
        center_lon=args.lon,
        size_px=args.size,
        max_views=args.max_views,
        verbose=True,
    )
    # Scale LOLA blur sigma sensibly to patch physical extent (avoids over-blurring 40cm/px patches)
    scene_probe, _ = load_geotiff_stack(manifest_path, lola_blur_sigma_m=args.lola_blur_m, device=device)
    patch_extent_m = scene_probe.height_gt.shape[0] * scene_probe.pixel_scale
    eff_lola_sigma_m = min(args.lola_blur_m, max(4.5, 0.11 * patch_extent_m))
    scene, geo = load_geotiff_stack(
        manifest_path,
        lola_blur_sigma_m=eff_lola_sigma_m,
        device=device,
    )
    print(
        f"Loaded {geo.site_name}: {scene.train_images.shape[0]} train NAC views, "
        f"{scene.test_images.shape[0]} held-out real NAC test views, "
        f"pixel_scale={scene.pixel_scale:.2f} m/px (prior σ={eff_lola_sigma_m:.1f} m)."
    )

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    shadow_steps = max(48, scene.height_gt.shape[0] // 2)

    cfg = SolverConfig(
        steps=args.steps,
        lr=0.045,
        align_lr=0.035,
        weight_lola=0.25,
        weight_albedo_tv=0.015,
        weight_height_smooth=0.004,
        lola_sigma_m=eff_lola_sigma_m,
        shadow_steps=shadow_steps,
        learn_alignment=True,
        learn_rotation=False,
        learn_gain=True,
        log_every=max(1, args.steps // 4),
    )

    init_alb = float(torch.clamp(scene.train_images.mean() * 2.5, 0.06, 0.18).item())

    def _factory(base_h: torch.Tensor, member_seed: int) -> MultiResHeightAlbedoGrid:
        torch.manual_seed(member_seed)
        return MultiResHeightAlbedoGrid(base_height=base_h, init_albedo=init_alb, min_res=16)

    uq_res = solve_ensemble_uq(
        model_factory=_factory,
        scene=scene,
        config=cfg,
        num_members=args.ensemble_size,
        dirichlet_alpha=1.5,
        prior_perturb_std=0.12,
        seed=args.seed,
        model_name=f"{site_key}Ensemble",
        verbose=True,
    )

    # Milestone 4 exports: GeoTIFFs, binary glTF 2.0 (.glb), interactive WebGL viewer, Artemis hazards
    dem_tif = export_geotiff(uq_res.height_mean, out_dir / f"{site_key}_dem.tif", geo=geo, pixel_scale=scene.pixel_scale)
    unc_tif = export_geotiff(uq_res.height_std, out_dir / f"{site_key}_uncertainty.tif", geo=geo, pixel_scale=scene.pixel_scale)
    alb_tif = export_geotiff(uq_res.albedo_mean, out_dir / f"{site_key}_albedo.tif", geo=geo, pixel_scale=scene.pixel_scale)
    glb_path = export_glb_mesh(
        uq_res.height_mean,
        uq_res.albedo_mean,
        out_dir / f"{site_key}_3d.glb",
        pixel_scale=scene.pixel_scale,
        vertical_exaggeration=1.5,
    )
    haz = analyze_landing_hazards(
        uq_res.height_mean,
        pixel_scale=scene.pixel_scale,
        uncertainty=uq_res.height_std,
        lander_diameter_m=10.0,
        min_boulder_height_m=0.8,
    )
    dash_path = save_apollo_dashboard(scene, uq_res, geo.site_name, out_dir / f"{site_key}_dashboard.png")
    haz_path = save_hazard_dashboard(
        uq_res.height_mean.cpu().numpy(), haz, scene.pixel_scale, geo.site_name, out_dir / f"{site_key}_hazards.png"
    )
    viewer_path = export_interactive_viewer(
        uq_res.height_mean,
        uq_res.albedo_mean,
        out_dir / f"{site_key}_viewer.html",
        pixel_scale=scene.pixel_scale,
        uncertainty=uq_res.height_std,
        hazard_score=haz.ucb_slope_deg,
        title=f"LunarSFS — {geo.site_name} (Real NASA LROC NAC)",
        subtitle=f"Center ({geo.center_lat:.4f}°N, {geo.center_lon:.4f}°E) · {scene.pixel_scale:.1f} m/px Real Spacecraft Data",
    )

    report = {
        "site_key": site_key,
        "site_name": geo.site_name,
        "center_lat": geo.center_lat,
        "center_lon": geo.center_lon,
        "pixel_scale_m": scene.pixel_scale,
        "metrics": uq_res.metrics,
        "hazard_summary": haz.summary,
        "top_landing_sites": [asdict(s) for s in haz.top_landing_sites],
        "top_boulders": [asdict(b) for b in haz.boulders[:20]],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    m = uq_res.metrics
    print(f"\n=== Real NASA {geo.site_name} Validation Summary ===")
    print(f"Coarse LOLA-Scale Prior RMSE vs NASA Stereo DTM : {m['lola_baseline_rmse_m']:.3f} m")
    print(f"LunarSFS Ensemble RMSE vs Stereo DTM            : {m['height_rmse_m']:.3f} m (-{m['height_improvement_pct']:.1f}%)")
    print(f"Relative Relief RMSE (piston-removed)           : {m['height_rel_rmse_m']:.3f} m")
    print(f"Held-Out Real LROC NAC Relighting PSNR          : {m['relight_psnr_db']:.2f} dB")
    print(f"Mean Elevation Uncertainty σ_z                  : {m['uq_mean_std_m']:.3f} m")
    print(f"Safe Landing Area (<10° slope, <0.45m rock)     : {haz.summary['safe_landing_area_pct']:.1f}%")
    print(f"3D Boulders / Mounds Cataloged                  : {int(haz.summary['num_boulders_detected'])}")
    print(f"\nOutputs saved to {out_dir}:")
    print(f"  - Dashboard : {dash_path}")
    print(f"  - Hazards   : {haz_path}")
    print(f"  - Viewer    : {viewer_path}")
    print(f"  - 3D Mesh   : {glb_path}")
    print(f"  - GeoTIFFs  : {dem_tif}, {unc_tif}, {alb_tif}")


def _run_psr_demo(args: argparse.Namespace) -> None:
    """Research Extension: Differentiable 1-bounce radiosity SFS inside a polar PSR."""
    device = get_device(args.device)
    print(f"LunarSFS Polar PSR 1-Bounce Radiosity Experiment | device={device}")

    res = solve_psr_benchmark(
        size=args.size, steps=args.steps, seed=args.seed, device=device, verbose=True
    )
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    dash_path = save_psr_dashboard(res, out_dir / "psr_radiosity_dashboard.png")
    glb_path = export_glb_mesh(
        res.height_radiosity, res.albedo_radiosity, out_dir / "psr_crater_3d.glb", pixel_scale=res.scene.pixel_scale
    )
    viewer_path = export_interactive_viewer(
        res.height_radiosity,
        res.albedo_radiosity,
        out_dir / "psr_viewer.html",
        pixel_scale=res.scene.pixel_scale,
        title="LunarSFS — Polar PSR Crater Reconstructed from Secondary Bounce Light",
        subtitle="Hidden floor boulders & micro-crater recovered via Differentiable 1-Bounce Radiosity",
    )

    m = res.metrics
    print("\n=== Polar PSR Reconstruction Summary (Inside 100% Shadowed Floor) ===")
    print(f"PSR Area Fraction                : {m['psr_area_pct']:.1f}%")
    print(f"Coarse LOLA Prior PSR RMSE       : {m['lola_psr_rmse_m']:.3f} m")
    print(f"Direct-Only SFS PSR RMSE (blind) : {m['direct_psr_rmse_m']:.3f} m")
    print(f"1-Bounce Radiosity SFS PSR RMSE  : {m['radiosity_psr_rmse_m']:.3f} m (-{m['psr_improvement_vs_direct_pct']:.1f}% vs direct)")
    print(f"Relative Micro-Relief RMSE       : {m['direct_psr_rel_rmse_m']:.3f} m → {m['radiosity_psr_rel_rmse_m']:.3f} m")
    print(f"Saved PSR dashboard -> {dash_path}")
    print(f"Saved PSR 3D mesh   -> {glb_path}")
    print(f"Saved PSR viewer    -> {viewer_path}")


def _run_shadowcam(args: argparse.Namespace) -> None:
    """Path B: Real NASA ShadowCam Polar PSR 3D Reconstruction (Shackleton Crater Floor)."""
    device = get_device(args.device)
    print(f"LunarSFS Real NASA ShadowCam PSR Reconstruction | device={device}")

    manifest_path = fetch_shackleton_shadowcam_stack(
        cache_dir=args.data_dir,
        center_lat=args.lat,
        center_lon=args.lon,
        size_px=args.size,
        pixel_scale=args.pixel_scale,
        max_views=args.max_views,
        verbose=True,
    )
    data = load_shadowcam_psr_stack(manifest_path, device=device)
    print(
        f"Loaded {data.site_name}: {data.train_images.shape[0]} train ShadowCam views, "
        f"{data.test_images.shape[0]} held-out opposite-azimuth test views ({data.pixel_scale:.1f} m/px)."
    )

    res = solve_real_shadowcam_psr(
        data, steps=args.steps, ensemble_size=args.ensemble_size, seed=args.seed, verbose=True
    )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    dem_tif = export_geotiff(res.height_mean, out_dir / "shackleton_psr_dem.tif", geo=data.geo, pixel_scale=data.pixel_scale)
    unc_tif = export_geotiff(res.height_std, out_dir / "shackleton_psr_uncertainty.tif", geo=data.geo, pixel_scale=data.pixel_scale)
    alb_tif = export_geotiff(res.albedo_mean, out_dir / "shackleton_psr_albedo.tif", geo=data.geo, pixel_scale=data.pixel_scale)
    glb_path = export_glb_mesh(
        res.height_mean, res.albedo_mean, out_dir / "shackleton_psr_3d.glb", pixel_scale=data.pixel_scale, vertical_exaggeration=1.5
    )
    haz = analyze_landing_hazards(
        res.height_mean, pixel_scale=data.pixel_scale, uncertainty=res.height_std, lander_diameter_m=12.0, min_boulder_height_m=1.2
    )
    dash_path = save_real_shadowcam_dashboard(data, res, out_dir / "shadowcam_psr_dashboard.png")
    haz_path = save_hazard_dashboard(
        res.height_mean.cpu().numpy(), haz, data.pixel_scale, data.site_name, out_dir / "shackleton_psr_hazards.png"
    )
    viewer_path = export_interactive_viewer(
        res.height_mean,
        res.albedo_mean,
        out_dir / "shackleton_psr_viewer.html",
        pixel_scale=data.pixel_scale,
        uncertainty=res.height_std,
        hazard_score=haz.ucb_slope_deg,
        title="LunarSFS — Shackleton Crater PSR Floor (Real NASA ShadowCam)",
        subtitle="2.0 m/px 3D Topography Reconstructed Inside 100% Permanent Shadow via Crater-Wall Bounce Radiosity",
    )
    (out_dir / "report.json").write_text(
        json.dumps({"site_name": data.site_name, "metrics": res.metrics, "hazard_summary": haz.summary}, indent=2)
    )

    m = res.metrics
    print("\n=== Real NASA ShadowCam Shackleton PSR — 3-Way Held-Out Validation ===")
    print(f"Permanent Shadow Fraction        : {m['psr_area_pct']:.1f}% (official NASA LPSR)")
    print(f"Recovered Sub-LOLA Relief RMS    : {m['sub_lola_relief_rms_m']:.2f} m (max {m['sub_lola_relief_max_m']:.2f} m)")
    print(f"Mean Inter-Orbit Shift Corrected : {m['mean_recovered_shift_px']:.2f} px")
    print(f"Mean Elevation Uncertainty σ_z   : {m['mean_uncertainty_m']:.2f} m")
    print("-" * 74)
    print(f"{'Model (Held-Out Unseen ShadowCam Views)':<40} | {'PSNR':>8} | {'Corr r':>7} | {'HF Corr r':>9}")
    print("-" * 74)
    print(f"{'1. NASA LOLA 10 m/px Only':<40} | {m['lola_only_psnr_db']:>5.2f} dB | {m['lola_only_pearson_r']:>7.3f} | {m['lola_only_hf_r']:>9.3f}")
    print(f"{'2. LOLA 10 m/px + Learned 2D Albedo Only':<40} | {m['albedo_only_psnr_db']:>5.2f} dB | {m['albedo_only_pearson_r']:>7.3f} | {m['albedo_only_hf_r']:>9.3f}")
    print(f"{'3. LunarSFS 1-Bounce Radiosity 3D (Ours)':<40} | {m['radiosity_3d_psnr_db']:>5.2f} dB | {m['radiosity_3d_pearson_r']:>7.3f} | {m['radiosity_3d_hf_r']:>9.3f}")
    print(f"\nOutputs saved to {out_dir}: {dash_path}, {haz_path}, {viewer_path}, {glb_path}, {dem_tif}")


def _run_reconstruct(args: argparse.Namespace) -> None:
    """Any-coordinate real NASA lunar 3D reconstruction CLI (`lunarsfs reconstruct`)."""
    bundle = reconstruct_coordinates(
        lat=args.lat,
        lon=args.lon,
        mode=args.mode,
        planet=args.planet,
        name=args.name,
        size=args.size,
        pixel_scale=args.pixel_scale,
        max_views=args.max_views,
        lola_blur_m=args.lola_blur_m,
        steps=args.steps,
        ensemble_size=args.ensemble_size,
        snap_nearest=args.snap_nearest,
        fast_neural=args.fast,
        instant_neural=args.instant,
        neural_checkpoint=args.neural_ckpt,
        global_span_km=args.span_km,
        multiview_global=not args.single_view,
        query_ode=not args.no_ode,
        data_dir=args.data_dir,
        output_dir=args.output,
        seed=args.seed,
        device=args.device,
        verbose=True,
    )
    m = bundle.metrics
    print(f"\n=== LunarSFS Any-Coordinate Reconstruction Summary ({bundle.mode.upper()}) ===")
    print(f"Site         : {bundle.site_name} ({bundle.center_lat:+.4f}°, {bundle.center_lon:.4f}°E)")
    print(f"Resolution   : {bundle.pixel_scale_m:.2f} m/px")
    if bundle.mode == "shadowcam":
        print(f"PSR Fraction : {m['psr_area_pct']:.1f}% (official NASA LPSR)")
        print(f"Unseen HF r  : {m['lola_only_hf_r']:.3f} (LOLA) -> {m['radiosity_3d_hf_r']:.3f} (3D Radiosity)")
        print(f"Mean σ_z     : {m['mean_uncertainty_m']:.2f} m")
    elif bundle.mode == "global":
        k_v = int(m.get("num_views", 1))
        d_az = m.get("az_spread_deg", 0.0)
        alb_lbl = "Clementine 750nm Albedo" if getattr(args, "planet", "moon") == "moon" else "Global Color Albedo Anchor"
        alb_s = f" + {alb_lbl}" if m.get("has_albedo_anchor", 0.0) > 0.5 else ""
        print(f"Views        : {k_v} spacecraft view(s) (Δaz {d_az:.0f}°{alb_s}) | PSNR {m.get('primary_psnr_db', 0.0):.2f} dB")
        print(f"Sub-DEM RMS  : {m['sub_lola_rms_m']:.2f} m | Time: {m['elapsed_sec']:.2f} s (neural {m['neural_time_ms']:.0f} ms)")
        print(f"Peak Temp    : {m['temp_max_mean_k']:.1f} K | Earth DTE: {m['dte_mean_pct']:.0f}%")
    else:
        print(f"Relight PSNR : {m['relight_psnr_db']:.2f} dB (held-out real LROC NAC)")
        print(f"Mean σ_z     : {m['uq_mean_std_m']:.3f} m")
    print(f"Safe Landing : {bundle.hazard_summary['safe_landing_area_pct']:.1f}% (<10° slope, <0.45 m rock)")
    print(f"\nOutputs saved to {bundle.output_dir}:")
    print(f"  - 3D Viewer : {bundle.viewer_html}")
    print(f"  - 3D Mesh   : {bundle.glb_mesh}")
    print(f"  - GeoTIFFs  : {bundle.dem_tif}, {bundle.uncertainty_tif}, {bundle.albedo_tif}")
    print(f"  - Reports   : {bundle.dashboard_png}, {bundle.hazards_png}, {bundle.report_json}")


def _run_ode_probe(args: argparse.Namespace) -> None:
    """Query live NASA PDS Orbital Data Explorer (ODE) coverage for any Moon, Mercury, or Mars coordinate."""
    planet_l = args.planet.strip().lower()
    if planet_l != "moon":
        from lunarsfs.data.ode import query_ode_planetary_coverage

        cov_d = query_ode_planetary_coverage(planet_l, args.lat, args.lon, radius_deg=args.radius_deg)
        print(f"\n=== NASA PDS ODE Archive Coverage ({planet_l.upper()} {args.lat:+.4f}°, {args.lon % 360:.4f}°E) ===")
        print(f"Summary      : {cov_d.get('summary')}")
        if cov_d.get("counts"):
            print(f"Counts       : {cov_d['counts']}")
        return

    from lunarsfs.data.ode import query_ode_lunar_coverage

    cov = query_ode_lunar_coverage(
        lat_deg=args.lat,
        lon_deg=args.lon,
        radius_deg=args.radius_deg,
        max_nac=args.max_nac,
    )
    print(f"\n=== NASA PDS ODE Archive Coverage ({cov.lat_deg:+.4f}°, {cov.lon_deg:.4f}°E, ±{cov.radius_deg:.3f}°) ===")
    print(f"Summary      : {cov.summary_line()}")
    if cov.nac_incidence_range_deg:
        lo, hi = cov.nac_incidence_range_deg
        print(f"Sun Geometry : Incidence {lo:.1f}°–{hi:.1f}° | Azimuth spread Δaz = {cov.nac_az_spread_deg:.1f}°")
    if cov.sdppho_folders:
        print(f"SDPPHO Stacks: {', '.join(cov.sdppho_folders)}")
    if cov.aspdtm_urls:
        print(f"Stereo DTMs  : {cov.aspdtm_count} NASA ASPDTM product(s)")
        for u in cov.aspdtm_urls[:3]:
            print(f"  - {u}")
    if cov.nac_products:
        print(f"\nTop overlapping calibrated sub-meter LROC NAC frames ({len(cov.nac_products)}):")
        for p in cov.nac_products[:8]:
            az_s = f"az={p.sun_az_deg:5.1f}°" if p.sun_az_deg is not None else "az=  n/a"
            inc_s = f"inc={p.incidence_deg:4.1f}°" if p.incidence_deg is not None else "inc= n/a"
            em_s = f"em={p.emission_deg:4.1f}°" if p.emission_deg is not None else "em= n/a"
            print(f"  • {p.product_id:<16s} {p.resolution_m:5.2f} m/px  {inc_s}  {em_s}  {az_s}  {p.observation_utc[:19]}")


def _run_atlas(args: argparse.Namespace) -> None:
    """Phase B: Resumable Artemis III South Pole Atlas CLI (`lunarsfs atlas`)."""
    from lunarsfs.atlas import (
        ARTEMIS3_REGIONS,
        export_atlas_for_web,
        load_or_init_manifest,
        run_atlas_build,
        run_deep_mosaic_atlas,
    )

    if args.atlas_action == "list":
        print(f"Official NASA Artemis III Candidate Landing Regions ({len(ARTEMIS3_REGIONS)}):")
        for r in ARTEMIS3_REGIONS:
            sl = "[2024 Shortlist]" if r.shortlist_2024 else "[2022 Candidate]"
            print(f"  - {r.region_id:<22s} {r.title:<26s} ({r.lat_deg:+.2f}°, {r.lon_deg:6.2f}°E) {sl}")
        return

    atlas_dir = Path(args.atlas_dir)
    if args.atlas_action == "status":
        man = load_or_init_manifest(atlas_dir)
        tiles = man.get("tiles", [])
        n_done = sum(1 for t in tiles if t.get("status") == "done")
        n_fail = sum(1 for t in tiles if t.get("status") == "failed")
        print(f"Artemis III Atlas ({atlas_dir}): {n_done}/{len(tiles)} done, {n_fail} failed")
        for t in tiles:
            sc = f"Score {t['metrics']['mission_score']:5.1f}" if t.get("metrics") else "—"
            print(f"  [{t.get('status','pending'):<7s}] {t['tile_id']:<22s} {t['title']:<26s} {sc}")
        return

    if args.atlas_action == "export-web":
        out_man = export_atlas_for_web(
            atlas_dir=atlas_dir,
            web_atlas_dir=Path(args.web_dir),
            ranking_fig_path=Path(args.ranking_fig),
        )
        print(f"Exported web atlas manifest -> {out_man}")
        return

    region_ids = [s.strip() for s in args.regions.split(",") if s.strip()] if args.regions else None
    if args.atlas_action == "deep":
        run_deep_mosaic_atlas(
            atlas_dir=atlas_dir,
            cache_root=Path(args.cache_dir),
            region_ids=region_ids,
            grid=args.grid,
            subtile_px=args.size,
            pixel_scale_m=args.pixel_scale,
            with_shadowcam=args.with_shadowcam,
            shadowcam_steps=args.shadowcam_steps,
            shadowcam_ensemble=args.shadowcam_ensemble,
            resume=not args.no_resume,
            query_ode=not args.no_ode,
            device=args.device,
            verbose=True,
        )
    else:
        run_atlas_build(
            atlas_dir=atlas_dir,
            cache_root=Path(args.cache_dir),
            region_ids=region_ids,
            size_px=args.size,
            pixel_scale_m=args.pixel_scale,
            resume=not args.no_resume,
            query_ode=not args.no_ode,
            device=args.device,
            verbose=True,
        )
    if args.export_web:
        out_man = export_atlas_for_web(
            atlas_dir=atlas_dir,
            web_atlas_dir=Path(args.web_dir),
            ranking_fig_path=Path(args.ranking_fig),
        )
        print(f"Auto-exported GitHub Pages web atlas -> {out_man}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lunarsfs",
        description="Differentiable lunar photometric stereo & sub-meter 3D reconstruction.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Milestone 1: Synthetic lunar 3D reconstruction sandbox.")
    demo.add_argument("--model", choices=["grid", "inr", "both"], default="both")
    demo.add_argument("--size", type=int, default=128)
    demo.add_argument("--pixel-scale", type=float, default=0.5)
    demo.add_argument("--steps", type=int, default=350)
    demo.add_argument("--noise-std", type=float, default=0.002)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--device", type=str, default="auto")
    demo.add_argument("--output", type=str, default="outputs/demo")
    demo.set_defaults(func=_run_demo)

    robust = sub.add_parser(
        "robust",
        help="Milestone 2: Self-calibrating alignment, radiometric drift, outliers & ensemble UQ.",
    )
    robust.add_argument("--size", type=int, default=128)
    robust.add_argument("--pixel-scale", type=float, default=0.5)
    robust.add_argument("--steps", type=int, default=260)
    robust.add_argument("--ensemble-size", type=int, default=4)
    robust.add_argument("--max-shift-px", type=float, default=1.8)
    robust.add_argument("--max-rot-deg", type=float, default=0.6)
    robust.add_argument("--gain-jitter", type=float, default=0.08)
    robust.add_argument("--noise-std", type=float, default=0.003)
    robust.add_argument("--outlier-frac", type=float, default=0.005)
    robust.add_argument("--seed", type=int, default=42)
    robust.add_argument("--device", type=str, default="auto")
    robust.add_argument("--output", type=str, default="outputs/milestone2")
    robust.set_defaults(func=_run_robust)

    sites = sub.add_parser("sites", help="List built-in real NASA PDS multi-illumination lunar sites.")
    sites.set_defaults(func=_run_sites)

    site_cmd = sub.add_parser(
        "site",
        help="Stream & reconstruct any built-in real NASA Moon site (apollo11, apollo17, apollo16, reiner_gamma, ...).",
    )
    site_cmd.add_argument("site_key", choices=sorted(LUNAR_SITE_CATALOG.keys()))
    site_cmd.add_argument("--data-dir", type=str, default=None)
    site_cmd.add_argument("--lat", type=float, default=None)
    site_cmd.add_argument("--lon", type=float, default=None)
    site_cmd.add_argument("--size", type=int, default=160)
    site_cmd.add_argument("--max-views", type=int, default=8)
    site_cmd.add_argument("--lola-blur-m", type=float, default=16.0)
    site_cmd.add_argument("--steps", type=int, default=220)
    site_cmd.add_argument("--ensemble-size", type=int, default=3)
    site_cmd.add_argument("--seed", type=int, default=42)
    site_cmd.add_argument("--device", type=str, default="auto")
    site_cmd.add_argument("--output", type=str, default=None)
    site_cmd.set_defaults(func=_run_nasa_site)

    ap17 = sub.add_parser(
        "apollo17",
        help="Shortcut for `lunarsfs site apollo17` (Taurus-Littrow Valley).",
    )
    ap17.add_argument("--data-dir", type=str, default="data/apollo17")
    ap17.add_argument("--lat", type=float, default=20.1908)
    ap17.add_argument("--lon", type=float, default=30.7717)
    ap17.add_argument("--size", type=int, default=160)
    ap17.add_argument("--max-views", type=int, default=8)
    ap17.add_argument("--lola-blur-m", type=float, default=16.0)
    ap17.add_argument("--steps", type=int, default=220)
    ap17.add_argument("--ensemble-size", type=int, default=3)
    ap17.add_argument("--seed", type=int, default=42)
    ap17.add_argument("--device", type=str, default="auto")
    ap17.add_argument("--output", type=str, default="outputs/apollo17")
    ap17.set_defaults(func=_run_nasa_site, site_key="apollo17")

    psr = sub.add_parser(
        "psr-demo",
        help="Research Extension: Reconstruct hidden 3D boulders INSIDE a permanently shadowed polar crater.",
    )
    psr.add_argument("--size", type=int, default=80)
    psr.add_argument("--steps", type=int, default=220)
    psr.add_argument("--seed", type=int, default=101)
    psr.add_argument("--device", type=str, default="auto")
    psr.add_argument("--output", type=str, default="outputs/psr")
    psr.set_defaults(func=_run_psr_demo)

    sc = sub.add_parser(
        "shadowcam",
        help="Path B: Reconstruct Shackleton Crater's permanently shadowed floor from real NASA ShadowCam + LOLA data.",
    )
    sc.add_argument("--data-dir", type=str, default="data/shackleton_psr")
    sc.add_argument("--lat", type=float, default=-89.67)
    sc.add_argument("--lon", type=float, default=129.78)
    sc.add_argument("--size", type=int, default=160)
    sc.add_argument("--pixel-scale", type=float, default=2.0)
    sc.add_argument("--max-views", type=int, default=8)
    sc.add_argument("--steps", type=int, default=220)
    sc.add_argument("--ensemble-size", type=int, default=3)
    sc.add_argument("--seed", type=int, default=42)
    sc.add_argument("--device", type=str, default="auto")
    sc.add_argument("--output", type=str, default="outputs/shackleton_psr")
    sc.set_defaults(func=_run_shadowcam)

    rec = sub.add_parser(
        "reconstruct",
        help="Reconstruct ANY lunar (lat, lon) coordinate from live NASA LROC NAC or ShadowCam data.",
    )
    rec.add_argument("--lat", type=float, required=True, help="Planetocentric latitude in degrees [-90, 90].")
    rec.add_argument("--lon", type=float, required=True, help="Planetocentric East longitude in degrees [-180, 360].")
    from lunarsfs.physics.planets import list_supported_planets

    rec.add_argument(
        "--planet",
        "--body",
        dest="planet",
        choices=list_supported_planets(),
        default="moon",
        help="Target planetary body (any of the 18 supported Solar System worlds).",
    )
    rec.add_argument(
        "--span-km",
        type=float,
        default=None,
        help="Optional physical tile span in km for global mode (defaults: 3.2 km Moon, 16 km Mars, 24 km Mercury).",
    )
    rec.add_argument(
        "--mode",
        choices=["auto", "nac", "shadowcam", "global"],
        default="auto",
        help="Data/physics mode (auto selects ShadowCam <=-80°, NAC_PHO where available, or Global Whole-Moon anywhere else).",
    )
    rec.add_argument("--name", type=str, default=None, help="Optional human-readable site label.")
    rec.add_argument("--size", type=int, default=160, help="Output patch size in pixels (size × size).")
    rec.add_argument("--pixel-scale", type=float, default=2.0, help="Target pixel scale (m/px) for ShadowCam mode.")
    rec.add_argument("--max-views", type=int, default=8, help="Maximum orbital views to stream.")
    rec.add_argument("--lola-blur-m", type=float, default=16.0, help="Coarse prior smoothing scale (m) for NAC mode.")
    rec.add_argument("--steps", type=int, default=220, help="Optimization steps per ensemble member.")
    rec.add_argument("--ensemble-size", type=int, default=3, help="Bayesian Bootstrap ensemble size for UQ.")
    rec.add_argument(
        "--snap-nearest",
        action="store_true",
        help="If exact coordinates lack a NAC_PHO stack, snap automatically to the nearest NASA stack.",
    )
    rec.add_argument(
        "--fast",
        action="store_true",
        help="Use SolarConditionedUNet neural prior + fast 35-step hybrid physics refinement (~5x faster).",
    )
    rec.add_argument(
        "--instant",
        action="store_true",
        help="Pure single-pass zero-shot SolarConditionedUNet inference (<0.2 s, no iterative refinement).",
    )
    rec.add_argument("--neural-ckpt", type=str, default=None, help="Optional path to SolarConditionedUNet .pt weights.")
    rec.add_argument(
        "--single-view",
        action="store_true",
        help="In global mode, use only single-view Kaguya TC Ortho instead of multi-spacecraft + Clementine stack.",
    )
    rec.add_argument(
        "--no-ode",
        action="store_true",
        help="Skip live NASA PDS ODE archive coverage query in global mode.",
    )
    rec.add_argument("--data-dir", type=str, default=None, help="Cache directory for streamed NASA cutouts.")
    rec.add_argument("--output", type=str, default=None, help="Output directory for GeoTIFF/.glb/WebGL artifacts.")
    rec.add_argument("--seed", type=int, default=42)
    rec.add_argument("--device", type=str, default="auto")
    rec.set_defaults(func=_run_reconstruct)

    ode_cmd = sub.add_parser(
        "ode",
        help="Query live NASA PDS ODE for overlapping sub-meter imagery (Moon LROC NAC, Mars HiRISE/CTX, Mercury MDIS).",
    )
    ode_cmd.add_argument("--planet", choices=["moon", "mercury", "mars"], default="moon")
    ode_cmd.add_argument("--lat", type=float, required=True, help="Planetocentric latitude in degrees [-90, 90].")
    ode_cmd.add_argument("--lon", type=float, required=True, help="Selenographic East longitude in degrees [-180, 360].")
    ode_cmd.add_argument("--radius-deg", type=float, default=0.05, help="Search half-box in degrees (default 0.05° ≈ 1.5 km).")
    ode_cmd.add_argument("--max-nac", type=int, default=16, help="Maximum overlapping CDRNAC4 frames to list.")
    ode_cmd.set_defaults(func=_run_ode_probe)

    atlas_cmd = sub.add_parser(
        "atlas",
        help="Phase B: Resumable batch builder for all 13 official NASA Artemis III South Pole regions.",
    )
    atlas_cmd.add_argument("atlas_action", choices=["build", "deep", "status", "list", "export-web"])
    atlas_cmd.add_argument("--atlas-dir", type=str, default="outputs/atlas")
    atlas_cmd.add_argument("--cache-dir", type=str, default="data/atlas_cache")
    atlas_cmd.add_argument("--web-dir", type=str, default="docs/atlas")
    atlas_cmd.add_argument("--ranking-fig", type=str, default="docs/assets/artemis3_atlas_ranking.png")
    atlas_cmd.add_argument("--regions", type=str, default=None, help="Comma-separated region_ids (default: all 13).")
    atlas_cmd.add_argument("--grid", type=int, default=5, help="Deep mode G×G sub-tile mosaic per region (e.g. 3 or 5).")
    atlas_cmd.add_argument("--size", type=int, default=160, help="Sub-tile grid size (px).")
    atlas_cmd.add_argument("--pixel-scale", type=float, default=10.0, help="Tile pixel scale (m/px).")
    atlas_cmd.add_argument("--with-shadowcam", action="store_true", help="Refine PSR sub-regions with 2 m/px ShadowCam radiosity.")
    atlas_cmd.add_argument("--shadowcam-steps", type=int, default=160)
    atlas_cmd.add_argument("--shadowcam-ensemble", type=int, default=3)
    atlas_cmd.add_argument("--no-resume", action="store_true", help="Re-run even completed tiles.")
    atlas_cmd.add_argument("--no-ode", action="store_true", help="Skip live NASA ODE lookup.")
    atlas_cmd.add_argument("--export-web", action="store_true", help="Export compact docs/atlas/ bundle after build.")
    atlas_cmd.add_argument("--device", type=str, default="auto")
    atlas_cmd.set_defaults(func=_run_atlas)

    app_cmd = sub.add_parser(
        "app",
        help="Launch LunarSFS Studio — interactive 'Click Any Spot on the Moon' local web app.",
    )
    app_cmd.add_argument("--host", type=str, default="127.0.0.1")
    app_cmd.add_argument("--port", type=int, default=8765)
    app_cmd.add_argument("--work-dir", type=str, default=".")
    app_cmd.set_defaults(func=lambda a: __import__("lunarsfs.webapp", fromlist=["run_webapp"]).run_webapp(a.host, a.port, a.work_dir))

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
