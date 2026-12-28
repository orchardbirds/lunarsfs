"""Phase 3 Benchmark: Differentiable Hapke BRDF & Off-Nadir 3D Relief Parallax (#3).

Two controlled experiments closing the final physical modeling gaps:
  1. Real NASA Apollo 17 LROC NAC (1.4 m/px): McEwen Lunar–Lambert vs. Differentiable Hapke BRDF
     (single-scattering albedo w, Chandrasekhar H-functions, opposition surge, roughness theta_bar).
  2. Off-Nadir 3D Relief Parallax (steep lunar crater imaged from +/-18° spacecraft slews):
     Naive Rigid 2D Shift Alignment vs. Differentiable 3D Relief Parallax (`project_off_nadir_parallax`).
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from lunarsfs.data.nasa import load_geotiff_stack
from lunarsfs.data.synthetic import generate_synthetic_lunar_scene
from lunarsfs.device import get_device
from lunarsfs.models.alignment import DifferentiableImageAligner, project_off_nadir_parallax
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.physics.reflectance import render_lunar_images
from lunarsfs.solver import SolverConfig, solve_photometric_stereo


def _run_off_nadir_parallax_experiment(device: torch.device) -> dict[str, object]:
    """Steep lunar crater imaged from ±18° off-nadir spacecraft slews (real 3D relief parallax!)."""
    scene = generate_synthetic_lunar_scene(size=96, pixel_scale=0.5, seed=99, noise_std=0.002, device=device)
    # Amplify relief 2.4× so crater rim & boulders create realistic 2–5 px off-nadir 3D parallax!
    h_gt = scene.height_gt * 2.4
    h_lola = scene.height_lola * 2.4
    a_gt = scene.albedo_gt

    # Create 6 off-nadir spacecraft viewing vectors (up to 18° slew across diverse azimuths!)
    n_views = scene.train_sun_vecs.shape[0]
    slew_specs = [
        (16.0, 90.0), (18.0, 270.0), (14.0, 0.0),
        (17.0, 180.0), (15.0, 45.0), (16.0, 225.0),
        (12.0, 135.0), (14.0, 315.0),
    ][:n_views]
    view_vecs_list = []
    for slew_deg, az_deg in slew_specs:
        sr = math.radians(slew_deg)
        ar = math.radians(az_deg)
        view_vecs_list.append([math.sin(sr) * math.sin(ar), math.sin(sr) * math.cos(ar), math.cos(sr)])
    view_vecs = torch.tensor(view_vecs_list, device=device, dtype=torch.float32)

    with torch.no_grad():
        ortho_imgs, _, _ = render_lunar_images(
            h_gt, a_gt, scene.train_sun_vecs, view_vecs=view_vecs, pixel_scale=scene.pixel_scale, reflectance_model="hapke"
        )
        obs_imgs = project_off_nadir_parallax(ortho_imgs, h_gt, view_vecs, pixel_scale=scene.pixel_scale)
        torch.manual_seed(99)
        obs_imgs = torch.clamp(obs_imgs + 0.002 * torch.randn_like(obs_imgs), min=0.0)

    def _train(use_parallax: bool) -> tuple[torch.Tensor, float, float]:
        torch.manual_seed(42)
        model = MultiResHeightAlbedoGrid(h_lola, init_albedo=0.12, min_res=16).to(device)
        aligner = DifferentiableImageAligner(n_views, learn_rotation=False, learn_gain=False, max_shift_px=4.0).to(device)
        opt = torch.optim.Adam(list(model.parameters()) + list(aligner.parameters()), lr=0.045)
        steps = 200
        m = 10
        for step in range(1, steps + 1):
            prog = step / steps
            opt.zero_grad(set_to_none=True)
            h_p, a_p = model(progress=prog)
            rend, _, _ = render_lunar_images(
                h_p, a_p, scene.train_sun_vecs, view_vecs=view_vecs, pixel_scale=scene.pixel_scale,
                reflectance_model="hapke", shadow_steps=40, shadow_softness=15.0 + 35.0 * prog
            )
            if use_parallax:
                pred = project_off_nadir_parallax(rend, h_p, view_vecs, pixel_scale=scene.pixel_scale)
            else:
                pred = aligner(rend)
            loss = F.smooth_l1_loss(pred[:, m:-m, m:-m], obs_imgs[:, m:-m, m:-m], beta=0.003)
            loss = loss + 0.01 * ((a_p[:, 1:] - a_p[:, :-1]).abs().mean() + (a_p[1:, :] - a_p[:-1, :]).abs().mean())
            loss.backward()
            opt.step()
        with torch.no_grad():
            h_f, _ = model(progress=1.0)
            err = (h_f - h_gt)[m:-m, m:-m]
            rmse = float(torch.sqrt((err * err).mean()).item())
            bmask = scene.boulder_mask[m:-m, m:-m]
            b_rmse = float(torch.sqrt((err[bmask] ** 2).mean()).item()) if bmask.any() else rmse
        return h_f.detach().cpu(), rmse, b_rmse

    h_rigid, rmse_rigid, b_rigid = _train(use_parallax=False)
    h_para, rmse_para, b_para = _train(use_parallax=True)
    rmse_lola = float(torch.sqrt(((h_lola - h_gt)[10:-10, 10:-10] ** 2).mean()).item())

    return {
        "h_gt": h_gt.cpu().numpy(),
        "h_rigid": h_rigid.numpy(),
        "h_para": h_para.numpy(),
        "lola_rmse_m": rmse_lola,
        "rigid_2d_rmse_m": rmse_rigid,
        "rigid_2d_boulder_rmse_m": b_rigid,
        "parallax_3d_rmse_m": rmse_para,
        "parallax_3d_boulder_rmse_m": b_para,
        "rmse_reduction_pct": 100.0 * (rmse_rigid - rmse_para) / max(rmse_rigid, 1e-6),
    }


def _run_hapke_vs_mcewen_apollo17(root: Path, device: torch.device) -> dict[str, float]:
    """Compare McEwen Lunar–Lambert vs. Differentiable Hapke BRDF on real NASA Apollo 17 LROC NAC."""
    scene, _ = load_geotiff_stack(root / "data/apollo17/manifest.json", lola_blur_sigma_m=16.0, device=device)
    init_alb = float(torch.clamp(scene.train_images.mean() * 2.5, 0.06, 0.18).item())

    out: dict[str, float] = {}
    for brdf in ("lunar_lambert", "hapke"):
        torch.manual_seed(42)
        model = MultiResHeightAlbedoGrid(scene.height_lola, init_albedo=init_alb, min_res=16).to(device)
        cfg = SolverConfig(
            steps=180,
            lr=0.04,
            align_lr=0.03,
            weight_lola=0.25,
            weight_albedo_tv=0.015,
            weight_height_smooth=0.004,
            lola_sigma_m=16.0,
            shadow_steps=64,
            reflectance_model=brdf,
            learn_alignment=True,
            learn_rotation=False,
            learn_gain=True,
            log_every=90,
        )
        res = solve_photometric_stereo(model, scene, cfg, model_name=f"Apollo17_{brdf}", verbose=True)
        out[f"{brdf}_rmse_m"] = res.metrics["height_rmse_m"]
        out[f"{brdf}_rel_rmse_m"] = res.metrics["height_rel_rmse_m"]
        out[f"{brdf}_relight_psnr_db"] = res.metrics["relight_psnr_db"]
        out["lola_baseline_rmse_m"] = res.metrics["lola_baseline_rmse_m"]
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "hapke_parallax"
    fig_dir = root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")
    print(f"Phase 3 Benchmark: Hapke BRDF & Off-Nadir 3D Relief Parallax | device={device}\n")

    print("--- Experiment 1: Real NASA Apollo 17 (McEwen Lunar–Lambert vs. Differentiable Hapke BRDF) ---")
    ap17 = _run_hapke_vs_mcewen_apollo17(root, device)

    print("\n--- Experiment 2: Steep Crater Off-Nadir ±18° Slew (Rigid 2D Shift vs. 3D Relief Parallax) ---")
    para = _run_off_nadir_parallax_experiment(device)

    summary = {
        "apollo17_brdf_comparison": ap17,
        "off_nadir_parallax_ablation": {k: v for k, v in para.items() if not isinstance(v, np.ndarray)},
    }
    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2))

    # Publication comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=165)
    fig.patch.set_facecolor("#0b0f17")
    m = 10
    h_gt = para["h_gt"][m:-m, m:-m]
    e_rig = np.abs(para["h_rigid"][m:-m, m:-m] - h_gt)
    e_par = np.abs(para["h_para"][m:-m, m:-m] - h_gt)
    emax = max(0.5, float(np.percentile(e_rig, 98)))

    for ax, arr, cmap, title, lo, hi in [
        (axes[0], h_gt, "viridis", "True Steep Crater Terrain\n(Imaged at ±18° Off-Nadir Slew)", np.percentile(h_gt, 2), np.percentile(h_gt, 98)),
        (axes[1], e_rig, "magma", f"Rigid 2D Warp Height Error\nRMSE: {para['rigid_2d_rmse_m']:.3f} m (Boulder: {para['rigid_2d_boulder_rmse_m']:.3f} m)", 0.0, emax),
        (axes[2], e_par, "magma", f"3D Relief Parallax Error (Ours)\nRMSE: {para['parallax_3d_rmse_m']:.3f} m (-{para['rmse_reduction_pct']:.1f}%)", 0.0, emax),
    ]:
        im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, color="#e6edf7", fontsize=10.0, pad=6)
        ax.axis("off")
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.02)
        cb.ax.yaxis.set_tick_params(color="#8b9cb6", labelsize=7.5)
        plt.setp(cb.ax.get_yticklabels(), color="#8b9cb6")

    fig.suptitle(
        f"Differentiable Hapke BRDF (Apollo 17 RMSE: {ap17['hapke_rmse_m']:.3f} m vs McEwen {ap17['lunar_lambert_rmse_m']:.3f} m) & Off-Nadir 3D Relief Parallax",
        color="#ffffff",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig_path = fig_dir / "hapke_and_parallax.png"
    fig.savefig(fig_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(fig_path, root / "docs" / "assets" / "hapke_and_parallax.png")

    print("\n=== Phase 3 Benchmark Summary ===")
    print(f"Apollo 17 Real NAC | McEwen RMSE={ap17['lunar_lambert_rmse_m']:.3f} m (Relight {ap17['lunar_lambert_relight_psnr_db']:.2f} dB) | Hapke RMSE={ap17['hapke_rmse_m']:.3f} m (Relight {ap17['hapke_relight_psnr_db']:.2f} dB)")
    print(f"Off-Nadir ±18° Slew | Rigid 2D RMSE={para['rigid_2d_rmse_m']:.3f} m -> 3D Parallax RMSE={para['parallax_3d_rmse_m']:.3f} m (-{para['rmse_reduction_pct']:.1f}%)")
    print(f"Saved figure -> {fig_path}")


if __name__ == "__main__":
    main()
