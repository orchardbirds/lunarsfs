"""Self-Supervised Physics-Informed Neural Prior (Amortized Lunar SFS) Study (#4).

Trains `SolarConditionedUNet` using 100% self-supervised differentiable photometric +
cast-shadow rendering loss (ZERO ground-truth high-resolution DTM supervision!) on:
  1. Diverse procedural lunar crater/boulder/ridge scenes with randomized multi-sun geometry
     and cross-view relighting dropout (K_in in {1, 2, 3, 4} -> supervised on all 6 views).
  2. Real NASA LROC NAC orbital crops from Apollo 17 (20.19°N, 30.77°E) and Reiner Gamma
     (7.50°N, 301.00°E) — strictly self-supervised from real spacecraft imagery only.

Benchmarks ZERO-SHOT generalization on:
  A. Unseen synthetic lunar terrain (exact metric RMSE + Single-Image K=1 vs Multi-View K=4)
  B. Unseen REAL NASA Apollo 11 Tranquility Base (0.40 m/px — NEVER seen in training!)
     measuring Held-Out Real NAC Relight PSNR, Wall-Clock Speedup, and Hybrid Neural+Physics
     refinement (Neural Init + 35 steps vs 180 steps from scratch).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lunarsfs.data.nasa import load_geotiff_stack
from lunarsfs.data.synthetic import _gaussian_blur_2d, generate_synthetic_lunar_scene
from lunarsfs.device import get_device
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.neural_prior import (
    SolarConditionedUNet,
    reconstruct_with_neural_prior,
    save_neural_prior,
    self_supervised_physics_loss,
)
from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.reflectance import lunar_lambert_reflectance
from lunarsfs.physics.shadows import compute_soft_visibility


def _eval_relight_psnr_and_r(
    height: torch.Tensor,
    albedo: torch.Tensor,
    test_images: torch.Tensor,
    test_sun_vecs: torch.Tensor,
    test_view_vecs: torch.Tensor,
    pixel_scale: float,
    margin: int = 10,
) -> tuple[float, float, float]:
    """Gain-calibrated held-out relight PSNR (dB), Pearson r, and high-frequency HF r."""
    with torch.no_grad():
        normals = height_to_normals(height, pixel_scale=pixel_scale)
        vis = compute_soft_visibility(height, test_sun_vecs, pixel_scale=pixel_scale, max_steps=48)
        pred = lunar_lambert_reflectance(normals, albedo, test_sun_vecs, test_view_vecs) * vis
        p = pred[:, margin:-margin, margin:-margin]
        o = test_images[:, margin:-margin, margin:-margin]
        num = (p * o).sum(dim=(1, 2), keepdim=True)
        den = (p * p).sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        p_cal = p * (num / den)
        mse = float(((p_cal - o) ** 2).mean().item())
        peak = float(o.max().item())
        psnr = 10.0 * math.log10((peak * peak) / max(mse, 1e-10))

        # Overall r
        x = p_cal.reshape(-1)
        y = o.reshape(-1)
        x0, y0 = x - x.mean(), y - y.mean()
        r = float((x0 * y0).sum() / (x0.norm() * y0.norm()).clamp(min=1e-8))

        # High-frequency micro-topography correlation HF r (blur each 2D view individually)
        hp_p = torch.stack([p_cal[i] - _gaussian_blur_2d(p_cal[i], sigma_px=6.0) for i in range(p_cal.shape[0])])
        hp_o = torch.stack([o[i] - _gaussian_blur_2d(o[i], sigma_px=6.0) for i in range(o.shape[0])])
        hx, hy = hp_p.reshape(-1), hp_o.reshape(-1)
        hx0, hy0 = hx - hx.mean(), hy - hy.mean()
        hf_r = float((hx0 * hy0).sum() / (hx0.norm() * hy0.norm()).clamp(min=1e-8))
        return float(psnr), float(r), float(hf_r)


def _solve_scratch_sfs(
    images: torch.Tensor,
    sun_vecs: torch.Tensor,
    height_prior: torch.Tensor,
    pixel_scale: float,
    steps: int = 180,
    lr: float = 0.035,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Baseline iterative MultiResHeightAlbedoGrid SFS optimized from scratch."""
    t0 = time.perf_counter()
    device = height_prior.device
    grid = MultiResHeightAlbedoGrid(base_height=height_prior, init_albedo=0.14).to(device)
    dummy_sigma = torch.full_like(height_prior, 0.2 * pixel_scale)
    opt = torch.optim.Adam(grid.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        h_cur, a_cur = grid()
        loss, _ = self_supervised_physics_loss(
            h_cur,
            a_cur,
            dummy_sigma,
            height_prior=height_prior,
            target_images=images,
            target_sun_vecs=sun_vecs,
            pixel_scale=pixel_scale,
            use_shadows=True,
            shadow_steps=28,
            w_grad=0.35,
            w_prior_lf=0.18,
            w_smooth=0.012,
            w_albedo_tv=0.06,
        )
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        h_out, a_out = grid()
    return h_out.detach(), a_out.detach(), time.perf_counter() - t0


def _random_crop_and_augment(
    images: torch.Tensor,
    sun_vecs: torch.Tensor,
    height_prior: torch.Tensor,
    crop_size: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract random square crop with physics-consistent horizontal/vertical flip augmentation."""
    K, H, W = images.shape
    r0 = int(rng.integers(0, max(1, H - crop_size + 1)))
    c0 = int(rng.integers(0, max(1, W - crop_size + 1)))
    im = images[:, r0 : r0 + crop_size, c0 : c0 + crop_size]
    hp = height_prior[r0 : r0 + crop_size, c0 : c0 + crop_size]
    sv = sun_vecs.clone()

    # Horizontal flip flips East (+x) -> -x
    if rng.random() < 0.5:
        im = torch.flip(im, dims=[2])
        hp = torch.flip(hp, dims=[1])
        sv[:, 0] = -sv[:, 0]
    # Vertical flip flips North (+y) -> -y
    if rng.random() < 0.5:
        im = torch.flip(im, dims=[1])
        hp = torch.flip(hp, dims=[0])
        sv[:, 1] = -sv[:, 1]
    return im.contiguous(), sv.contiguous(), hp.contiguous()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "neural_prior"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    print(f"=== Self-Supervised Physics-Informed Neural Prior Study (#4) | device={device} ===")

    # Load real NASA LROC NAC stacks:
    # TRAIN (self-supervised images only, ZERO DTM used!): Apollo 17 + Reiner Gamma
    # HELD-OUT ZERO-SHOT SITE (NEVER seen during training!): Apollo 11 Tranquility Base
    a17_scene, _ = load_geotiff_stack(root / "data" / "apollo17" / "manifest.json", lola_blur_sigma_m=14.0, device=device)
    rg_scene, _ = load_geotiff_stack(root / "data" / "reiner_gamma" / "manifest.json", lola_blur_sigma_m=14.0, device=device)
    a11_scene, _ = load_geotiff_stack(root / "data" / "apollo11" / "manifest.json", lola_blur_sigma_m=6.0, device=device)

    real_train_pool = [
        ("Apollo 17", a17_scene.train_images, a17_scene.train_sun_vecs, a17_scene.height_lola, a17_scene.pixel_scale),
        ("Reiner Gamma", rg_scene.train_images, rg_scene.train_sun_vecs, rg_scene.height_lola, rg_scene.pixel_scale),
    ]

    # Build a cached pool of 20 diverse procedural lunar training scenes (fast & varied!)
    print("Generating 20 diverse procedural lunar scenes for self-supervised physics pretraining...")
    synth_pool = []
    for i in range(20):
        scale = float(rng.choice([0.4, 0.5, 0.8, 1.0, 1.4]))
        sc = generate_synthetic_lunar_scene(
            size=96,
            pixel_scale=scale,
            noise_std=0.003,
            seed=1000 + i,
            device=device,
        )
        synth_pool.append((sc.train_images, sc.train_sun_vecs, sc.height_lola, sc.pixel_scale))

    model = SolarConditionedUNet(base_ch=32, max_delta_px=12.0).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized SolarConditionedUNet: {n_params:,} parameters (100% self-supervised physics training)")

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    total_steps = 320
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.0e-4)

    t_train_start = time.perf_counter()
    loss_hist = []
    model.train()

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)

        # Stage 1 (steps 1..180): 75% procedural lunar scenes + 25% real NASA crops
        # Stage 2 (steps 181..320): 40% procedural + 60% real NASA Apollo 17 / Reiner Gamma crops
        use_real = (rng.random() < (0.25 if step <= 180 else 0.60))
        if use_real:
            _, imgs_all, sv_all, hp_all, scale = real_train_pool[int(rng.integers(0, len(real_train_pool)))]
            im_c, sv_c, hp_c = _random_crop_and_augment(imgs_all, sv_all, hp_all, crop_size=80, rng=rng)
        else:
            imgs_all, sv_all, hp_all, scale = synth_pool[int(rng.integers(0, len(synth_pool)))]
            im_c, sv_c, hp_c = _random_crop_and_augment(imgs_all, sv_all, hp_all, crop_size=80, rng=rng)

        # Cross-view self-supervised dropout: feed K_in in {1, 2, 3, 4} views, supervise on ALL views!
        K_all = im_c.shape[0]
        k_choices = [k for k in [1, 2, 3, 4] if k <= K_all]
        k_in = int(rng.choice(k_choices))
        perm = rng.permutation(K_all)[:k_in]
        idx_t = torch.as_tensor(perm, dtype=torch.long, device=device)

        h_pred, a_pred, s_pred = model(im_c[idx_t], sv_c[idx_t], hp_c, pixel_scale=scale)
        loss, st = self_supervised_physics_loss(
            h_pred,
            a_pred,
            s_pred,
            height_prior=hp_c,
            target_images=im_c,
            target_sun_vecs=sv_c,
            pixel_scale=scale,
            use_shadows=True,
            shadow_steps=20,
            w_grad=0.45,
            w_prior_lf=0.22,
            w_smooth=0.015,
            w_albedo_tv=0.08,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        loss_hist.append(st["total"])

        if step in (1, 80, 160, 240, total_steps):
            avg_l = float(np.mean(loss_hist[-20:]))
            print(f"  Step {step:3d}/{total_steps} | self-sup physics loss={avg_l:.4f} (photo={st['photo']:.4f}, grad={st['grad']:.4f})")

    train_elapsed = time.perf_counter() - t_train_start
    print(f"Finished 100% self-supervised training in {train_elapsed:.1f}s!")

    ckpt_path = save_neural_prior(
        model,
        out_dir / "solar_unet_v1.pt",
        metadata={"params": n_params, "train_steps": total_steps, "train_time_sec": train_elapsed},
    )

    # =========================================================================
    # BENCHMARK A: Unseen Synthetic Lunar Scene (Exact Ground-Truth Metric RMSE)
    # =========================================================================
    print("\n--- Benchmark A: Unseen Synthetic Lunar Scene (128×128, 0.50 m/px) ---")
    test_syn = generate_synthetic_lunar_scene(size=128, pixel_scale=0.5, noise_std=0.003, seed=9999, device=device)
    gt_h = test_syn.height_gt
    m = 8

    def _rmse_m(h_est: torch.Tensor) -> float:
        d = (h_est - gt_h)[m:-m, m:-m]
        d = d - d.mean()
        return float(torch.sqrt((d * d).mean()).item())

    syn_prior_rmse = _rmse_m(test_syn.height_lola)
    syn_prior_psnr, _, syn_prior_hfr = _eval_relight_psnr_and_r(
        test_syn.height_lola, torch.full_like(gt_h, 0.14), test_syn.test_images, test_syn.test_sun_vecs, test_syn.test_view_vecs, test_syn.pixel_scale
    )

    # 1. Iterative SFS from scratch (180 steps)
    syn_sfs_h, syn_sfs_a, syn_sfs_t = _solve_scratch_sfs(
        test_syn.train_images, test_syn.train_sun_vecs, test_syn.height_lola, test_syn.pixel_scale, steps=180
    )
    syn_sfs_rmse = _rmse_m(syn_sfs_h)
    syn_sfs_psnr, _, syn_sfs_hfr = _eval_relight_psnr_and_r(
        syn_sfs_h, syn_sfs_a, test_syn.test_images, test_syn.test_sun_vecs, test_syn.test_view_vecs, test_syn.pixel_scale
    )

    # 2. Zero-Shot Neural Prior — SINGLE IMAGE (K=1)!
    res_syn_k1 = reconstruct_with_neural_prior(
        model, test_syn.train_images[:1], test_syn.train_sun_vecs[:1], test_syn.height_lola, test_syn.pixel_scale, refine_steps=0
    )
    syn_k1_rmse = _rmse_m(res_syn_k1.height_neural)
    syn_k1_psnr, _, syn_k1_hfr = _eval_relight_psnr_and_r(
        res_syn_k1.height_neural, res_syn_k1.albedo_neural, test_syn.test_images, test_syn.test_sun_vecs, test_syn.test_view_vecs, test_syn.pixel_scale
    )

    # 3. Zero-Shot Neural Prior — MULTI-VIEW (K=4, instant forward pass!) + Hybrid (+35 physics steps)
    res_syn_hyb = reconstruct_with_neural_prior(
        model, test_syn.train_images, test_syn.train_sun_vecs, test_syn.height_lola, test_syn.pixel_scale, refine_steps=35
    )
    syn_k4_rmse = _rmse_m(res_syn_hyb.height_neural)
    syn_k4_psnr, _, syn_k4_hfr = _eval_relight_psnr_and_r(
        res_syn_hyb.height_neural, res_syn_hyb.albedo_neural, test_syn.test_images, test_syn.test_sun_vecs, test_syn.test_view_vecs, test_syn.pixel_scale
    )
    syn_hyb_rmse = _rmse_m(res_syn_hyb.height_refined)
    syn_hyb_psnr, _, syn_hyb_hfr = _eval_relight_psnr_and_r(
        res_syn_hyb.height_refined, res_syn_hyb.albedo_refined, test_syn.test_images, test_syn.test_sun_vecs, test_syn.test_view_vecs, test_syn.pixel_scale
    )

    print(f"  LOLA Prior            | RMSE={syn_prior_rmse:.3f}m | Relight={syn_prior_psnr:.2f}dB | HF r={syn_prior_hfr:.3f}")
    print(f"  Neural K=1 (Instant!) | RMSE={syn_k1_rmse:.3f}m | Relight={syn_k1_psnr:.2f}dB | HF r={syn_k1_hfr:.3f} | Time={res_syn_k1.neural_time_sec*1000:.1f} ms")
    print(f"  Neural K=4 (Instant!) | RMSE={syn_k4_rmse:.3f}m | Relight={syn_k4_psnr:.2f}dB | HF r={syn_k4_hfr:.3f} | Time={res_syn_hyb.neural_time_sec*1000:.1f} ms ({syn_sfs_t/max(res_syn_hyb.neural_time_sec,1e-4):.0f}x faster!)")
    print(f"  Hybrid NN+35 Steps    | RMSE={syn_hyb_rmse:.3f}m | Relight={syn_hyb_psnr:.2f}dB | HF r={syn_hyb_hfr:.3f} | Time={res_syn_hyb.neural_time_sec+res_syn_hyb.refine_time_sec:.2f}s ({syn_sfs_t/max(res_syn_hyb.neural_time_sec+res_syn_hyb.refine_time_sec,1e-4):.1f}x faster!)")
    print(f"  Scratch SFS 180 Steps | RMSE={syn_sfs_rmse:.3f}m | Relight={syn_sfs_psnr:.2f}dB | HF r={syn_sfs_hfr:.3f} | Time={syn_sfs_t:.2f}s")

    # =========================================================================
    # BENCHMARK B: STRICT ZERO-SHOT REAL NASA APOLLO 11 (0.40 m/px, NEVER SEEN!)
    # =========================================================================
    print("\n--- Benchmark B: Strict Zero-Shot REAL NASA Apollo 11 Tranquility Base (0.40 m/px, NEVER SEEN!) ---")
    a11_prior_psnr, a11_prior_r, a11_prior_hfr = _eval_relight_psnr_and_r(
        a11_scene.height_lola, torch.full_like(a11_scene.height_lola, 0.12), a11_scene.test_images, a11_scene.test_sun_vecs, a11_scene.test_view_vecs, a11_scene.pixel_scale
    )
    a11_sfs_h, a11_sfs_a, a11_sfs_t = _solve_scratch_sfs(
        a11_scene.train_images, a11_scene.train_sun_vecs, a11_scene.height_lola, a11_scene.pixel_scale, steps=180
    )
    a11_sfs_psnr, a11_sfs_r, a11_sfs_hfr = _eval_relight_psnr_and_r(
        a11_sfs_h, a11_sfs_a, a11_scene.test_images, a11_scene.test_sun_vecs, a11_scene.test_view_vecs, a11_scene.pixel_scale
    )

    res_a11_k1 = reconstruct_with_neural_prior(
        model, a11_scene.train_images[:1], a11_scene.train_sun_vecs[:1], a11_scene.height_lola, a11_scene.pixel_scale, refine_steps=0
    )
    a11_k1_psnr, a11_k1_r, a11_k1_hfr = _eval_relight_psnr_and_r(
        res_a11_k1.height_neural, res_a11_k1.albedo_neural, a11_scene.test_images, a11_scene.test_sun_vecs, a11_scene.test_view_vecs, a11_scene.pixel_scale
    )

    res_a11_hyb = reconstruct_with_neural_prior(
        model, a11_scene.train_images, a11_scene.train_sun_vecs, a11_scene.height_lola, a11_scene.pixel_scale, refine_steps=35
    )
    a11_nn_psnr, a11_nn_r, a11_nn_hfr = _eval_relight_psnr_and_r(
        res_a11_hyb.height_neural, res_a11_hyb.albedo_neural, a11_scene.test_images, a11_scene.test_sun_vecs, a11_scene.test_view_vecs, a11_scene.pixel_scale
    )
    a11_hyb_psnr, a11_hyb_r, a11_hyb_hfr = _eval_relight_psnr_and_r(
        res_a11_hyb.height_refined, res_a11_hyb.albedo_refined, a11_scene.test_images, a11_scene.test_sun_vecs, a11_scene.test_view_vecs, a11_scene.pixel_scale
    )
    a11_hyb_t = res_a11_hyb.neural_time_sec + res_a11_hyb.refine_time_sec

    print(f"  LOLA Prior            | Relight={a11_prior_psnr:.2f}dB | HF r={a11_prior_hfr:.3f}")
    print(f"  Zero-Shot Neural K=1  | Relight={a11_k1_psnr:.2f}dB | HF r={a11_k1_hfr:.3f} | Time={res_a11_k1.neural_time_sec*1000:.1f} ms")
    print(f"  Zero-Shot Neural All  | Relight={a11_nn_psnr:.2f}dB | HF r={a11_nn_hfr:.3f} | Time={res_a11_hyb.neural_time_sec*1000:.1f} ms ({a11_sfs_t/max(res_a11_hyb.neural_time_sec,1e-4):.0f}x faster!)")
    print(f"  Hybrid NN+35 Steps    | Relight={a11_hyb_psnr:.2f}dB | HF r={a11_hyb_hfr:.3f} | Time={a11_hyb_t:.2f}s ({a11_sfs_t/max(a11_hyb_t,1e-4):.1f}x faster!)")
    print(f"  Scratch SFS 180 Steps | Relight={a11_sfs_psnr:.2f}dB | HF r={a11_sfs_hfr:.3f} | Time={a11_sfs_t:.2f}s")

    # =========================================================================
    # Publication 2x3 Benchmark Dashboard (`docs/assets/neural_prior_benchmark.png`)
    # =========================================================================
    def _hillshade(h_t: torch.Tensor, scale: float) -> np.ndarray:
        nrm = height_to_normals(h_t, pixel_scale=scale)
        sv = torch.tensor([[-0.75, 0.35, 0.56]], device=h_t.device)
        sv = sv / sv.norm()
        return torch.clamp(torch.einsum("hwc,nc->nhw", nrm, sv)[0], 0.0, 1.0).cpu().numpy()

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.6), dpi=160)
    fig.patch.set_facecolor("#0b0f17")

    # Row 1: Unseen Synthetic Lunar Terrain (Ground Truth vs Zero-Shot K=1 vs Hybrid NN+35)
    row1 = [
        (axes[0, 0], _hillshade(test_syn.height_lola, 0.5), f"Coarse LOLA Prior (Unseen Synth)\nRMSE = {syn_prior_rmse:.3f} m · HF r = {syn_prior_hfr:.3f}"),
        (axes[0, 1], _hillshade(res_syn_k1.height_neural, 0.5), f"Zero-Shot Neural Prior — Single Image (K=1!)\nRMSE = {syn_k1_rmse:.3f} m · {res_syn_k1.neural_time_sec*1000:.0f} ms"),
        (axes[0, 2], _hillshade(res_syn_hyb.height_refined, 0.5), f"Hybrid Neural + 35 Physics Steps ({syn_sfs_t/(res_syn_hyb.neural_time_sec+res_syn_hyb.refine_time_sec):.1f}× faster)\nRMSE = {syn_hyb_rmse:.3f} m (vs 180-step {syn_sfs_rmse:.3f} m)"),
    ]
    # Row 2: STRICT ZERO-SHOT REAL NASA APOLLO 11 (0.40 m/px, NEVER SEEN IN TRAINING!)
    row2 = [
        (axes[1, 0], _hillshade(a11_scene.height_lola, a11_scene.pixel_scale), f"Real NASA Apollo 11 — Coarse Prior\nRelight {a11_prior_psnr:.1f} dB · HF r = {a11_prior_hfr:.3f}"),
        (axes[1, 1], _hillshade(res_a11_hyb.height_neural, a11_scene.pixel_scale), f"Zero-Shot Neural Prior (1 Pass: {res_a11_hyb.neural_time_sec*1000:.0f} ms!)\nRelight {a11_nn_psnr:.1f} dB · HF r = {a11_nn_hfr:.3f} ({a11_sfs_t/max(res_a11_hyb.neural_time_sec,1e-4):.0f}× faster)"),
        (axes[1, 2], _hillshade(res_a11_hyb.height_refined, a11_scene.pixel_scale), f"Hybrid Neural + 35 Physics Steps ({a11_sfs_t/max(a11_hyb_t,1e-4):.1f}× faster)\nRelight {a11_hyb_psnr:.1f} dB · HF r = {a11_hyb_hfr:.3f} (vs 180-step {a11_sfs_psnr:.1f} dB)"),
    ]

    for ax, img, title in row1 + row2:
        ax.imshow(img, cmap="gray", vmin=0.05, vmax=0.95)
        ax.set_title(title, color="#e6edf7", fontsize=10.2, pad=7)
        ax.axis("off")

    fig.suptitle(
        "Self-Supervised Physics-Informed Neural Prior (SolarConditionedUNet — Zero Ground-Truth DTM Training)",
        color="#ffffff",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = out_dir / "neural_prior_benchmark.png"
    fig.savefig(fig_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(fig_path, root / "docs" / "assets" / "neural_prior_benchmark.png")

    report = {
        "model": "SolarConditionedUNet",
        "params": n_params,
        "train_steps": total_steps,
        "train_time_sec": train_elapsed,
        "checkpoint": str(ckpt_path),
        "synthetic_unseen": {
            "prior_rmse_m": syn_prior_rmse,
            "prior_psnr_db": syn_prior_psnr,
            "prior_hf_r": syn_prior_hfr,
            "neural_k1_rmse_m": syn_k1_rmse,
            "neural_k1_psnr_db": syn_k1_psnr,
            "neural_k1_hf_r": syn_k1_hfr,
            "neural_k1_ms": res_syn_k1.neural_time_sec * 1000.0,
            "neural_k4_rmse_m": syn_k4_rmse,
            "neural_k4_psnr_db": syn_k4_psnr,
            "neural_k4_hf_r": syn_k4_hfr,
            "neural_k4_ms": res_syn_hyb.neural_time_sec * 1000.0,
            "neural_k4_speedup_x": syn_sfs_t / max(res_syn_hyb.neural_time_sec, 1e-4),
            "hybrid_35_rmse_m": syn_hyb_rmse,
            "hybrid_35_psnr_db": syn_hyb_psnr,
            "hybrid_35_hf_r": syn_hyb_hfr,
            "hybrid_35_sec": res_syn_hyb.neural_time_sec + res_syn_hyb.refine_time_sec,
            "hybrid_35_speedup_x": syn_sfs_t / max(res_syn_hyb.neural_time_sec + res_syn_hyb.refine_time_sec, 1e-4),
            "scratch_180_rmse_m": syn_sfs_rmse,
            "scratch_180_psnr_db": syn_sfs_psnr,
            "scratch_180_hf_r": syn_sfs_hfr,
            "scratch_180_sec": syn_sfs_t,
        },
        "apollo11_zero_shot_real": {
            "prior_psnr_db": a11_prior_psnr,
            "prior_hf_r": a11_prior_hfr,
            "neural_k1_psnr_db": a11_k1_psnr,
            "neural_k1_hf_r": a11_k1_hfr,
            "neural_k1_ms": res_a11_k1.neural_time_sec * 1000.0,
            "neural_all_psnr_db": a11_nn_psnr,
            "neural_all_hf_r": a11_nn_hfr,
            "neural_all_ms": res_a11_hyb.neural_time_sec * 1000.0,
            "neural_all_speedup_x": a11_sfs_t / max(res_a11_hyb.neural_time_sec, 1e-4),
            "hybrid_35_psnr_db": a11_hyb_psnr,
            "hybrid_35_hf_r": a11_hyb_hfr,
            "hybrid_35_sec": a11_hyb_t,
            "hybrid_35_speedup_x": a11_sfs_t / max(a11_hyb_t, 1e-4),
            "scratch_180_psnr_db": a11_sfs_psnr,
            "scratch_180_hf_r": a11_sfs_hfr,
            "scratch_180_sec": a11_sfs_t,
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved neural prior benchmark -> {out_dir / 'report.json'}")
    print(f"Saved figure -> {fig_path}")


if __name__ == "__main__":
    main()
