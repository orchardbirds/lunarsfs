"""Milestone 2 tests: differentiable alignment, radiometric calibration, and ensemble UQ."""

from __future__ import annotations

import torch

from lunarsfs.data.synthetic import generate_synthetic_lunar_scene
from lunarsfs.models.alignment import DifferentiableImageAligner, warp_images_batch
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.uncertainty import solve_ensemble_uq
from lunarsfs.solver import SolverConfig, solve_photometric_stereo


def test_warp_images_batch_shift_and_gradient() -> None:
    """Verify positive dx/dy shifts features right/down and propagates gradients."""
    H, W = 32, 32
    img = torch.zeros((1, H, W), dtype=torch.float32)
    img[0, 14:18, 14:18] = 1.0

    dx = torch.tensor([2.0], requires_grad=True)
    dy = torch.tensor([-3.0], requires_grad=True)
    warped = warp_images_batch(img, dx, dy)

    # Peak center should move from (row=15.5, col=15.5) -> (row=12.5, col=17.5)
    assert warped[0, 12:14, 17:19].mean().item() > 0.7
    assert warped[0, 15, 15].item() < 0.2

    warped.sum().backward()
    assert dx.grad is not None and torch.isfinite(dx.grad).all()
    assert dy.grad is not None and torch.isfinite(dy.grad).all()


def test_aligner_gain_normalization() -> None:
    """Gain geometric mean must stay 1.0 to prevent global gain-albedo degeneracy."""
    aligner = DifferentiableImageAligner(num_images=6, learn_gain=True)
    with torch.no_grad():
        aligner.raw_log_gain.copy_(torch.tensor([0.2, 0.3, 0.1, -0.1, 0.0, 0.5]))
    gains = aligner.gain
    geom_mean = torch.exp(torch.log(gains).mean()).item()
    assert abs(geom_mean - 1.0) < 1e-5


def test_self_calibrating_alignment_beats_naive_sfs() -> None:
    """Self-calibrating SFS should recover sub-pixel alignment and outperform naive SFS."""
    scene = generate_synthetic_lunar_scene(
        size=48,
        pixel_scale=0.5,
        seed=11,
        noise_std=0.002,
        max_shift_px=1.5,
        max_rot_deg=0.4,
        gain_jitter=0.08,
        outlier_frac=0.004,
    )

    naive = solve_photometric_stereo(
        MultiResHeightAlbedoGrid(scene.height_lola),
        scene,
        SolverConfig(steps=120, lr=0.04, shadow_steps=24, learn_alignment=False),
        model_name="Naive",
        verbose=False,
    )

    calib = solve_photometric_stereo(
        MultiResHeightAlbedoGrid(scene.height_lola),
        scene,
        SolverConfig(
            steps=140,
            lr=0.04,
            align_lr=0.06,
            shadow_steps=24,
            learn_alignment=True,
            learn_rotation=True,
            learn_gain=True,
        ),
        model_name="Calibrated",
        verbose=False,
    )

    # Alignment error should drop dramatically (from ~1.2 px to < 0.35 px)
    assert calib.metrics["final_shift_rmse_px"] < calib.metrics["init_shift_rmse_px"] * 0.35
    # Gain drift should be recovered accurately
    assert calib.metrics["final_gain_rmse"] < calib.metrics["init_gain_rmse"] * 0.35
    # 3D elevation & relighting must clearly beat unaligned naive SFS
    assert calib.metrics["height_rmse_m"] < naive.metrics["height_rmse_m"] * 0.85
    assert calib.metrics["relight_psnr_db"] > naive.metrics["relight_psnr_db"] + 3.0


def test_ensemble_uq_produces_valid_uncertainty() -> None:
    """Bayesian Bootstrap ensemble should yield non-trivial, positively correlated σ_z."""
    scene = generate_synthetic_lunar_scene(
        size=48,
        pixel_scale=0.5,
        seed=19,
        noise_std=0.002,
        max_shift_px=1.0,
        gain_jitter=0.05,
    )
    cfg = SolverConfig(
        steps=90,
        lr=0.04,
        align_lr=0.05,
        shadow_steps=24,
        learn_alignment=True,
        learn_rotation=False,
        learn_gain=True,
    )

    uq = solve_ensemble_uq(
        model_factory=lambda base_h, s: MultiResHeightAlbedoGrid(base_h),
        scene=scene,
        config=cfg,
        num_members=3,
        seed=99,
        verbose=False,
    )

    assert uq.height_mean.shape == scene.height_gt.shape
    assert uq.height_std.shape == scene.height_gt.shape
    assert torch.isfinite(uq.height_std).all()
    assert uq.metrics["uq_mean_std_m"] > 0.01
    assert uq.metrics["height_rmse_m"] < uq.metrics["lola_baseline_rmse_m"] * 0.6
