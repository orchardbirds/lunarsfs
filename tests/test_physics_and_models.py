"""Unit tests for differentiable lunar physics, shadows, and ML models."""

from __future__ import annotations

import torch

from lunarsfs.data.synthetic import generate_synthetic_lunar_scene
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.inr import FourierINR
from lunarsfs.physics.normals import height_to_normals, sun_vector_from_az_el
from lunarsfs.physics.reflectance import render_lunar_images
from lunarsfs.physics.shadows import compute_soft_visibility
from lunarsfs.solver import SolverConfig, solve_photometric_stereo


def test_normals_on_east_and_north_ramps() -> None:
    """Verify right-handed (East, North, Up) normal orientation on planar ramps."""
    H, W = 16, 16
    scale = 1.0
    cols = torch.arange(W, dtype=torch.float32).unsqueeze(0).expand(H, W)
    rows = torch.arange(H, dtype=torch.float32).unsqueeze(1).expand(H, W)

    # Ramp rising +1 m per meter toward East (+col) -> normal points West (-0.707, 0, +0.707)
    n_east_ramp = height_to_normals(cols * scale, pixel_scale=scale)
    center = n_east_ramp[H // 2, W // 2]
    assert torch.allclose(center, torch.tensor([-0.70710677, 0.0, 0.70710677]), atol=1e-4)

    # Ramp rising +1 m per meter toward North (-row) -> normal points South (0, -0.707, +0.707)
    n_north_ramp = height_to_normals(-rows * scale, pixel_scale=scale)
    center_n = n_north_ramp[H // 2, W // 2]
    assert torch.allclose(center_n, torch.tensor([0.0, -0.70710677, 0.70710677]), atol=1e-4)


def test_cast_shadow_direction_and_gradients() -> None:
    """A tall ridge in the North should cast a shadow South when the Sun is in the North."""
    H, W = 32, 32
    height = torch.zeros((H, W), dtype=torch.float32, requires_grad=True)
    # Place a 6 m tall East-West wall at row 10
    wall = torch.zeros((H, W), dtype=torch.float32)
    wall[10, :] = 6.0
    h = height + wall

    # Sun due North (az=0), low elevation 20 deg -> shadow cast South (rows > 10)
    sun_north = sun_vector_from_az_el(0.0, 20.0).unsqueeze(0)
    vis = compute_soft_visibility(h, sun_north, pixel_scale=1.0, max_steps=20, softness=40.0)[0]

    # Directly South of the wall (row 14) must be shadowed; North of wall (row 6) must be sunlit
    assert vis[14, W // 2].item() < 0.05
    assert vis[6, W // 2].item() > 0.95

    # Check gradient flows back into the occluding ridge at row 10!
    vis[14, W // 2].backward()
    assert height.grad is not None
    assert height.grad[10, W // 2].abs().item() > 0.0


def test_render_end_to_end_differentiable() -> None:
    """Verify gradients flow through Lunar-Lambert reflectance + shadows to height and albedo."""
    height = torch.zeros((24, 24), requires_grad=True)
    albedo = torch.full((24, 24), 0.12, requires_grad=True)
    sun = sun_vector_from_az_el(90.0, 25.0).unsqueeze(0)

    imgs, normals, vis = render_lunar_images(height, albedo, sun, pixel_scale=0.5, shadow_steps=16)
    loss = imgs.mean()
    loss.backward()

    assert normals.shape == (24, 24, 3)
    assert vis.shape == (1, 24, 24)
    assert height.grad is not None and torch.isfinite(height.grad).all()
    assert albedo.grad is not None and albedo.grad.abs().sum().item() > 0.0


def test_both_models_improve_over_lola_prior() -> None:
    """Fast smoke test verifying both MultiResGrid and FourierINR beat the coarse LOLA prior."""
    scene = generate_synthetic_lunar_scene(size=48, pixel_scale=0.5, seed=7, noise_std=0.001)

    grid = MultiResHeightAlbedoGrid(scene.height_lola, init_albedo=0.12)
    res_grid = solve_photometric_stereo(
        grid,
        scene,
        SolverConfig(steps=80, lr=0.04, shadow_steps=24),
        model_name="GridTest",
        verbose=False,
    )
    assert res_grid.metrics["height_rmse_m"] < res_grid.metrics["lola_baseline_rmse_m"] * 0.7

    inr = FourierINR(scene.height_lola, init_albedo=0.12, num_frequencies=48, hidden_dim=64, num_layers=3)
    res_inr = solve_photometric_stereo(
        inr,
        scene,
        SolverConfig(steps=80, lr=5e-3, shadow_steps=24),
        model_name="INRTest",
        verbose=False,
    )
    assert res_inr.metrics["height_rmse_m"] < res_inr.metrics["lola_baseline_rmse_m"] * 0.75
