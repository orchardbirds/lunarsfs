"""Differentiable soft horizon-angle cast-shadow ray-marcher.

Binary cast shadows have zero gradient almost everywhere. By marching along each
solar ray with bilinear sampling (`grid_sample`) to find the maximum occluding
horizon slope and passing `(tan(el) - max_horizon_slope)` through a temperature-
controlled sigmoid, cast-shadow boundaries produce smooth gradients that pull
occluding crater rims and boulders toward their true heights.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_soft_visibility(
    height: torch.Tensor,
    sun_vecs: torch.Tensor,
    pixel_scale: float = 0.5,
    max_steps: int = 48,
    step_size_px: float = 1.0,
    softness: float = 35.0,
) -> torch.Tensor:
    """Compute differentiable solar visibility masks in [0, 1] for N sun directions.

    Args:
        height: Terrain heightfield (H, W) in meters.
        sun_vecs: Unit sun vectors (N, 3) in (East, North, Up).
        pixel_scale: Ground sampling distance in meters per pixel.
        max_steps: Number of ray-marching samples toward the Sun per pixel.
        step_size_px: Distance between consecutive samples in pixels.
        softness: Sigmoid sharpness in tan(elevation) units. Larger values produce
            sharper penumbrae (~150 approximates the 0.53 deg lunar solar disk).

    Returns:
        Visibility tensor of shape (N, H, W) in [0, 1].
    """
    if sun_vecs.ndim == 1:
        sun_vecs = sun_vecs.unsqueeze(0)

    H, W = height.shape
    N = sun_vecs.shape[0]
    device = height.device
    dtype = height.dtype

    # Base pixel coordinate grid (row, col)
    rows = torch.arange(H, device=device, dtype=dtype)
    cols = torch.arange(W, device=device, dtype=dtype)
    grid_row, grid_col = torch.meshgrid(rows, cols, indexing="ij")  # (H, W)

    # Sample distances along the ray: 1, 2, ..., max_steps
    steps_px = torch.arange(1, max_steps + 1, device=device, dtype=dtype) * step_size_px
    dists_m = (steps_px * pixel_scale).view(max_steps, 1, 1)  # (K, 1, 1)

    # Prepare heightfield batch of K views sharing memory via expand
    h_4d = height.unsqueeze(0).unsqueeze(0).expand(max_steps, 1, H, W)

    vis_list: list[torch.Tensor] = []
    scale_x = 2.0 / max(W - 1, 1)
    scale_y = 2.0 / max(H - 1, 1)

    for i in range(N):
        sx, sy, sz = sun_vecs[i, 0], sun_vecs[i, 1], sun_vecs[i, 2]
        horiz = torch.sqrt(sx * sx + sy * sy + 1e-12)
        tan_el = sz / horiz

        # Unit horizontal step in pixel coordinates (+col = East, +row = South = -North)
        dcol_px = (sx / horiz) * steps_px.view(max_steps, 1, 1)
        drow_px = -(sy / horiz) * steps_px.view(max_steps, 1, 1)

        sample_col = grid_col.unsqueeze(0) + dcol_px  # (K, H, W)
        sample_row = grid_row.unsqueeze(0) + drow_px  # (K, H, W)

        # Normalize to [-1, 1] for grid_sample(align_corners=True)
        norm_x = sample_col * scale_x - 1.0
        norm_y = sample_row * scale_y - 1.0
        sample_grid = torch.stack((norm_x, norm_y), dim=-1)  # (K, H, W, 2)

        sampled_h = F.grid_sample(
            h_4d,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0, :, :]  # (K, H, W)

        horizon_slopes = (sampled_h - height.unsqueeze(0)) / dists_m
        max_horizon_slope = horizon_slopes.amax(dim=0)  # (H, W)

        # Smooth visibility transition: 1 when tan_el > max_horizon_slope, 0 when occluded
        vis = torch.sigmoid(softness * (tan_el - max_horizon_slope))
        vis_list.append(vis)

    return torch.stack(vis_list, dim=0)
