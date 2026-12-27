"""Differentiable per-image geometric warp and radiometric gain calibrator.

Real lunar orbital stacks (LROC NAC, Chandrayaan-2 OHRC) suffer from:
1. Sub-pixel to multi-pixel pointing offsets & slight rotation/scale jitter
   relative to each other and to LOLA.
2. Per-orbit radiometric gain drift (calibration/exposure differences).

This module parameterizes per-image differentiable warps via `F.grid_sample`
plus multiplicative radiometric gains so images self-align automatically during
photometric stereo optimization.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def warp_images_batch(
    images: torch.Tensor,
    dx_px: torch.Tensor,
    dy_px: torch.Tensor,
    rot_rad: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiably warp a batch of images (N, H, W) by per-image pixel shift/rotation/scale.

    A positive `dx_px` shifts features to the right (+col); positive `dy_px` shifts
    features downward (+row).
    """
    N, H, W = images.shape
    device = images.device
    dtype = images.dtype

    if rot_rad is None:
        rot_rad = torch.zeros(N, device=device, dtype=dtype)
    if scale is None:
        scale = torch.ones(N, device=device, dtype=dtype)

    cos_r = torch.cos(rot_rad) / scale
    sin_r = torch.sin(rot_rad) / scale

    # Normalize pixel shifts to align_corners=True [-1, 1] grid coordinates
    tx = -dx_px * (2.0 / max(W - 1, 1))
    ty = -dy_px * (2.0 / max(H - 1, 1))

    # Build (N, 2, 3) inverse sampling affine matrices for affine_grid
    # Account for aspect ratio if H != W
    aspect = float(W) / float(H)
    row0 = torch.stack((cos_r, -sin_r / aspect, tx), dim=-1)
    row1 = torch.stack((sin_r * aspect, cos_r, ty), dim=-1)
    theta = torch.stack((row0, row1), dim=1)  # (N, 2, 3)

    grid = F.affine_grid(theta, size=(N, 1, H, W), align_corners=True)
    warped = F.grid_sample(
        images.unsqueeze(1),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[:, 0, :, :]
    return warped


class DifferentiableImageAligner(nn.Module):
    """Learnable per-image sub-pixel geometric warp and radiometric gain calibrator."""

    def __init__(
        self,
        num_images: int,
        learn_rotation: bool = True,
        learn_gain: bool = True,
        max_shift_px: float = 5.0,
        max_rot_deg: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_images = num_images
        self.learn_rotation = learn_rotation
        self.learn_gain = learn_gain
        self.max_shift_px = max_shift_px
        self.max_rot_rad = max_rot_deg * (math.pi / 180.0)

        # Unconstrained parameters initialized to identity (0 shift, 0 rot, 1.0 gain)
        self.raw_dx = nn.Parameter(torch.zeros(num_images))
        self.raw_dy = nn.Parameter(torch.zeros(num_images))
        if learn_rotation:
            self.raw_rot = nn.Parameter(torch.zeros(num_images))
        else:
            self.register_buffer("raw_rot", torch.zeros(num_images))

        if learn_gain:
            self.raw_log_gain = nn.Parameter(torch.zeros(num_images))
        else:
            self.register_buffer("raw_log_gain", torch.zeros(num_images))

    @property
    def dx_px(self) -> torch.Tensor:
        raw = self.max_shift_px * torch.tanh(self.raw_dx / max(self.max_shift_px, 1.0))
        return raw - raw.mean()

    @property
    def dy_px(self) -> torch.Tensor:
        raw = self.max_shift_px * torch.tanh(self.raw_dy / max(self.max_shift_px, 1.0))
        return raw - raw.mean()

    @property
    def rot_rad(self) -> torch.Tensor:
        if not self.learn_rotation:
            return self.raw_rot
        raw = self.max_rot_rad * torch.tanh(self.raw_rot)
        return raw - raw.mean()

    @property
    def gain(self) -> torch.Tensor:
        """Per-image multiplicative gain normalized to unit geometric mean (avoids albedo scale ambiguity)."""
        if not self.learn_gain:
            return torch.ones(self.num_images, device=self.raw_dx.device, dtype=self.raw_dx.dtype)
        # Zero-mean log gain prevents global gain * albedo degeneracy
        centered = self.raw_log_gain - self.raw_log_gain.mean()
        return torch.exp(torch.clamp(centered, -0.35, 0.35))

    def forward(self, rendered_images: torch.Tensor) -> torch.Tensor:
        """Warp and radiometrically scale rendered images into observed image frames."""
        warped = warp_images_batch(
            rendered_images,
            dx_px=self.dx_px,
            dy_px=self.dy_px,
            rot_rad=self.rot_rad,
        )
        return warped * self.gain.view(-1, 1, 1)

    def regularization_loss(self) -> torch.Tensor:
        """Mild prior anchoring mean shift near zero to prevent global drift from LOLA."""
        mean_shift = self.dx_px.mean() ** 2 + self.dy_px.mean() ** 2
        rot_reg = (self.rot_rad ** 2).mean()
        return 0.05 * mean_shift + 0.1 * rot_reg
