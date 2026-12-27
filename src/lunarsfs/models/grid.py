"""Multi-resolution learnable heightfield & albedo pyramid."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResHeightAlbedoGrid(nn.Module):
    """Explicit multi-scale 2D pyramid predicting height residual and surface albedo.

    Coarse levels recover broad crater bowls and slopes while fine levels sharpen
    into meter-scale boulders and crater rims. During training, finer pyramid
    levels are smoothly unlocked via `progress` in [0, 1] (coarse-to-fine).
    """

    def __init__(
        self,
        base_height: torch.Tensor,
        init_albedo: float = 0.12,
        min_res: int = 16,
        albedo_bounds: tuple[float, float] = (0.02, 0.45),
    ) -> None:
        super().__init__()
        H, W = base_height.shape
        self.H = H
        self.W = W
        self.albedo_min, self.albedo_max = albedo_bounds
        self.register_buffer("base_height", base_height.clone())

        # Build dyadic resolution schedule from min_res up to (H, W)
        resolutions: list[tuple[int, int]] = []
        r = min_res
        while r < min(H, W):
            resolutions.append((r, r))
            r *= 2
        resolutions.append((H, W))
        self.resolutions = resolutions

        # Learnable zero-initialized residual height grids at each scale
        self.height_levels = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, 1, rh, rw, dtype=base_height.dtype)) for rh, rw in resolutions]
        )

        # Multi-scale albedo parameterization initialized to init_albedo
        norm_init = (init_albedo - self.albedo_min) / (self.albedo_max - self.albedo_min)
        norm_init = min(max(norm_init, 1e-4), 1.0 - 1e-4)
        self.albedo_bias = math.log(norm_init / (1.0 - norm_init))

        self.albedo_levels = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, 1, rh, rw, dtype=base_height.dtype)) for rh, rw in resolutions]
        )

    def _level_weights(self, progress: float) -> list[float]:
        """Smoothly unlock fine pyramid levels over the first 50% of training."""
        n = len(self.resolutions)
        if n == 1:
            return [1.0]
        # Maps progress in [0, 0.5] to active level index in [0.5, n]
        active = 0.5 + min(progress / 0.5, 1.0) * (n - 0.5)
        weights: list[float] = []
        for idx in range(n):
            w = max(0.0, min(1.0, active - idx))
            # Smooth cosine ramp
            weights.append(0.5 * (1.0 - math.cos(math.pi * w)))
        return weights

    def forward(self, progress: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return predicted (height, albedo) tensors of shape (H, W)."""
        weights = self._level_weights(progress)

        dz = torch.zeros((self.H, self.W), device=self.base_height.device, dtype=self.base_height.dtype)
        raw_albedo = torch.full(
            (self.H, self.W),
            self.albedo_bias,
            device=self.base_height.device,
            dtype=self.base_height.dtype,
        )

        for w, h_grid, a_grid in zip(weights, self.height_levels, self.albedo_levels):
            if w <= 0.0:
                continue
            if h_grid.shape[-2:] == (self.H, self.W):
                h_up = h_grid[0, 0]
                a_up = a_grid[0, 0]
            else:
                h_up = F.interpolate(h_grid, size=(self.H, self.W), mode="bilinear", align_corners=True)[0, 0]
                a_up = F.interpolate(a_grid, size=(self.H, self.W), mode="bilinear", align_corners=True)[0, 0]
            dz = dz + w * h_up
            raw_albedo = raw_albedo + w * a_up

        height = self.base_height + dz
        albedo = self.albedo_min + (self.albedo_max - self.albedo_min) * torch.sigmoid(raw_albedo)
        return height, albedo
