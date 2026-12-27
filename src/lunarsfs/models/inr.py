"""Fourier-Feature Implicit Neural Representation (Coordinate MLP) for lunar SFS."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FourierINR(nn.Module):
    """Coordinate MLP with isotropic Fourier features and BARF-style frequency annealing.

    Maps normalized 2D coordinates (x, y) in [-1, 1]^2 -> (height_residual, albedo).
    Fourier frequencies are sorted by radial magnitude so coarse-to-fine training
    progressively unlocks fine spatial frequencies without axial grid bias.
    """

    def __init__(
        self,
        base_height: torch.Tensor,
        init_albedo: float = 0.12,
        num_frequencies: int = 96,
        max_freq_scale: float = 18.0,
        hidden_dim: int = 128,
        num_layers: int = 4,
        height_scale: float = 4.0,
        albedo_bounds: tuple[float, float] = (0.02, 0.45),
        seed: int = 0,
    ) -> None:
        super().__init__()
        H, W = base_height.shape
        self.H = H
        self.W = W
        self.height_scale = height_scale
        self.albedo_min, self.albedo_max = albedo_bounds
        self.num_frequencies = num_frequencies

        self.register_buffer("base_height", base_height.clone())

        # Precompute normalized 2D coordinate grid (H*W, 2) in [-1, 1]
        ys = torch.linspace(-1.0, 1.0, H, dtype=base_height.dtype)
        xs = torch.linspace(-1.0, 1.0, W, dtype=base_height.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)
        self.register_buffer("coords", coords)

        # Isotropic log-uniform radial frequencies sorted from coarse -> fine
        gen = torch.Generator().manual_seed(seed)
        angles = torch.rand(num_frequencies, generator=gen) * (2.0 * math.pi)
        radii = torch.exp(
            torch.linspace(math.log(0.75), math.log(max_freq_scale), num_frequencies)
        )
        # Small jitter for rich angular coverage
        radii = radii * (0.9 + 0.2 * torch.rand(num_frequencies, generator=gen))
        order = torch.argsort(radii)
        radii = radii[order]
        angles = angles[order]

        B = torch.stack((radii * torch.cos(angles), radii * torch.sin(angles)), dim=0)  # (2, F)
        self.register_buffer("B", B.to(base_height.dtype))

        # Normalized frequency rank in [0, 1] for coarse-to-fine masking
        freq_rank = torch.linspace(0.0, 1.0, num_frequencies, dtype=base_height.dtype)
        self.register_buffer("freq_rank", freq_rank)

        in_dim = 2 + 2 * num_frequencies
        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.SiLU())
            dim = hidden_dim
        self.trunk = nn.Sequential(*layers)

        # Separate light heads initialized near zero so training starts at LOLA prior
        self.head = nn.Linear(hidden_dim, 2)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

        norm_init = (init_albedo - self.albedo_min) / (self.albedo_max - self.albedo_min)
        norm_init = min(max(norm_init, 1e-4), 1.0 - 1e-4)
        self.albedo_bias = math.log(norm_init / (1.0 - norm_init))

    def _encode(self, progress: float) -> torch.Tensor:
        """Apply BARF-style coarse-to-fine cosine window over sorted Fourier features."""
        # Unlock frequencies from rank 0.15 up to 1.0 over the first 55% of training
        cutoff = 0.15 + min(progress / 0.55, 1.0) * 1.05
        band = 0.20
        t = torch.clamp((cutoff - self.freq_rank) / band, 0.0, 1.0)
        window = 0.5 * (1.0 - torch.cos(math.pi * t))  # (F,)

        proj = (2.0 * math.pi) * (self.coords @ self.B)  # (H*W, F)
        sin_feat = torch.sin(proj) * window.unsqueeze(0)
        cos_feat = torch.cos(proj) * window.unsqueeze(0)
        return torch.cat((self.coords, sin_feat, cos_feat), dim=-1)

    def forward(self, progress: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return predicted (height, albedo) tensors of shape (H, W)."""
        features = self._encode(progress)
        out = self.head(self.trunk(features)).view(self.H, self.W, 2)

        dz = self.height_scale * out[..., 0]
        raw_albedo = self.albedo_bias + out[..., 1]

        height = self.base_height + dz
        albedo = self.albedo_min + (self.albedo_max - self.albedo_min) * torch.sigmoid(raw_albedo)
        return height, albedo
