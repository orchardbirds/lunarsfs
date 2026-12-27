"""Differentiable surface normal and planetary illumination geometry utilities.

Coordinate convention:
- Image array shape is (H, W) with row increasing South and col increasing East.
- 3D vectors are in right-handed local tangent frame (East, North, Up):
  +x = East  (+col)
  +y = North (-row)
  +z = Up    (+height)
- Solar azimuth is degrees clockwise from North (0=N, 90=E, 180=S, 270=W).
- Solar elevation is degrees above the local horizon (0=horizon, 90=zenith).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def height_to_normals(height: torch.Tensor, pixel_scale: float = 0.5) -> torch.Tensor:
    """Compute differentiable unit surface normals (H, W, 3) in (East, North, Up).

    Uses central differences with replicate boundary padding so gradients flow
    cleanly to every height pixel without edge artifacts.
    """
    if height.ndim != 2:
        raise ValueError(f"Expected 2D height tensor (H, W), got shape {tuple(height.shape)}")

    h_pad = F.pad(height.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0, 0]

    # +col is East, +row is South (-North)
    dz_deast = (h_pad[1:-1, 2:] - h_pad[1:-1, :-2]) / (2.0 * pixel_scale)
    dz_dnorth = -(h_pad[2:, 1:-1] - h_pad[:-2, 1:-1]) / (2.0 * pixel_scale)

    ones = torch.ones_like(dz_deast)
    normals = torch.stack((-dz_deast, -dz_dnorth, ones), dim=-1)
    normals = F.normalize(normals, p=2, dim=-1, eps=1e-8)
    return normals


def sun_vector_from_az_el(
    azimuth_deg: float | torch.Tensor,
    elevation_deg: float | torch.Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert solar (azimuth_deg, elevation_deg) to unit (East, North, Up) vector(s)."""
    az = torch.as_tensor(azimuth_deg, device=device, dtype=dtype) * (math.pi / 180.0)
    el = torch.as_tensor(elevation_deg, device=device, dtype=dtype) * (math.pi / 180.0)

    cos_el = torch.cos(el)
    east = cos_el * torch.sin(az)
    north = cos_el * torch.cos(az)
    up = torch.sin(el)
    return torch.stack((east, north, up), dim=-1)
