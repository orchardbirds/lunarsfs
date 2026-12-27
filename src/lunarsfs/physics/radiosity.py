"""Differentiable Single-Bounce Crater Radiosity for Permanently Shadowed Regions (PSRs).

Inside lunar polar PSRs (e.g., Shackleton Crater imaged by NASA's ShadowCam),
direct sunlight is zero everywhere on the crater floor. Instead, secondary light
reflecting off the bright sunlit upper crater walls softly illuminates the dark
floor. Because the bounce irradiance depends differentiably on the floor's surface
normals, multi-azimuth polar observations let us reconstruct 3D micro-topography
and boulders INSIDE completely shadowed regions where direct SFS is blind.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.reflectance import lunar_lambert_reflectance
from lunarsfs.physics.shadows import compute_soft_visibility


def compute_single_bounce_radiance(
    height: torch.Tensor,
    normals: torch.Tensor,
    albedo: torch.Tensor,
    direct_radiance: torch.Tensor,
    pixel_scale: float = 0.5,
    emitter_grid: int = 16,
    bounce_gain: float = 1.0,
) -> torch.Tensor:
    """Compute differentiable 1-bounce secondary scattered radiance from sunlit walls.

    Downsamples the terrain into `emitter_grid x emitter_grid` area-emitting patches
    and evaluates the Lambertian radiosity form factor from every sunlit emitter patch
    to every receiver pixel (H, W). Fully differentiable w.r.t. receiver normals and heights.

    Args:
        height: Terrain heightfield (H, W) in meters.
        normals: Unit surface normals (H, W, 3) in (East, North, Up).
        albedo: Surface albedo (H, W).
        direct_radiance: Direct sunlit radiance (N, H, W) = R_dir * visibility.
        pixel_scale: Meters per pixel.
        emitter_grid: Resolution of coarse emitter patch grid (e.g., 16 -> 256 patches).
        bounce_gain: Radiometric scale factor (e.g., ShadowCam sensitivity gain).

    Returns:
        Secondary bounce radiance tensor of shape (N, H, W).
    """
    H, W = height.shape
    N = direct_radiance.shape[0]
    device = height.device
    dtype = height.dtype

    # Build 3D coordinates (East, North, Up) for every receiver pixel (H*W, 3)
    cols = torch.arange(W, device=device, dtype=dtype) * pixel_scale
    rows = -torch.arange(H, device=device, dtype=dtype) * pixel_scale  # +North = -row
    gy, gx = torch.meshgrid(rows, cols, indexing="ij")
    pos_recv = torch.stack((gx, gy, height), dim=-1)  # (H, W, 3)

    # Downsample positions, normals, and direct radiance to coarse emitter patches (E, E)
    E = min(emitter_grid, H, W)
    patch_area = (H * pixel_scale / E) * (W * pixel_scale / E)
    eps_dist2 = patch_area * 1.25  # prevents singularity when receiver == emitter patch

    pos_emit = F.adaptive_avg_pool2d(
        pos_recv.permute(2, 0, 1).unsqueeze(0), (E, E)
    )[0].permute(1, 2, 0).reshape(-1, 3)  # (M, 3)

    nrm_emit = F.adaptive_avg_pool2d(
        normals.permute(2, 0, 1).unsqueeze(0), (E, E)
    )[0].permute(1, 2, 0).reshape(-1, 3)
    nrm_emit = F.normalize(nrm_emit, p=2, dim=-1, eps=1e-6)  # (M, 3)

    rad_emit = F.adaptive_avg_pool2d(direct_radiance.unsqueeze(1), (E, E))[:, 0].reshape(N, -1)  # (N, M)

    # Pairwise vector from emitter j -> receiver i: shape (P, M, 3)
    P = H * W
    M = E * E
    p_i = pos_recv.reshape(P, 1, 3)
    p_j = pos_emit.reshape(1, M, 3)
    vec_ji = p_i - p_j  # points from emitter j to receiver i
    dist2 = (vec_ji * vec_ji).sum(dim=-1) + eps_dist2  # (P, M)
    dist = torch.sqrt(dist2)
    dir_ji = vec_ji / dist.unsqueeze(-1)  # unit vector j -> i

    # Cosine terms at emitter and receiver
    n_i = normals.reshape(P, 1, 3)
    n_j = nrm_emit.reshape(1, M, 3)
    cos_emit = torch.clamp((dir_ji * n_j).sum(dim=-1), min=0.0)   # emitter faces receiver
    cos_recv = torch.clamp((-dir_ji * n_i).sum(dim=-1), min=0.0)  # receiver faces emitter

    # Radiosity transfer kernel G_ij = (cos_emit * cos_recv * area) / (pi * dist^2)
    form_factor = (cos_emit * cos_recv) * (patch_area / math.pi) / dist2  # (P, M)

    # Secondary irradiance at receiver i for each illumination view N: (N, P) = (N, M) @ (M, P)
    irradiance = (rad_emit @ form_factor.t()).reshape(N, H, W)
    # Lambertian bounce reflectance off receiver soil
    return bounce_gain * albedo.unsqueeze(0) * irradiance


def render_psr_images(
    height: torch.Tensor,
    albedo: torch.Tensor,
    sun_vecs: torch.Tensor,
    view_vecs: torch.Tensor | None = None,
    pixel_scale: float = 0.5,
    shadow_steps: int = 48,
    shadow_softness: float = 35.0,
    emitter_grid: int = 16,
    bounce_gain: float = 1.0,
    shadowcam_boost: float = 1.0,
    clip_saturation: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable polar PSR renderer combining direct Lunar-Lambert + 1-bounce radiosity.

    When `shadowcam_boost > 1` (e.g., 25x–200x) and `clip_saturation` is set, this
    directly models high-sensitivity ShadowCam observations where sunlit walls saturate
    while dark PSR interiors show rich secondary-scattered relief!
    """
    if sun_vecs.ndim == 1:
        sun_vecs = sun_vecs.unsqueeze(0)
    if view_vecs is None:
        view_vecs = torch.tensor([0.0, 0.0, 1.0], device=height.device, dtype=height.dtype)
        view_vecs = view_vecs.unsqueeze(0).expand_as(sun_vecs)

    normals = height_to_normals(height, pixel_scale=pixel_scale)
    unshadowed = lunar_lambert_reflectance(normals, albedo, sun_vecs, view_vecs)
    visibility = compute_soft_visibility(
        height=height,
        sun_vecs=sun_vecs,
        pixel_scale=pixel_scale,
        max_steps=shadow_steps,
        softness=shadow_softness,
    )
    direct = unshadowed * visibility
    bounce = compute_single_bounce_radiance(
        height=height,
        normals=normals,
        albedo=albedo,
        direct_radiance=direct,
        pixel_scale=pixel_scale,
        emitter_grid=emitter_grid,
        bounce_gain=bounce_gain,
    )
    total = shadowcam_boost * (direct + bounce)
    if clip_saturation is not None:
        # Smooth saturation knee so gradients never explode on saturated sunlit walls
        total = clip_saturation * torch.tanh(total / clip_saturation)
    return total, normals, visibility
