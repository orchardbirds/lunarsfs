"""Differentiable lunar surface reflectance models (McEwen Lunar-Lambert & Lambertian)."""

from __future__ import annotations

import math

import torch

from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.shadows import compute_soft_visibility


def mcewen_phase_weight(phase_deg: torch.Tensor) -> torch.Tensor:
    """Empirical Lunar-Lambert phase partition function L(alpha) from McEwen (1991).

    Widely used in planetary photoclinometry (e.g., NASA Ames Stereo Pipeline) to
    blend Lommel-Seeliger lunar backscatter with Lambertian diffuse scattering.
    """
    a = phase_deg
    weight = 1.0 - 0.019 * a + 2.42e-4 * (a * a) - 1.46e-6 * (a * a * a)
    return torch.clamp(weight, 0.0, 1.0)


def lunar_lambert_reflectance(
    normals: torch.Tensor,
    albedo: torch.Tensor,
    sun_vecs: torch.Tensor,
    view_vecs: torch.Tensor,
) -> torch.Tensor:
    """Compute Lunar-Lambert radiance for N illumination/viewing geometries.

    Args:
        normals: Unit surface normals (H, W, 3) in (East, North, Up).
        albedo: Surface reflectance / albedo map (H, W).
        sun_vecs: Unit sun vectors (N, 3).
        view_vecs: Unit camera-to-surface viewing vectors (N, 3), pointing toward spacecraft.

    Returns:
        Predicted unshadowed radiance images of shape (N, H, W).
    """
    if sun_vecs.ndim == 1:
        sun_vecs = sun_vecs.unsqueeze(0)
    if view_vecs.ndim == 1:
        view_vecs = view_vecs.unsqueeze(0).expand_as(sun_vecs)

    # Dot products: (N, H, W)
    mu0 = torch.einsum("hwc,nc->nhw", normals, sun_vecs)
    mu = torch.einsum("hwc,nc->nhw", normals, view_vecs)

    lit_mask = (mu0 > 0.0).to(normals.dtype)
    mu0_pos = torch.clamp(mu0, min=0.0)
    mu_pos = torch.clamp(mu, min=1e-4)

    # Phase angle alpha between Sun and camera direction (N, 1, 1)
    cos_phase = torch.clamp((sun_vecs * view_vecs).sum(dim=-1), -1.0, 1.0)
    phase_deg = torch.acos(cos_phase) * (180.0 / math.pi)
    L = mcewen_phase_weight(phase_deg).view(-1, 1, 1)

    lommel_seeliger = 2.0 * mu0_pos / (mu0_pos + mu_pos + 1e-6)
    brdf = (1.0 - L) * mu0_pos + L * lommel_seeliger
    return albedo.unsqueeze(0) * brdf * lit_mask


def lambert_reflectance(
    normals: torch.Tensor,
    albedo: torch.Tensor,
    sun_vecs: torch.Tensor,
) -> torch.Tensor:
    """Simple Lambertian diffuse reflectance for ablation comparisons."""
    if sun_vecs.ndim == 1:
        sun_vecs = sun_vecs.unsqueeze(0)
    mu0 = torch.clamp(torch.einsum("hwc,nc->nhw", normals, sun_vecs), min=0.0)
    return albedo.unsqueeze(0) * mu0


def render_lunar_images(
    height: torch.Tensor,
    albedo: torch.Tensor,
    sun_vecs: torch.Tensor,
    view_vecs: torch.Tensor | None = None,
    pixel_scale: float = 0.5,
    reflectance_model: str = "lunar_lambert",
    use_shadows: bool = True,
    shadow_steps: int = 48,
    shadow_softness: float = 35.0,
    ambient: float = 0.008,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full differentiable forward renderer from heightfield + albedo to orbital images.

    Returns:
        images: (N, H, W) rendered radiance.
        normals: (H, W, 3) unit surface normals.
        visibility: (N, H, W) solar visibility masks in [0, 1].
    """
    if sun_vecs.ndim == 1:
        sun_vecs = sun_vecs.unsqueeze(0)
    if view_vecs is None:
        # Default nadir-looking orbital camera (pointing straight Up toward spacecraft)
        view_vecs = torch.tensor([0.0, 0.0, 1.0], device=height.device, dtype=height.dtype)
        view_vecs = view_vecs.unsqueeze(0).expand_as(sun_vecs)

    normals = height_to_normals(height, pixel_scale=pixel_scale)

    if reflectance_model == "lunar_lambert":
        radiance = lunar_lambert_reflectance(normals, albedo, sun_vecs, view_vecs)
    elif reflectance_model == "lambert":
        radiance = lambert_reflectance(normals, albedo, sun_vecs)
    else:
        raise ValueError(f"Unknown reflectance_model: {reflectance_model!r}")

    if use_shadows:
        visibility = compute_soft_visibility(
            height=height,
            sun_vecs=sun_vecs,
            pixel_scale=pixel_scale,
            max_steps=shadow_steps,
            softness=shadow_softness,
        )
    else:
        visibility = torch.ones_like(radiance)

    # Small ambient bounce term models faint secondary scattering off crater walls
    images = radiance * visibility + ambient * albedo.unsqueeze(0) * (1.0 - visibility)
    return images, normals, visibility
