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


def hapke_reflectance(
    normals: torch.Tensor,
    single_scattering_albedo: torch.Tensor,
    sun_vecs: torch.Tensor,
    view_vecs: torch.Tensor,
    b_hg: float = -0.32,
    c_hg: float = 0.25,
    b0_opp: float = 1.0,
    h_opp: float = 0.06,
    roughness_deg: float | torch.Tensor = 18.0,
) -> torch.Tensor:
    """Differentiable Hapke (1981/1993/2012) lunar regolith bidirectional reflectance model (I/F).

    Models:
      1. Single-scattering albedo w(x, y) in (0, 1)
      2. Double Henyey-Greenstein phase function P(g) (lunar backscattering)
      3. Shadow-hiding opposition surge B(g) = B0 / (1 + tan(g/2) / h)
      4. Chandrasekhar multiple-scattering H-functions H(mu0, w) * H(mu, w) - 1
      5. Smooth macroscopic surface roughness tilt correction (theta_bar) at grazing angles.

    Fully differentiable w.r.t. surface normals (height), single_scattering_albedo, and roughness_deg.
    """
    if sun_vecs.ndim == 1:
        sun_vecs = sun_vecs.unsqueeze(0)
    if view_vecs.ndim == 1:
        view_vecs = view_vecs.unsqueeze(0).expand_as(sun_vecs)

    mu0_raw = torch.einsum("hwc,nc->nhw", normals, sun_vecs)
    mu_raw = torch.einsum("hwc,nc->nhw", normals, view_vecs)
    lit_mask = (mu0_raw > 0.0).to(normals.dtype)
    mu0 = torch.clamp(mu0_raw, min=1e-4)
    mu = torch.clamp(mu_raw, min=1e-4)

    # Differentiable macroscopic roughness effective incidence/emission cosines (Hapke 1984 smooth approx)
    theta_rad = (
        roughness_deg * (math.pi / 180.0)
        if isinstance(roughness_deg, torch.Tensor)
        else torch.tensor(float(roughness_deg) * (math.pi / 180.0), device=normals.device, dtype=normals.dtype)
    )
    tan_th = torch.tan(torch.clamp(theta_rad, 0.0, 0.9))
    chi = torch.rsqrt(1.0 + math.pi * tan_th * tan_th)
    # Effective tilted facet cosines smoothly raise grazing mu0/mu toward rough-facet averages
    sin_i = torch.sqrt(torch.clamp(1.0 - mu0 * mu0, min=1e-6))
    sin_e = torch.sqrt(torch.clamp(1.0 - mu * mu, min=1e-6))
    mu0_e = chi * (mu0 + sin_i * tan_th * torch.exp(-1.0 / (math.pi * tan_th * torch.clamp(sin_i / mu0, min=1e-4) + 1e-4)) / math.sqrt(math.pi))
    mu_e = chi * (mu + sin_e * tan_th * torch.exp(-1.0 / (math.pi * tan_th * torch.clamp(sin_e / mu, min=1e-4) + 1e-4)) / math.sqrt(math.pi))
    mu0_e = torch.clamp(mu0_e, min=1e-4, max=1.0)
    mu_e = torch.clamp(mu_e, min=1e-4, max=1.0)

    # Phase angle g in radians: (N, 1, 1)
    cos_g = torch.clamp((sun_vecs * view_vecs).sum(dim=-1), -1.0, 1.0)
    g_rad = torch.acos(cos_g).view(-1, 1, 1)

    # Double Henyey-Greenstein phase function (default backscattering lunar regolith)
    b2 = b_hg * b_hg
    p_back = (1.0 - b2) / torch.pow(1.0 + 2.0 * b_hg * cos_g.view(-1, 1, 1) + b2, 1.5)
    p_fwd = (1.0 - b2) / torch.pow(1.0 - 2.0 * b_hg * cos_g.view(-1, 1, 1) + b2, 1.5)
    phase_fn = (1.0 - c_hg) * p_back + c_hg * p_fwd

    # Shadow-hiding opposition surge B(g)
    opp = b0_opp / (1.0 + torch.tan(0.5 * g_rad) / max(h_opp, 1e-4))

    # Chandrasekhar H-function approximation H(x, w)
    w = torch.clamp(single_scattering_albedo, 0.01, 0.98).unsqueeze(0)
    gamma = torch.sqrt(1.0 - w)
    h_mu0 = (1.0 + 2.0 * mu0_e) / (1.0 + 2.0 * gamma * mu0_e)
    h_mu = (1.0 + 2.0 * mu_e) / (1.0 + 2.0 * gamma * mu_e)

    # Radiance factor I/F = (w / 4) * (mu0_e / (mu0_e + mu_e)) * [(1 + B(g))*P(g) + H(mu0_e)*H(mu_e) - 1]
    lommel = mu0_e / (mu0_e + mu_e + 1e-6)
    rad_factor = 0.25 * w * lommel * ((1.0 + opp) * phase_fn + h_mu0 * h_mu - 1.0)
    return torch.clamp(rad_factor, min=0.0) * lit_mask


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
    roughness_deg: float | torch.Tensor = 18.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full differentiable forward renderer from heightfield + albedo to orbital images.

    Supports `reflectance_model` in `{"lunar_lambert", "hapke", "lambert"}`.
    """
    if sun_vecs.ndim == 1:
        sun_vecs = sun_vecs.unsqueeze(0)
    if view_vecs is None:
        view_vecs = torch.tensor([0.0, 0.0, 1.0], device=height.device, dtype=height.dtype)
        view_vecs = view_vecs.unsqueeze(0).expand_as(sun_vecs)

    normals = height_to_normals(height, pixel_scale=pixel_scale)

    if reflectance_model == "lunar_lambert":
        radiance = lunar_lambert_reflectance(normals, albedo, sun_vecs, view_vecs)
    elif reflectance_model == "hapke":
        # Map nominal reflectance albedo (~0.12) to Hapke single-scattering albedo w (~2.5x)
        w_ssa = torch.clamp(albedo * 2.5, 0.02, 0.96)
        radiance = hapke_reflectance(normals, w_ssa, sun_vecs, view_vecs, roughness_deg=roughness_deg)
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
