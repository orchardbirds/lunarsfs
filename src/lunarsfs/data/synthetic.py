"""Procedural synthetic lunar terrain & multi-illumination image generator.

Creates realistic lunar micro-topography at LROC NAC scale (0.5 m/px):
- Gently undulating mare slope + power-law regolith roughness
- Simple bowl-shaped impact craters with raised ejecta rims & bright ejecta rays
- Meter-scale surface boulders casting sharp shadows at low solar elevation
- Spatially varying soil & boulder albedo (testing true albedo/slope separation)
- Simulated coarse LOLA laser altimetry prior (~10-15 m effective resolution)
- Train and held-out test illumination geometries for strict relighting validation
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from lunarsfs.models.alignment import warp_images_batch
from lunarsfs.physics.normals import sun_vector_from_az_el
from lunarsfs.physics.reflectance import render_lunar_images


@dataclass
class SyntheticLunarScene:
    """Container for a synthetic lunar photometric stereo benchmark."""

    height_gt: torch.Tensor          # (H, W) meters
    albedo_gt: torch.Tensor          # (H, W) reflectance in ~[0.06, 0.25]
    height_lola: torch.Tensor        # (H, W) coarse noisy LOLA elevation prior
    pixel_scale: float               # meters / pixel
    train_images: torch.Tensor       # (N_train, H, W)
    train_sun_vecs: torch.Tensor     # (N_train, 3)
    train_view_vecs: torch.Tensor    # (N_train, 3)
    train_sun_az_el: list[tuple[float, float]]
    test_images: torch.Tensor        # (N_test, H, W)
    test_sun_vecs: torch.Tensor      # (N_test, 3)
    test_view_vecs: torch.Tensor     # (N_test, 3)
    test_sun_az_el: list[tuple[float, float]]
    boulder_mask: torch.Tensor       # (H, W) bool mask over meter-scale boulders
    true_shift_dx_px: torch.Tensor   # (N_train,) ground-truth x shift in pixels
    true_shift_dy_px: torch.Tensor   # (N_train,) ground-truth y shift in pixels
    true_rot_rad: torch.Tensor       # (N_train,) ground-truth rotation jitter in rad
    true_gain: torch.Tensor          # (N_train,) ground-truth radiometric gain factor


def _fractal_noise_2d(size: int, rng: np.random.Generator, beta: float = 2.6) -> np.ndarray:
    """Generate isotropic 1/f^beta fractal terrain noise via FFT."""
    freqs = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(freqs, freqs, indexing="ij")
    radius = np.sqrt(fx * fx + fy * fy)
    radius[0, 0] = 1.0
    amplitude = radius ** (-beta / 2.0)
    amplitude[0, 0] = 0.0

    phases = rng.uniform(0.0, 2.0 * math.pi, size=(size, size))
    spectrum = amplitude * np.exp(1j * phases)
    field = np.fft.ifft2(spectrum).real
    field = (field - field.mean()) / (field.std() + 1e-8)
    return field.astype(np.float32)


def _add_crater(
    height: np.ndarray,
    albedo: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    cy: float,
    cx: float,
    radius_m: float,
    depth_ratio: float = 0.20,
    rim_ratio: float = 0.045,
    bright_ejecta: float = 0.0,
    rng: np.random.Generator | None = None,
) -> None:
    """Stamp a realistic simple lunar impact crater with raised ejecta rim."""
    dy = yy - cy
    dx = xx - cx
    r = np.sqrt(dx * dx + dy * dy)
    rn = r / radius_m

    depth = depth_ratio * (2.0 * radius_m)
    rim_h = rim_ratio * (2.0 * radius_m)

    # Parabolic bowl inside r <= R; smooth cubic/power-law rim decay outside
    inside = rn <= 1.0
    bowl = np.zeros_like(height)
    bowl[inside] = -depth * (1.0 - rn[inside] ** 2) + rim_h * (rn[inside] ** 4)

    outside = ~inside
    rim = np.zeros_like(height)
    rim[outside] = rim_h * (rn[outside] ** -3.2) * np.exp(-0.35 * (rn[outside] - 1.0))

    height += bowl + rim

    if bright_ejecta > 0.0:
        theta = np.arctan2(dy, dx)
        ray_mod = 1.0
        if rng is not None:
            p1, p2 = rng.uniform(0, 2 * math.pi, size=2)
            ray_mod = 0.65 + 0.35 * np.cos(5.0 * theta + p1) * np.cos(3.0 * theta + p2)
            ray_mod = np.clip(ray_mod, 0.25, 1.3)
        ejecta = bright_ejecta * np.exp(-1.1 * np.maximum(rn - 0.85, 0.0)) * ray_mod
        albedo += ejecta * np.where(rn > 0.45, 1.0, 0.4)


def _gaussian_blur_2d(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable 2D Gaussian blur on (H, W) tensor (MPS-safe)."""
    radius = max(1, int(round(3.0 * sigma_px)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel_1d = torch.exp(-0.5 * (coords / sigma_px) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    k_h = kernel_1d.view(1, 1, 1, -1)
    k_v = kernel_1d.view(1, 1, -1, 1)

    t = x.unsqueeze(0).unsqueeze(0)
    t = F.pad(t, (radius, radius, 0, 0), mode="replicate")
    t = F.conv2d(t, k_h)
    t = F.pad(t, (0, 0, radius, radius), mode="replicate")
    t = F.conv2d(t, k_v)
    return t[0, 0]


def generate_synthetic_lunar_scene(
    size: int = 128,
    pixel_scale: float = 0.5,
    seed: int = 42,
    noise_std: float = 0.002,
    max_shift_px: float = 0.0,
    max_rot_deg: float = 0.0,
    gain_jitter: float = 0.0,
    outlier_frac: float = 0.0,
    device: torch.device | str = "cpu",
) -> SyntheticLunarScene:
    """Generate a synthetic lunar patch with craters, boulders, LOLA prior, and images.

    Optional Milestone-2 spacecraft degradations:
        max_shift_px: Uniform per-image horizontal pointing error in [-max_shift_px, +max_shift_px].
        max_rot_deg: Uniform per-image roll/rotation error in degrees.
        gain_jitter: Per-image multiplicative radiometric calibration drift (e.g., 0.08 = ±8%).
        outlier_frac: Fraction of pixels corrupted by cosmic-ray / hot-pixel spikes.
    """
    device = torch.device(device)
    rng = np.random.default_rng(seed)

    extent_m = size * pixel_scale
    coords_m = np.linspace(0.0, extent_m, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords_m, coords_m, indexing="ij")

    # 1. Background rolling mare terrain + power-law regolith roughness
    height = (
        1.8 * np.sin(2.0 * math.pi * xx / (1.8 * extent_m) + 0.4)
        + 1.3 * np.cos(2.0 * math.pi * yy / (1.5 * extent_m) - 0.3)
        + 0.45 * _fractal_noise_2d(size, rng, beta=2.7)
    ).astype(np.float32)

    # Realistic lunar mare-to-highland albedo baseline (~0.09 - 0.14)
    albedo = (
        0.115
        + 0.018 * np.sin(2.0 * math.pi * (0.6 * xx + 0.8 * yy) / extent_m)
        + 0.009 * _fractal_noise_2d(size, rng, beta=2.3)
    ).astype(np.float32)

    # 2. Primary fresh impact crater near center with bright ejecta blanket
    main_cy = extent_m * 0.48
    main_cx = extent_m * 0.52
    main_r = extent_m * 0.19
    _add_crater(
        height,
        albedo,
        yy,
        xx,
        cy=main_cy,
        cx=main_cx,
        radius_m=main_r,
        depth_ratio=0.19,
        rim_ratio=0.055,
        bright_ejecta=0.045,
        rng=rng,
    )

    # 3. Secondary craters of varying ages and diameters
    n_small_craters = 9
    for idx in range(n_small_craters):
        cy = float(rng.uniform(0.12 * extent_m, 0.88 * extent_m))
        cx = float(rng.uniform(0.12 * extent_m, 0.88 * extent_m))
        # Avoid stomping directly over the very center of the primary crater
        if math.hypot(cy - main_cy, cx - main_cx) < 0.75 * main_r:
            continue
        r_m = float(rng.uniform(0.04 * extent_m, 0.095 * extent_m))
        fresh = idx % 3 == 0
        _add_crater(
            height,
            albedo,
            yy,
            xx,
            cy=cy,
            cx=cx,
            radius_m=r_m,
            depth_ratio=0.18 if fresh else 0.12,
            rim_ratio=0.045 if fresh else 0.02,
            bright_ejecta=0.025 if fresh else 0.0,
            rng=rng,
        )

    # 4. Meter-scale boulders (mostly ejected around the primary crater rim)
    boulder_mask = np.zeros((size, size), dtype=bool)
    n_boulders = 14
    for b_idx in range(n_boulders):
        if b_idx < 9:
            angle = rng.uniform(0.0, 2.0 * math.pi)
            dist = rng.uniform(1.02 * main_r, 1.65 * main_r)
            cy = float(np.clip(main_cy + dist * math.sin(angle), 0.1 * extent_m, 0.9 * extent_m))
            cx = float(np.clip(main_cx + dist * math.cos(angle), 0.1 * extent_m, 0.9 * extent_m))
        else:
            cy = float(rng.uniform(0.12 * extent_m, 0.88 * extent_m))
            cx = float(rng.uniform(0.12 * extent_m, 0.88 * extent_m))

        rx = float(rng.uniform(1.0, 2.3))
        ry = float(rng.uniform(0.9, 2.1))
        bh = float(rng.uniform(1.0, 2.6))  # meters tall -> casts clear low-sun shadows
        rot = float(rng.uniform(0.0, math.pi))

        dx = xx - cx
        dy = yy - cy
        u = dx * math.cos(rot) + dy * math.sin(rot)
        v = -dx * math.sin(rot) + dy * math.cos(rot)
        q2 = (u / rx) ** 2 + (v / ry) ** 2
        inside = q2 < 1.0
        if not np.any(inside):
            continue

        # Smooth dome-like rock profile (rounded blocky shape)
        rock = np.zeros_like(height)
        rock[inside] = bh * np.power(1.0 - q2[inside], 0.65)
        height += rock
        boulder_mask |= inside

        # Boulders have distinct albedo (bright fresh rock or dark basalt)
        delta_alb = 0.045 if (b_idx % 2 == 0) else -0.028
        albedo[inside] += delta_alb * np.power(1.0 - q2[inside], 0.35)

    albedo = np.clip(albedo, 0.055, 0.26).astype(np.float32)

    height_gt = torch.from_numpy(height).to(device=device, dtype=torch.float32)
    albedo_gt = torch.from_numpy(albedo).to(device=device, dtype=torch.float32)
    boulder_mask_t = torch.from_numpy(boulder_mask).to(device=device)

    # 5. Simulate coarse LOLA prior (~10 m effective smoothing + slight height noise)
    lola_sigma_px = max(3.5, 5.5 / pixel_scale)
    lola_noise = torch.from_numpy(
        (0.12 * _fractal_noise_2d(size, rng, beta=3.2)).astype(np.float32)
    ).to(device)
    height_lola = _gaussian_blur_2d(height_gt, sigma_px=lola_sigma_px) + lola_noise

    # 6. Multi-illumination train & held-out test sun angles
    # Low-to-moderate sun elevations (14°-36°) typical of lunar mid-to-high latitudes
    train_sun_az_el: list[tuple[float, float]] = [
        (25.0, 18.0),
        (72.0, 26.0),
        (118.0, 15.0),
        (165.0, 32.0),
        (212.0, 20.0),
        (258.0, 14.0),
        (305.0, 28.0),
        (345.0, 36.0),
    ]
    test_sun_az_el: list[tuple[float, float]] = [
        (50.0, 16.0),
        (190.0, 24.0),
        (285.0, 19.0),
    ]

    train_sun_vecs = torch.stack(
        [sun_vector_from_az_el(az, el, device=device) for az, el in train_sun_az_el], dim=0
    )
    test_sun_vecs = torch.stack(
        [sun_vector_from_az_el(az, el, device=device) for az, el in test_sun_az_el], dim=0
    )

    # Slightly varied near-nadir orbital camera viewing vectors (within ~5 deg of nadir)
    def _make_view_vecs(n: int) -> torch.Tensor:
        tilts = rng.uniform(-0.07, 0.07, size=(n, 2)).astype(np.float32)
        vecs = np.concatenate([tilts, np.ones((n, 1), dtype=np.float32)], axis=-1)
        vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
        return torch.from_numpy(vecs).to(device=device)

    train_view_vecs = _make_view_vecs(len(train_sun_az_el))
    test_view_vecs = _make_view_vecs(len(test_sun_az_el))

    # Render ground-truth images with physically crisp solar-disk penumbra (softness=160)
    with torch.no_grad():
        train_clean, _, _ = render_lunar_images(
            height_gt,
            albedo_gt,
            train_sun_vecs,
            train_view_vecs,
            pixel_scale=pixel_scale,
            use_shadows=True,
            shadow_steps=max(48, size // 2),
            shadow_softness=160.0,
        )
        test_clean, _, _ = render_lunar_images(
            height_gt,
            albedo_gt,
            test_sun_vecs,
            test_view_vecs,
            pixel_scale=pixel_scale,
            use_shadows=True,
            shadow_steps=max(48, size // 2),
            shadow_softness=160.0,
        )

    n_train = len(train_sun_az_el)

    # Optional realistic orbital pointing jitter & radiometric calibration drift
    if max_shift_px > 0.0:
        dx_np = rng.uniform(-max_shift_px, max_shift_px, size=n_train).astype(np.float32)
        dy_np = rng.uniform(-max_shift_px, max_shift_px, size=n_train).astype(np.float32)
        # Keep mean shift small so the canonical LOLA frame stays roughly centered
        dx_np -= dx_np.mean()
        dy_np -= dy_np.mean()
    else:
        dx_np = np.zeros(n_train, dtype=np.float32)
        dy_np = np.zeros(n_train, dtype=np.float32)

    if max_rot_deg > 0.0:
        rot_np = (rng.uniform(-max_rot_deg, max_rot_deg, size=n_train) * (math.pi / 180.0)).astype(
            np.float32
        )
    else:
        rot_np = np.zeros(n_train, dtype=np.float32)

    if gain_jitter > 0.0:
        log_g = rng.uniform(-gain_jitter, gain_jitter, size=n_train).astype(np.float32)
        log_g -= log_g.mean()
        gain_np = np.exp(log_g).astype(np.float32)
    else:
        gain_np = np.ones(n_train, dtype=np.float32)

    true_dx = torch.from_numpy(dx_np).to(device=device)
    true_dy = torch.from_numpy(dy_np).to(device=device)
    true_rot = torch.from_numpy(rot_np).to(device=device)
    true_gain = torch.from_numpy(gain_np).to(device=device)

    with torch.no_grad():
        if max_shift_px > 0.0 or max_rot_deg > 0.0:
            train_obs = warp_images_batch(train_clean, true_dx, true_dy, rot_rad=true_rot)
        else:
            train_obs = train_clean.clone()
        train_obs = train_obs * true_gain.view(-1, 1, 1)

    if noise_std > 0.0:
        gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
        noise = torch.randn(train_obs.shape, generator=gen, dtype=torch.float32).to(device)
        train_obs = torch.clamp(train_obs + noise_std * noise, min=0.0)

    if outlier_frac > 0.0:
        gen_o = torch.Generator(device="cpu").manual_seed(seed + 2000)
        mask = torch.rand(train_obs.shape, generator=gen_o) < outlier_frac
        spikes = torch.rand(train_obs.shape, generator=gen_o) * 0.25
        train_obs = torch.where(mask.to(device), spikes.to(device), train_obs)

    return SyntheticLunarScene(
        height_gt=height_gt,
        albedo_gt=albedo_gt,
        height_lola=height_lola,
        pixel_scale=pixel_scale,
        train_images=train_obs,
        train_sun_vecs=train_sun_vecs,
        train_view_vecs=train_view_vecs,
        train_sun_az_el=train_sun_az_el,
        test_images=test_clean,
        test_sun_vecs=test_sun_vecs,
        test_view_vecs=test_view_vecs,
        test_sun_az_el=test_sun_az_el,
        boulder_mask=boulder_mask_t,
        true_shift_dx_px=true_dx,
        true_shift_dy_px=true_dy,
        true_rot_rad=true_rot,
        true_gain=true_gain,
    )
