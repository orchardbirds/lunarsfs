"""Permanently Shadowed Region (PSR) 3D reconstruction via differentiable 1-bounce radiosity.

Simulates ShadowCam-like polar crater observations where low-elevation sunlight (5°-6°)
never reaches the crater floor directly, illuminating it solely via secondary light
reflected off the opposite sunlit upper crater wall. Compares Direct-Only SFS (blind
in PSRs) against Differentiable Radiosity SFS (recovers hidden floor boulders & craters).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from lunarsfs.data.synthetic import _fractal_noise_2d, _gaussian_blur_2d
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.physics.normals import sun_vector_from_az_el
from lunarsfs.physics.radiosity import render_psr_images
from lunarsfs.physics.reflectance import render_lunar_images


@dataclass
class PolarPSRScene:
    """Synthetic polar crater with a verified 100% Permanently Shadowed Region floor."""

    height_gt: torch.Tensor       # (H, W) meters
    albedo_gt: torch.Tensor       # (H, W)
    height_lola: torch.Tensor     # (H, W) coarse LOLA prior (knows bowl, misses PSR boulders)
    psr_mask: torch.Tensor        # (H, W) bool: pixels NEVER directly lit in any view
    psr_interior_mask: torch.Tensor  # (H, W) bool: floor region containing hidden boulders/crater
    pixel_scale: float
    sun_vecs: torch.Tensor        # (N, 3)
    sun_az_el: list[tuple[float, float]]
    shadowcam_images: torch.Tensor  # (N, H, W) high-gain bounce-lit images (sunlit rim saturates)
    direct_visibility: torch.Tensor  # (N, H, W) direct solar visibility


@dataclass
class PSRBenchmarkResult:
    """Comparison of Direct-Only SFS vs Differentiable Radiosity SFS inside a PSR."""

    scene: PolarPSRScene
    height_direct: torch.Tensor
    height_radiosity: torch.Tensor
    albedo_radiosity: torch.Tensor
    metrics: dict[str, float]
    elapsed_sec: float


def generate_polar_psr_scene(
    size: int = 80,
    pixel_scale: float = 0.5,
    seed: int = 101,
    sun_elevation_deg: float = 6.0,
    shadowcam_boost: float = 180.0,
    clip_saturation: float = 1.0,
    noise_std: float = 0.002,
    device: torch.device | str = "cpu",
) -> PolarPSRScene:
    """Generate a deep polar crater whose floor is permanently shadowed across all 360° azimuths."""
    device = torch.device(device)
    rng = np.random.default_rng(seed)

    extent_m = size * pixel_scale
    coords = np.linspace(0.0, extent_m, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    cy = cx = 0.5 * extent_m

    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    R_crater = 0.36 * extent_m
    rn = r / R_crater

    # Deep polar bowl crater (steep walls reflect strong bounce light onto shadowed floor!)
    depth = 7.8
    rim_h = 1.4
    height = 0.12 * _fractal_noise_2d(size, rng, beta=2.8)
    inside = rn <= 1.0
    # Flat-ish floor with steep upper walls (Shackleton-like profile)
    wall_profile = np.power(np.clip(rn, 0.0, 1.0), 3.2)
    height[inside] += -depth * (1.0 - wall_profile[inside]) + rim_h * (rn[inside] ** 4)
    outside = ~inside
    height[outside] += rim_h * np.power(rn[outside], -3.0) * np.exp(-0.4 * (rn[outside] - 1.0))

    # Hidden features INSIDE the permanently shadowed crater floor (r < 0.52 * R_crater)
    hidden_features = np.zeros_like(height)
    # 1. Hidden floor boulders (1.0 - 2.0 m tall)
    boulder_specs = [
        (-0.22, -0.18, 2.0, 1.8, 1.75),
        (0.24, -0.12, 1.9, 1.6, 1.60),
        (-0.14, 0.25, 2.1, 1.7, 1.85),
        (0.20, 0.22, 1.7, 1.5, 1.45),
        (0.02, 0.02, 1.8, 1.8, 1.55),
    ]
    for ox, oy, rx, ry, bh in boulder_specs:
        bx = cx + ox * R_crater
        by = cy + oy * R_crater
        q2 = ((xx - bx) / rx) ** 2 + ((yy - by) / ry) ** 2
        m = q2 < 1.0
        hidden_features[m] += bh * np.power(1.0 - q2[m], 0.7)

    # 2. Small hidden secondary floor crater
    sc_x, sc_y, sc_r = cx - 0.02 * R_crater, cy - 0.26 * R_crater, 2.6
    sr = np.sqrt((xx - sc_x) ** 2 + (yy - sc_y) ** 2) / sc_r
    sm = sr <= 1.0
    hidden_features[sm] += -1.3 * (1.0 - sr[sm] ** 2)

    height_base_crater = height.copy()
    height_full = (height + hidden_features).astype(np.float32)

    # Slightly brighter upper walls (fresh slumping regolith like Shackleton!)
    albedo = (0.12 + 0.04 * np.exp(-((rn - 0.85) / 0.22) ** 2)).astype(np.float32)
    albedo = np.clip(albedo + 0.006 * _fractal_noise_2d(size, rng, beta=2.6), 0.08, 0.22)

    height_gt = torch.from_numpy(height_full).to(device=device)
    albedo_gt = torch.from_numpy(albedo).to(device=device)

    # Coarse LOLA prior knows the broad crater bowl/walls, NOT the hidden meter-scale floor features
    lola_sigma_px = max(3.5, 4.5 / pixel_scale)
    height_lola = _gaussian_blur_2d(
        torch.from_numpy(height_base_crater.astype(np.float32)).to(device=device),
        sigma_px=lola_sigma_px,
    )

    # 8 azimuths circling the polar horizon at low 6° elevation
    az_el = [(float(k * 45.0 + 15.0), sun_elevation_deg) for k in range(8)]
    sun_vecs = torch.stack([sun_vector_from_az_el(az, el, device=device) for az, el in az_el], dim=0)

    with torch.no_grad():
        imgs, _, vis = render_psr_images(
            height_gt,
            albedo_gt,
            sun_vecs,
            pixel_scale=pixel_scale,
            shadow_steps=max(40, size // 2),
            shadow_softness=140.0,
            emitter_grid=16,
            bounce_gain=1.0,
            shadowcam_boost=shadowcam_boost,
            clip_saturation=clip_saturation,
        )
        if noise_std > 0.0:
            gen = torch.Generator(device="cpu").manual_seed(seed + 77)
            imgs = torch.clamp(imgs + noise_std * torch.randn(imgs.shape, generator=gen).to(device), 0.0, clip_saturation)

    # True PSR mask: pixels that receive < 3% direct sunlight across ALL 8 sun azimuths
    psr_mask = vis.max(dim=0).values < 0.03
    psr_interior = psr_mask & (torch.from_numpy(r < 0.56 * R_crater).to(device=device))

    return PolarPSRScene(
        height_gt=height_gt,
        albedo_gt=albedo_gt,
        height_lola=height_lola,
        psr_mask=psr_mask,
        psr_interior_mask=psr_interior,
        pixel_scale=pixel_scale,
        sun_vecs=sun_vecs,
        sun_az_el=az_el,
        shadowcam_images=imgs,
        direct_visibility=vis,
    )


def solve_psr_benchmark(
    size: int = 80,
    steps: int = 220,
    seed: int = 101,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> PSRBenchmarkResult:
    """Run Direct-Only SFS vs Differentiable 1-Bounce Radiosity SFS inside a polar PSR."""
    device = torch.device(device)
    scene = generate_polar_psr_scene(size=size, seed=seed, device=device)
    shadow_steps = max(40, size // 2)
    lola_sigma_px = max(3.5, 4.5 / scene.pixel_scale)

    t0 = time.perf_counter()

    # 1. Direct-Only SFS Baseline (ignores secondary crater-wall bounce light)
    if verbose:
        psr_pct = 100.0 * float(scene.psr_mask.float().mean().item())
        print(f"Polar PSR scene ({size}x{size}, 0.5 m/px): {psr_pct:.1f}% permanently shadowed across all 8 azimuths.")
        print("\n--- Baseline: Direct-Only SFS (Blind Inside PSR) ---")

    model_dir = MultiResHeightAlbedoGrid(scene.height_lola, init_albedo=0.12).to(device)
    opt_dir = torch.optim.Adam(model_dir.parameters(), lr=0.04)
    for step in range(1, steps + 1):
        p = step / steps
        opt_dir.zero_grad(set_to_none=True)
        h_p, a_p = model_dir(progress=p)
        pred_d, _, _ = render_lunar_images(
            h_p, a_p, scene.sun_vecs, pixel_scale=scene.pixel_scale, shadow_steps=shadow_steps, shadow_softness=50.0
        )
        pred_sc = torch.tanh(180.0 * pred_d)
        loss = F.smooth_l1_loss(pred_sc, scene.shadowcam_images, beta=0.02) + 0.12 * F.mse_loss(
            _gaussian_blur_2d(h_p, lola_sigma_px), scene.height_lola
        )
        loss.backward()
        opt_dir.step()
    with torch.no_grad():
        h_direct, _ = model_dir(progress=1.0)

    # 2. Differentiable 1-Bounce Radiosity SFS (ShadowCam Physics Mode!)
    if verbose:
        print("\n--- Novel Method: Differentiable 1-Bounce Radiosity SFS (ShadowCam Mode) ---")

    model_rad = MultiResHeightAlbedoGrid(scene.height_lola, init_albedo=0.12).to(device)
    opt_rad = torch.optim.Adam(model_rad.parameters(), lr=0.045)
    sched_rad = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rad, T_max=steps, eta_min=0.003)

    # Weight the PSR interior higher so gradients focus on bounce-lit relief rather than saturated rims
    psr_w = torch.where(scene.psr_mask, 4.0, 0.5).unsqueeze(0)

    for step in range(1, steps + 1):
        p = step / steps
        opt_rad.zero_grad(set_to_none=True)
        h_p, a_p = model_rad(progress=p)
        softness = 25.0 + 115.0 * p

        pred_rad, _, _ = render_psr_images(
            h_p,
            a_p,
            scene.sun_vecs,
            pixel_scale=scene.pixel_scale,
            shadow_steps=shadow_steps,
            shadow_softness=softness,
            emitter_grid=16,
            bounce_gain=1.0,
            shadowcam_boost=180.0,
            clip_saturation=1.0,
        )
        loss_photo = (F.smooth_l1_loss(pred_rad, scene.shadowcam_images, beta=0.015, reduction="none") * psr_w).mean()
        loss_lola = F.mse_loss(_gaussian_blur_2d(h_p, lola_sigma_px), scene.height_lola)

        # Smoothness regularizer + anchor albedo slightly to reduce bounce albedo/slope ambiguity
        d2x = (h_p - scene.height_lola)[:, 2:] - 2 * (h_p - scene.height_lola)[:, 1:-1] + (h_p - scene.height_lola)[:, :-2]
        d2y = (h_p - scene.height_lola)[2:, :] - 2 * (h_p - scene.height_lola)[1:-1, :] + (h_p - scene.height_lola)[:-2, :]
        loss_smooth = (d2x * d2x).mean() + (d2y * d2y).mean()
        loss_alb_tv = (a_p[:, 1:] - a_p[:, :-1]).abs().mean() + (a_p[1:, :] - a_p[:-1, :]).abs().mean()

        loss = loss_photo + 0.08 * loss_lola + 0.002 * loss_smooth + 0.04 * loss_alb_tv
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_rad.parameters(), 2.0)
        opt_rad.step()
        sched_rad.step()

        if verbose and (step == 1 or step % max(1, steps // 4) == 0 or step == steps):
            with torch.no_grad():
                m = scene.psr_interior_mask
                err_psr = float(torch.sqrt(((h_p[m] - scene.height_gt[m]) ** 2).mean()).item())
            print(f"[RadiositySFS] step {step:4d}/{steps} | loss={loss.item():.5f} | PSR_floor_RMSE={err_psr:.3f} m")

    elapsed = time.perf_counter() - t0
    with torch.no_grad():
        h_rad, a_rad = model_rad(progress=1.0)
        m = scene.psr_interior_mask
        lola_psr_rmse = float(torch.sqrt(((scene.height_lola[m] - scene.height_gt[m]) ** 2).mean()).item())
        dir_psr_rmse = float(torch.sqrt(((h_direct[m] - scene.height_gt[m]) ** 2).mean()).item())
        rad_psr_rmse = float(torch.sqrt(((h_rad[m] - scene.height_gt[m]) ** 2).mean()).item())

        # Remove constant piston inside PSR to measure pure micro-topography recovery (boulders/crater)
        def _rel_rmse(pred: torch.Tensor) -> float:
            diff = pred[m] - scene.height_gt[m]
            diff = diff - diff.mean()
            return float(torch.sqrt((diff * diff).mean()).item())

        metrics = {
            "psr_area_pct": 100.0 * float(scene.psr_mask.float().mean().item()),
            "lola_psr_rmse_m": lola_psr_rmse,
            "direct_psr_rmse_m": dir_psr_rmse,
            "radiosity_psr_rmse_m": rad_psr_rmse,
            "lola_psr_rel_rmse_m": _rel_rmse(scene.height_lola),
            "direct_psr_rel_rmse_m": _rel_rmse(h_direct),
            "radiosity_psr_rel_rmse_m": _rel_rmse(h_rad),
            "psr_improvement_vs_direct_pct": 100.0 * (1.0 - rad_psr_rmse / max(dir_psr_rmse, 1e-8)),
        }

    return PSRBenchmarkResult(
        scene=scene,
        height_direct=h_direct.detach(),
        height_radiosity=h_rad.detach(),
        albedo_radiosity=a_rad.detach(),
        metrics=metrics,
        elapsed_sec=elapsed,
    )
