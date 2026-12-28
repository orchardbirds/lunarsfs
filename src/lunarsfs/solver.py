"""Physics-informed photometric stereo solver with self-calibration and validation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from lunarsfs.data.synthetic import SyntheticLunarScene, _gaussian_blur_2d
from lunarsfs.models.alignment import DifferentiableImageAligner
from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.reflectance import render_lunar_images


@dataclass
class SolverConfig:
    """Hyperparameters for differentiable lunar photometric stereo."""

    steps: int = 450
    lr: float = 1.5e-2
    weight_photo: float = 1.0
    weight_lola: float = 0.08
    weight_albedo_tv: float = 0.015
    weight_height_smooth: float = 0.002
    shadow_steps: int = 48
    shadow_softness_start: float = 18.0
    shadow_softness_end: float = 120.0
    use_shadows: bool = True
    reflectance_model: str = "lunar_lambert"
    lola_sigma_m: float = 5.5
    log_every: int = 90
    # Milestone 2: self-calibrating geometric alignment & radiometric gain recovery
    learn_alignment: bool = False
    learn_rotation: bool = True
    learn_gain: bool = True
    align_lr: float = 3e-2
    weight_align_reg: float = 1e-3
    photo_huber_beta: float = 0.008
    border_margin_px: int = 4


@dataclass
class ReconstructionResult:
    """Outputs, training history, alignment parameters, and quantitative validation metrics."""

    model_name: str
    height_pred: torch.Tensor
    albedo_pred: torch.Tensor
    relight_pred: torch.Tensor
    elapsed_sec: float
    history: dict[str, list[float]] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    pred_shift_dx_px: torch.Tensor | None = None
    pred_shift_dy_px: torch.Tensor | None = None
    pred_rot_rad: torch.Tensor | None = None
    pred_gain: torch.Tensor | None = None


def _charbonnier_tv(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Edge-preserving Charbonnier Total Variation loss."""
    dx = x[:, 1:] - x[:, :-1]
    dy = x[1:, :] - x[:-1, :]
    return torch.sqrt(dx * dx + eps * eps).mean() + torch.sqrt(dy * dy + eps * eps).mean()


def _laplacian_smoothness(x: torch.Tensor) -> torch.Tensor:
    """Mild second-order smoothness regularizer to suppress single-pixel noise."""
    d2x = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    d2y = x[2:, :] - 2.0 * x[1:-1, :] + x[:-2, :]
    return (d2x * d2x).mean() + (d2y * d2y).mean()


@torch.no_grad()
def evaluate_reconstruction(
    scene: SyntheticLunarScene,
    height_pred: torch.Tensor,
    albedo_pred: torch.Tensor,
    shadow_steps: int = 48,
    aligner: DifferentiableImageAligner | None = None,
    reflectance_model: str = "lunar_lambert",
) -> tuple[dict[str, float], torch.Tensor]:
    """Compute physical 3D accuracy, alignment recovery, and held-out relighting metrics."""
    b = 4
    h_gt = scene.height_gt[b:-b, b:-b]
    h_pr = height_pred[b:-b, b:-b]
    h_lola = scene.height_lola[b:-b, b:-b]
    a_gt = scene.albedo_gt[b:-b, b:-b]
    a_pr = albedo_pred[b:-b, b:-b]
    bmask = scene.boulder_mask[b:-b, b:-b]

    h_err = h_pr - h_gt
    h_err_centered = h_err - h_err.mean()
    lola_err = h_lola - h_gt

    height_rmse = float(torch.sqrt((h_err * h_err).mean()).item())
    height_rel_rmse = float(torch.sqrt((h_err_centered * h_err_centered).mean()).item())
    lola_rmse = float(torch.sqrt((lola_err * lola_err).mean()).item())

    if bmask.any():
        boulder_rmse = float(torch.sqrt((h_err[bmask] ** 2).mean()).item())
        boulder_lola_rmse = float(torch.sqrt((lola_err[bmask] ** 2).mean()).item())
    else:
        boulder_rmse = height_rmse
        boulder_lola_rmse = lola_rmse

    # Surface normal angular error in degrees
    n_gt = height_to_normals(scene.height_gt, pixel_scale=scene.pixel_scale)[b:-b, b:-b]
    n_pr = height_to_normals(height_pred, pixel_scale=scene.pixel_scale)[b:-b, b:-b]
    cos_ang = torch.clamp((n_gt * n_pr).sum(dim=-1), -1.0, 1.0)
    normal_mae_deg = float((torch.acos(cos_ang) * (180.0 / math.pi)).mean().item())

    albedo_rmse = float(torch.sqrt(((a_pr - a_gt) ** 2).mean()).item())

    # Held-out sun-angle relighting check (strict physical generalization test)
    relight_pred, _, _ = render_lunar_images(
        height_pred,
        albedo_pred,
        scene.test_sun_vecs,
        scene.test_view_vecs,
        pixel_scale=scene.pixel_scale,
        reflectance_model=reflectance_model,
        use_shadows=True,
        shadow_steps=max(shadow_steps, scene.height_gt.shape[0] // 2),
        shadow_softness=160.0,
    )
    rel_diff = relight_pred[:, b:-b, b:-b] - scene.test_images[:, b:-b, b:-b]
    relight_mse = float((rel_diff * rel_diff).mean().item())
    relight_rmse = math.sqrt(relight_mse)
    data_peak = float(scene.test_images.max().item())
    relight_psnr = 10.0 * math.log10((data_peak * data_peak) / max(relight_mse, 1e-10))

    improvement_pct = 100.0 * (1.0 - height_rmse / max(lola_rmse, 1e-8))
    boulder_improvement_pct = 100.0 * (1.0 - boulder_rmse / max(boulder_lola_rmse, 1e-8))

    # Alignment & radiometric calibration recovery metrics
    init_shift_rmse = float(
        torch.sqrt((scene.true_shift_dx_px ** 2 + scene.true_shift_dy_px ** 2).mean()).item()
    )
    init_gain_rmse = float(torch.sqrt(((scene.true_gain - 1.0) ** 2).mean()).item())
    if aligner is not None:
        # Measure relative pairwise shift error (invariant to tiny global sub-pixel frame shift)
        dx_err = aligner.dx_px - scene.true_shift_dx_px
        dy_err = aligner.dy_px - scene.true_shift_dy_px
        dx_err_rel = dx_err - dx_err.mean()
        dy_err_rel = dy_err - dy_err.mean()
        final_shift_rmse = float(torch.sqrt((dx_err_rel ** 2 + dy_err_rel ** 2).mean()).item())
        final_abs_shift_rmse = float(torch.sqrt((dx_err ** 2 + dy_err ** 2).mean()).item())
        final_rot_rmse_deg = float(
            (torch.sqrt(((aligner.rot_rad - scene.true_rot_rad) ** 2).mean()) * (180.0 / math.pi)).item()
        )
        final_gain_rmse = float(torch.sqrt(((aligner.gain - scene.true_gain) ** 2).mean()).item())
    else:
        final_shift_rmse = init_shift_rmse
        final_abs_shift_rmse = init_shift_rmse
        final_rot_rmse_deg = float(
            (torch.sqrt((scene.true_rot_rad ** 2).mean()) * (180.0 / math.pi)).item()
        )
        final_gain_rmse = init_gain_rmse

    metrics = {
        "height_rmse_m": height_rmse,
        "height_rel_rmse_m": height_rel_rmse,
        "lola_baseline_rmse_m": lola_rmse,
        "height_improvement_pct": improvement_pct,
        "boulder_rmse_m": boulder_rmse,
        "boulder_lola_rmse_m": boulder_lola_rmse,
        "boulder_improvement_pct": boulder_improvement_pct,
        "normal_mae_deg": normal_mae_deg,
        "albedo_rmse": albedo_rmse,
        "relight_rmse": relight_rmse,
        "relight_psnr_db": relight_psnr,
        "init_shift_rmse_px": init_shift_rmse,
        "final_shift_rmse_px": final_shift_rmse,
        "final_abs_shift_rmse_px": final_abs_shift_rmse,
        "final_rot_rmse_deg": final_rot_rmse_deg,
        "init_gain_rmse": init_gain_rmse,
        "final_gain_rmse": final_gain_rmse,
    }
    return metrics, relight_pred


def solve_photometric_stereo(
    model: nn.Module,
    scene: SyntheticLunarScene,
    config: SolverConfig,
    model_name: str = "model",
    image_weights: torch.Tensor | None = None,
    lola_prior: torch.Tensor | None = None,
    verbose: bool = True,
) -> ReconstructionResult:
    """Optimize a differentiable terrain model (and optional image aligner) on lunar images."""
    device = scene.height_gt.device
    model = model.to(device)
    lola_target = scene.height_lola if lola_prior is None else lola_prior.to(device)

    n_views = scene.train_images.shape[0]
    if image_weights is None:
        weights_t = torch.ones(n_views, device=device, dtype=scene.train_images.dtype)
    else:
        weights_t = image_weights.to(device=device, dtype=scene.train_images.dtype)
        weights_t = weights_t * (n_views / (weights_t.sum() + 1e-8))

    aligner: DifferentiableImageAligner | None = None
    param_groups = [{"params": list(model.parameters()), "lr": config.lr}]
    if config.learn_alignment:
        aligner = DifferentiableImageAligner(
            num_images=n_views,
            learn_rotation=config.learn_rotation,
            learn_gain=config.learn_gain,
        ).to(device)
        param_groups.append({"params": list(aligner.parameters()), "lr": config.align_lr})

    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.steps, eta_min=min(config.lr, config.align_lr) * 0.05
    )

    lola_sigma_px = max(3.5, config.lola_sigma_m / scene.pixel_scale)
    m = config.border_margin_px
    history: dict[str, list[float]] = {
        "step": [],
        "loss_total": [],
        "loss_photo": [],
        "loss_lola": [],
        "height_rmse_m": [],
        "shift_rmse_px": [],
    }

    t0 = time.perf_counter()
    for step in range(1, config.steps + 1):
        progress = step / config.steps
        optimizer.zero_grad(set_to_none=True)

        height_pred, albedo_pred = model(progress=progress)

        # Anneal shadow sigmoid sharpness from smooth (early) -> physically crisp (late)
        softness = config.shadow_softness_start + (
            config.shadow_softness_end - config.shadow_softness_start
        ) * (progress ** 1.2)

        pred_images, _, _ = render_lunar_images(
            height_pred,
            albedo_pred,
            scene.train_sun_vecs,
            scene.train_view_vecs,
            pixel_scale=scene.pixel_scale,
            reflectance_model=config.reflectance_model,
            use_shadows=config.use_shadows,
            shadow_steps=config.shadow_steps,
            shadow_softness=softness,
        )

        if aligner is not None:
            pred_obs = aligner(pred_images)
        else:
            pred_obs = pred_images

        # Weighted robust Huber photometric loss over valid interior region
        if m > 0:
            per_px = F.smooth_l1_loss(
                pred_obs[:, m:-m, m:-m],
                scene.train_images[:, m:-m, m:-m],
                beta=config.photo_huber_beta,
                reduction="none",
            )
        else:
            per_px = F.smooth_l1_loss(
                pred_obs,
                scene.train_images,
                beta=config.photo_huber_beta,
                reduction="none",
            )
        loss_photo = (per_px.mean(dim=(1, 2)) * weights_t).mean()

        # Low-frequency LOLA anchoring: constrain broad slopes without suppressing fine detail
        height_lowpass = _gaussian_blur_2d(height_pred, sigma_px=lola_sigma_px)
        loss_lola = F.mse_loss(height_lowpass, lola_target)

        # Edge-preserving albedo TV helps break albedo-vs-slope ambiguity
        loss_albedo_tv = _charbonnier_tv(albedo_pred)

        # Mild second-order height smoothness suppresses high-freq sensor noise
        dz = height_pred - lola_target
        loss_smooth = _laplacian_smoothness(dz)

        loss = (
            config.weight_photo * loss_photo
            + config.weight_lola * loss_lola
            + config.weight_albedo_tv * loss_albedo_tv
            + config.weight_height_smooth * loss_smooth
        )
        if aligner is not None:
            loss = loss + config.weight_align_reg * aligner.regularization_loss()

        loss.backward()
        all_params = list(model.parameters()) + (list(aligner.parameters()) if aligner is not None else [])
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=2.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 15 == 0 or step == config.steps:
            with torch.no_grad():
                b = 4
                rmse_now = float(
                    torch.sqrt(
                        ((height_pred[b:-b, b:-b] - scene.height_gt[b:-b, b:-b]) ** 2).mean()
                    ).item()
                )
                if aligner is not None:
                    dx_e = aligner.dx_px - scene.true_shift_dx_px
                    dy_e = aligner.dy_px - scene.true_shift_dy_px
                    shift_e = float(
                        torch.sqrt(((dx_e - dx_e.mean()) ** 2 + (dy_e - dy_e.mean()) ** 2).mean()).item()
                    )
                else:
                    shift_e = float(
                        torch.sqrt((scene.true_shift_dx_px ** 2 + scene.true_shift_dy_px ** 2).mean()).item()
                    )
            history["step"].append(float(step))
            history["loss_total"].append(float(loss.item()))
            history["loss_photo"].append(float(loss_photo.item()))
            history["loss_lola"].append(float(loss_lola.item()))
            history["height_rmse_m"].append(rmse_now)
            history["shift_rmse_px"].append(shift_e)

        if verbose and (step == 1 or step % config.log_every == 0 or step == config.steps):
            align_str = f", align_err={history['shift_rmse_px'][-1]:.2f}px" if aligner is not None else ""
            print(
                f"[{model_name}] step {step:4d}/{config.steps} | "
                f"loss={loss.item():.5f} (photo={loss_photo.item():.5f}{align_str}) | "
                f"height_RMSE={history['height_rmse_m'][-1]:.3f} m"
            )

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    with torch.no_grad():
        height_final, albedo_final = model(progress=1.0)
    metrics, relight_pred = evaluate_reconstruction(
        scene,
        height_final,
        albedo_final,
        shadow_steps=config.shadow_steps,
        aligner=aligner,
        reflectance_model=config.reflectance_model,
    )

    return ReconstructionResult(
        model_name=model_name,
        height_pred=height_final.detach(),
        albedo_pred=albedo_final.detach(),
        relight_pred=relight_pred.detach(),
        elapsed_sec=elapsed,
        history=history,
        metrics=metrics,
        pred_shift_dx_px=aligner.dx_px.detach() if aligner is not None else None,
        pred_shift_dy_px=aligner.dy_px.detach() if aligner is not None else None,
        pred_rot_rad=aligner.rot_rad.detach() if aligner is not None else None,
        pred_gain=aligner.gain.detach() if aligner is not None else None,
    )
