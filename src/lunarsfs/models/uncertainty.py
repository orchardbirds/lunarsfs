"""Bayesian Bootstrap Deep Ensemble for calibrated lunar elevation uncertainty."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from lunarsfs.solver import (
    ReconstructionResult,
    SolverConfig,
    evaluate_reconstruction,
    solve_photometric_stereo,
)

if TYPE_CHECKING:
    from lunarsfs.data.synthetic import SyntheticLunarScene


@dataclass
class EnsembleUQResult:
    """Aggregated ensemble mean, per-pixel elevation uncertainty, and UQ calibration metrics."""

    model_name: str
    height_mean: torch.Tensor        # (H, W) meters
    height_std: torch.Tensor         # (H, W) per-pixel 1-sigma epistemic uncertainty (m)
    albedo_mean: torch.Tensor        # (H, W)
    albedo_std: torch.Tensor         # (H, W)
    relight_pred: torch.Tensor       # (N_test, H, W)
    elapsed_sec: float
    members: list[ReconstructionResult] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation in pure NumPy (no SciPy dependency)."""
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom < 1e-12:
        return 0.0
    return float((rx * ry).sum() / denom)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    xc = x.astype(np.float64) - float(x.mean())
    yc = y.astype(np.float64) - float(y.mean())
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    if denom < 1e-12:
        return 0.0
    return float((xc * yc).sum() / denom)


def solve_ensemble_uq(
    model_factory: Callable[[torch.Tensor, int], nn.Module],
    scene: SyntheticLunarScene,
    config: SolverConfig,
    num_members: int = 5,
    dirichlet_alpha: float = 1.2,
    prior_perturb_std: float = 0.12,
    seed: int = 123,
    model_name: str = "EnsembleUQ",
    verbose: bool = True,
) -> EnsembleUQResult:
    """Train a Bayesian Bootstrap ensemble to produce mean 3D DEM + per-pixel error bars.

    Each ensemble member receives:
      1. Independent Dirichlet(alpha) view weights (Bayesian bootstrap over sun angles),
         exposing regions that are under-constrained by shadows or limited illumination.
      2. Independent smooth low-frequency perturbation of the LOLA elevation prior,
         propagating altimetry uncertainty into the posterior elevation distribution.
      3. Independent random initialization and alignment trajectory.
    """
    if num_members < 2:
        raise ValueError("num_members must be >= 2 for ensemble uncertainty estimation.")

    device = scene.height_gt.device
    n_views = scene.train_images.shape[0]
    rng = np.random.default_rng(seed)

    members: list[ReconstructionResult] = []
    t0 = time.perf_counter()

    for m_idx in range(num_members):
        # Sample Dirichlet view weights (Bayesian Bootstrap) with a small positive floor
        # so no orbital view is starved of alignment gradients during self-calibration
        raw_w = rng.gamma(shape=dirichlet_alpha, scale=1.0, size=n_views).astype(np.float32)
        raw_w = np.clip(raw_w, 0.25, None)
        raw_w = raw_w / raw_w.mean()
        w_t = torch.from_numpy(raw_w).to(device=device)

        # Smooth spatially-varying LOLA prior realization (matches low-freq altimetry noise)
        if prior_perturb_std > 0.0:
            from lunarsfs.data.synthetic import _fractal_noise_2d

            H, W = scene.height_lola.shape
            n_rng = np.random.default_rng(seed + 100 * m_idx)
            smooth_noise = _fractal_noise_2d(H, n_rng, beta=3.2) * prior_perturb_std
            base_h = scene.height_lola + torch.from_numpy(smooth_noise).to(device=device)
        else:
            base_h = scene.height_lola

        model = model_factory(base_h, seed + m_idx)
        member_name = f"{model_name}[{m_idx + 1}/{num_members}]"
        if verbose:
            w_str = ", ".join(f"{v:.2f}" for v in raw_w)
            print(f"\n--- {member_name} (view weights: [{w_str}]) ---")

        res = solve_photometric_stereo(
            model=model,
            scene=scene,
            config=config,
            model_name=member_name,
            image_weights=w_t,
            lola_prior=base_h,
            verbose=verbose,
        )
        members.append(res)

    elapsed = time.perf_counter() - t0

    heights = torch.stack([m.height_pred for m in members], dim=0)  # (M, H, W)
    albedos = torch.stack([m.albedo_pred for m in members], dim=0)  # (M, H, W)

    height_mean = heights.mean(dim=0)
    height_std = heights.std(dim=0, unbiased=True)
    albedo_mean = albedos.mean(dim=0)
    albedo_std = albedos.std(dim=0, unbiased=True)

    # Evaluate ensemble mean 3D accuracy & relighting
    metrics, relight_pred = evaluate_reconstruction(
        scene, height_mean, albedo_mean, shadow_steps=config.shadow_steps, aligner=None
    )

    # Average alignment accuracy across members if self-calibration was enabled
    if config.learn_alignment:
        metrics["final_shift_rmse_px"] = float(
            np.mean([m.metrics["final_shift_rmse_px"] for m in members])
        )
        metrics["final_gain_rmse"] = float(
            np.mean([m.metrics["final_gain_rmse"] for m in members])
        )
        metrics["final_rot_rmse_deg"] = float(
            np.mean([m.metrics["final_rot_rmse_deg"] for m in members])
        )

    # Evaluate UQ scientific calibration on interior pixels
    b = 4
    abs_err = (height_mean[b:-b, b:-b] - scene.height_gt[b:-b, b:-b]).abs().cpu().numpy().ravel()
    pred_std = height_std[b:-b, b:-b].cpu().numpy().ravel()

    # Mean-centered relative error vs epistemic std (isolates local shape uncertainty)
    rel_err_map = height_mean[b:-b, b:-b] - scene.height_gt[b:-b, b:-b]
    abs_rel_err = (rel_err_map - rel_err_map.mean()).abs().cpu().numpy().ravel()

    metrics["uq_mean_std_m"] = float(pred_std.mean())
    metrics["uq_max_std_m"] = float(pred_std.max())
    metrics["uq_pearson_r"] = _pearson_corr(pred_std, abs_err)
    metrics["uq_spearman_rho"] = _spearman_corr(pred_std, abs_err)
    metrics["uq_rel_spearman_rho"] = _spearman_corr(pred_std, abs_rel_err)

    # Empirical Gaussian coverage (with tiny 1e-6 floor to avoid division by zero)
    z_scores = abs_err / np.maximum(pred_std, 1e-6)
    metrics["uq_coverage_1sigma"] = float((z_scores <= 1.0).mean())
    metrics["uq_coverage_2sigma"] = float((z_scores <= 2.0).mean())

    # Risk discrimination: true MAE in top 15% most uncertain pixels vs bottom 15% most confident
    q_hi = np.percentile(pred_std, 85)
    q_lo = np.percentile(pred_std, 15)
    hi_mae = float(abs_err[pred_std >= q_hi].mean())
    lo_mae = float(abs_err[pred_std <= q_lo].mean())
    metrics["uq_high_unc_mae_m"] = hi_mae
    metrics["uq_low_unc_mae_m"] = lo_mae
    metrics["uq_risk_ratio"] = hi_mae / max(lo_mae, 1e-6)

    return EnsembleUQResult(
        model_name=model_name,
        height_mean=height_mean,
        height_std=height_std,
        albedo_mean=albedo_mean,
        albedo_std=albedo_std,
        relight_pred=relight_pred,
        elapsed_sec=elapsed,
        members=members,
        metrics=metrics,
    )
