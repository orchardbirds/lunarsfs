"""LunarSFS-Bench 6-Family Model Suite, Unified Evaluator & Multi-Seed Benchmark Runners.

Implements six distinct model families for fair comparison on identical site-disjoint splits:
  1. Coarse Prior (LOLA-scale lower bound)
  2. Frankot-Chellappa Photometric Stereo (classical closed-form integrable PS)
  3. Differentiable Physics SFS (Lunar-Lambert & Hapke BRDF + self-calibrating alignment)
  4. Coordinate INR / BARF (Fourier-feature implicit neural field)
  5. Supervised U-Net (trained strictly with NASA Stereo DTM ground truth on Train split)
  6. Attention-PS Transformer (`SolarAttnPS`: cross-view + spatial Transformer baseline)
  7. Self-Supervised SolarConditionedUNet (zero ground-truth training) &
     LunarSFS-Hybrid (Self-Supervised Neural Prior + 35-step Differentiable Hapke Physics)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lunarsfs.data.synthetic import SyntheticLunarScene
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.inr import FourierINR
from lunarsfs.models.neural_prior import (
    SolarConditionedUNet,
    _gaussian_blur_2d,
    build_neural_prior_inputs,
    self_supervised_physics_loss,
)
from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.reflectance import lunar_lambert_reflectance
from lunarsfs.solver import SolverConfig, solve_photometric_stereo


@torch.no_grad()
def evaluate_reconstruction(
    height_pred: torch.Tensor,
    albedo_pred: torch.Tensor,
    sample: dict[str, Any],
    runtime_sec: float = 0.0,
) -> dict[str, float]:
    """Compute standardized LunarSFS-Bench metrics against real NASA Stereo DTM & held-out NAC views."""
    dev = height_pred.device
    gt = sample["dtm_gt"].to(dev)
    prior = sample["prior_lola"].to(dev)
    px = float(sample["pixel_scale"])

    # Mean-center both to compare pure topography independent of global constant datum
    h_p = height_pred - height_pred.mean()
    h_g = gt - gt.mean()
    h_0 = prior - prior.mean()

    diff = h_p - h_g
    rmse = float(torch.sqrt((diff * diff).mean()).item())
    mae = float(diff.abs().mean().item())

    # Surface normal angular error (degrees)
    n_p = height_to_normals(h_p, pixel_scale=px)
    n_g = height_to_normals(h_g, pixel_scale=px)
    cos_ang = (n_p * n_g).sum(dim=-1).clamp(-1.0, 1.0)
    normal_mae_deg = float(torch.rad2deg(torch.acos(cos_ang)).mean().item())

    # High-frequency micro-topography correlation r vs (GT - LOLA_prior)
    hf_p = h_p - h_0
    hf_g = h_g - h_0
    hp_c = hf_p - hf_p.mean()
    hg_c = hf_g - hf_g.mean()
    denom = float(torch.sqrt((hp_c * hp_c).sum() * (hg_c * hg_c).sum()).item())
    hf_r = float((hp_c * hg_c).sum().item() / max(denom, 1e-8)) if denom > 1e-6 else 0.0

    # Held-out unseen real NASA view relighting PSNR (with affine radiometric gain/offset per view)
    imgs_te = sample["images_test"].to(dev)
    sun_te = sample["sun_test"].to(dev)
    nadir = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=h_p.dtype)
    ren_te = lunar_lambert_reflectance(n_p, albedo_pred.clamp(0.02, 0.65), sun_te, nadir)
    psnrs = []
    for k in range(imgs_te.shape[0]):
        r_k = ren_te[k].reshape(-1)
        y_k = imgs_te[k].reshape(-1)
        # Closed-form linear radiometric calibration (matches exposure/gain drift between orbits)
        X = torch.stack([r_k, torch.ones_like(r_k)], dim=1)
        sol = torch.linalg.lstsq(X, y_k.unsqueeze(1)).solution.squeeze(1)
        g_k = sol[0].clamp(0.25, 4.0)
        b_k = sol[1].clamp(-0.2, 0.2)
        pred_k = (g_k * r_k + b_k).clamp(0.0, 1.5)
        mse_k = float(((pred_k - y_k) ** 2).mean().item())
        peak = max(float(y_k.max().item()), 0.25)
        psnrs.append(float(20.0 * math.log10(peak) - 10.0 * math.log10(max(mse_k, 1e-8))))
    relight_psnr = float(np.mean(psnrs)) if psnrs else 0.0

    return {
        "height_rmse_m": rmse,
        "height_mae_m": mae,
        "normal_mae_deg": normal_mae_deg,
        "hf_corr_r": hf_r,
        "relight_psnr_db": relight_psnr,
        "runtime_sec": float(runtime_sec),
    }


def solve_frankot_chellappa(sample: dict[str, Any], device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, float]:
    """Baseline 2: Classical calibrated Lambertian Photometric Stereo + Frankot-Chellappa FFT integration."""
    t0 = time.perf_counter()
    imgs = sample["images_train"].cpu().numpy().astype(np.float64)  # (K, H, W)
    suns = sample["sun_train"].cpu().numpy().astype(np.float64)     # (K, 3)
    prior = sample["prior_lola"].cpu().numpy().astype(np.float64)
    px = float(sample["pixel_scale"])
    K, H, W = imgs.shape

    # Normalize each view's median intensity to remove orbit-to-orbit gain drift
    norm_imgs = np.stack([imgs[k] / max(float(np.median(imgs[k])), 1e-4) * 0.14 for k in range(K)], axis=0)
    I_mat = norm_imgs.reshape(K, -1)  # (K, N)
    # Regularized normal equations: (S^T S + lam I) G = S^T I
    StS = suns.T @ suns + 1e-3 * np.eye(3)
    G = np.linalg.solve(StS, suns.T @ I_mat)  # (3, N)
    alb = np.linalg.norm(G, axis=0).reshape(H, W)
    n = G / np.maximum(alb.reshape(1, -1), 1e-4)
    nx = n[0].reshape(H, W)
    ny = n[1].reshape(H, W)
    nz = np.maximum(n[2].reshape(H, W), 0.25)

    # dz/dx = -nx/nz, dz/dy_row = +ny/nz (since +North = -row)
    p = np.clip(-nx / nz, -1.2, 1.2)
    q = np.clip(ny / nz, -1.2, 1.2)

    fx = np.fft.fftfreq(W)[None, :] * (2.0 * math.pi / max(px, 1e-3))
    fy = np.fft.fftfreq(H)[:, None] * (2.0 * math.pi / max(px, 1e-3))
    denom = fx * fx + fy * fy
    denom[0, 0] = 1.0
    Z_hat = (-1j * fx * np.fft.fft2(p) - 1j * fy * np.fft.fft2(q)) / denom
    Z_hat[0, 0] = 0.0
    h_fc = np.real(np.fft.ifft2(Z_hat)).astype(np.float32)

    # High-pass fuse Frankot-Chellappa micro-relief onto LOLA prior (standard planetary fusion)
    dev = torch.device(device)
    h_fc_t = torch.from_numpy(h_fc).to(dev)
    prior_t = torch.from_numpy(prior.astype(np.float32)).to(dev)
    sigma_px = min(min(H, W) / 7.0, max(2.0, 14.0 / max(px, 0.25)))
    h_fused = prior_t + (h_fc_t - _gaussian_blur_2d(h_fc_t, sigma_px=sigma_px))
    alb_t = torch.from_numpy(np.clip(alb, 0.03, 0.45).astype(np.float32)).to(dev)
    return h_fused, alb_t, time.perf_counter() - t0


def _sun_vecs_to_az_el(svs: torch.Tensor) -> list[tuple[float, float]]:
    out = []
    for v in svs.detach().cpu().numpy():
        az = float(math.degrees(math.atan2(float(v[0]), float(v[1]))) % 360.0)
        el = float(math.degrees(math.asin(max(-1.0, min(1.0, float(v[2]))))))
        out.append((az, el))
    return out


def _sample_to_scene(
    sample: dict[str, Any],
    device: torch.device,
    override_prior: torch.Tensor | None = None,
) -> SyntheticLunarScene:
    imgs_tr = sample["images_train"].to(device)
    suns_tr = sample["sun_train"].to(device)
    imgs_te = sample["images_test"].to(device)
    suns_te = sample["sun_test"].to(device)
    K_tr, H, W = imgs_tr.shape
    K_te = imgs_te.shape[0]
    nadir_tr = torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=imgs_tr.dtype).expand(K_tr, 3).clone()
    nadir_te = torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=imgs_tr.dtype).expand(K_te, 3).clone()
    return SyntheticLunarScene(
        height_gt=sample["dtm_gt"].to(device),
        height_lola=override_prior.to(device) if override_prior is not None else sample["prior_lola"].to(device),
        albedo_gt=torch.full((H, W), 0.14, device=device),
        train_images=imgs_tr,
        train_sun_vecs=suns_tr,
        train_view_vecs=nadir_tr,
        train_sun_az_el=_sun_vecs_to_az_el(suns_tr),
        test_images=imgs_te,
        test_sun_vecs=suns_te,
        test_view_vecs=nadir_te,
        test_sun_az_el=_sun_vecs_to_az_el(suns_te),
        pixel_scale=float(sample["pixel_scale"]),
        boulder_mask=torch.zeros((H, W), device=device, dtype=torch.bool),
        true_shift_dx_px=torch.zeros(K_tr, device=device),
        true_shift_dy_px=torch.zeros(K_tr, device=device),
        true_rot_rad=torch.zeros(K_tr, device=device),
        true_gain=torch.ones(K_tr, device=device),
    )


def solve_physics_baseline(
    sample: dict[str, Any],
    model_type: str = "grid",
    reflectance_model: str = "hapke",
    use_alignment: bool = True,
    steps: int = 160,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Baselines 3 & 4: Pure Differentiable Physics SFS (Grid / INR-BARF; Lunar-Lambert / Hapke / Lambertian)."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    scene = _sample_to_scene(sample, dev)
    if model_type == "grid":
        terrain_model: nn.Module = MultiResHeightAlbedoGrid(base_height=scene.height_lola, init_albedo=0.14).to(dev)
        lr = 0.025
    elif model_type == "inr":
        terrain_model = FourierINR(base_height=scene.height_lola, init_albedo=0.14, seed=seed).to(dev)
        lr = 3.0e-3
    else:
        raise ValueError(f"Unknown model_type {model_type!r}")
    cfg = SolverConfig(
        steps=steps,
        lr=lr,
        reflectance_model=reflectance_model,
        learn_alignment=use_alignment,
        use_shadows=False,
        weight_lola=0.05,
        weight_albedo_tv=0.015,
        weight_height_smooth=0.002,
        lola_sigma_m=8.0,
        log_every=max(steps + 1, 999),
    )
    res = solve_photometric_stereo(terrain_model, scene, cfg, model_name=f"{model_type}_{reflectance_model}", verbose=False)
    return res.height_pred.detach(), res.albedo_pred.detach(), time.perf_counter() - t0


class AttentionPSTransformer(nn.Module):
    """Baseline 6: Cross-View + Spatial Attention Photometric Stereo Transformer (`SolarAttnPS`).

    Patch-embeds each sun-conditioned view `(K, 7, H, W)` into `(K, N_tok, D)`, applies
    multi-head cross-view attention across the K illuminations per spatial patch (UniPS-style
    permutation-invariant view aggregation) followed by 2D spatial self-attention blocks and
    a multi-scale conv decoder predicting `(dz_px, da, log_sigma_px)`.
    """

    def __init__(self, in_ch: int = 7, embed_dim: int = 96, n_heads: int = 4, n_layers: int = 3) -> None:
        super().__init__()
        # 4x downsampling stem preserving fine local gradients via skip branch
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, 3, stride=2, padding=1),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
        )
        # Cross-view permutation-invariant attention per spatial token
        self.view_attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.view_norm = nn.LayerNorm(embed_dim)
        # Spatial Transformer encoder blocks (global crater-scale context)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial_tf = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)

        # Fine high-res residual skip from view-pooled 1x features
        self.fine_conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(embed_dim, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(64 + 32, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.head = nn.Conv2d(32, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.tensor_(self.head.bias, [0.0, 0.0, -1.2]) if hasattr(nn.init, "tensor_") else self.head.bias.data.copy_(torch.tensor([0.0, 0.0, -1.2]))

    def forward(
        self,
        images: torch.Tensor,
        sun_vecs: torch.Tensor,
        height_prior: torch.Tensor,
        pixel_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = build_neural_prior_inputs(images, sun_vecs, height_prior, pixel_scale=pixel_scale)  # (K, 7, H, W)
        K, _, H, W = x.shape

        # Patch tokens per view: (K, D, H/4, W/4) -> (N_tok, K, D)
        feat = self.stem(x)
        _, D, h4, w4 = feat.shape
        tok = feat.flatten(2).permute(2, 0, 1)  # (N_tok, K, D)
        # Cross-view attention + mean pool across K views
        v_out, _ = self.view_attn(tok, tok, tok, need_weights=False)
        pooled = self.view_norm(tok + v_out).mean(dim=1).unsqueeze(0)  # (1, N_tok, D)

        # 2D sinusoidal positional bias for spatial transformer
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h4, device=x.device),
            torch.linspace(-1.0, 1.0, w4, device=x.device),
            indexing="ij",
        )
        pos = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # (N_tok, 2)
        pe = torch.zeros(1, h4 * w4, D, device=x.device)
        freqs = torch.linspace(1.0, 8.0, D // 4, device=x.device)
        ang_x = pos[:, 0:1] * freqs[None, :] * math.pi
        ang_y = pos[:, 1:2] * freqs[None, :] * math.pi
        pe[0, :, 0 : D // 4] = torch.sin(ang_x)
        pe[0, :, D // 4 : D // 2] = torch.cos(ang_x)
        pe[0, :, D // 2 : 3 * D // 4] = torch.sin(ang_y)
        pe[0, :, 3 * D // 4 : D] = torch.cos(ang_y)

        sp = self.spatial_tf(pooled + 0.1 * pe)  # (1, N_tok, D)
        sp_map = sp.permute(0, 2, 1).reshape(1, D, h4, w4)
        u1 = self.up1(F.interpolate(sp_map, size=(H, W), mode="bilinear", align_corners=False))
        fine = self.fine_conv(x).mean(dim=0, keepdim=True)
        out = self.head(self.up2(torch.cat([u1, fine], dim=1)))[0]

        dz_px = 6.0 * torch.tanh(out[0] / 3.0)
        height_pred = height_prior + dz_px * pixel_scale
        albedo_pred = (0.14 + 0.18 * torch.tanh(out[1])).clamp(0.03, 0.45)
        sigma_pred = F.softplus(out[2]).clamp(min=0.05) * pixel_scale
        return height_pred, albedo_pred, sigma_pred


def _random_crop_sample(sample: dict[str, Any], crop_px: int, rng: np.random.Generator, k_views: int) -> dict[str, Any]:
    K_tot, H, W = sample["images_train"].shape
    r0 = int(rng.integers(0, max(1, H - crop_px + 1)))
    c0 = int(rng.integers(0, max(1, W - crop_px + 1)))
    k_sel = min(k_views, K_tot)
    idxs = rng.choice(K_tot, size=k_sel, replace=False)
    return {
        "images_train": sample["images_train"][idxs, r0 : r0 + crop_px, c0 : c0 + crop_px],
        "sun_train": sample["sun_train"][idxs],
        "dtm_gt": sample["dtm_gt"][r0 : r0 + crop_px, c0 : c0 + crop_px],
        "prior_lola": sample["prior_lola"][r0 : r0 + crop_px, c0 : c0 + crop_px],
        "pixel_scale": sample["pixel_scale"],
    }


def train_neural_benchmark_model(
    arch: str,
    mode: str,
    train_samples: list[dict[str, Any]],
    steps: int = 240,
    crop_px: int = 96,
    lr: float = 1.5e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Train a neural PS model (`unet` or `attn_ps`) in either `supervised` or `self_supervised` mode."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if arch == "unet":
        model: nn.Module = SolarConditionedUNet(base_ch=32).to(dev)
    elif arch == "attn_ps":
        model = AttentionPSTransformer(embed_dim=96, n_heads=4, n_layers=3).to(dev)
    else:
        raise ValueError(f"Unknown arch {arch!r}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    model.train()

    for step in range(steps):
        base = train_samples[int(rng.integers(0, len(train_samples)))]
        k_v = int(rng.choice([1, 2, 4, 6]))
        sub = _random_crop_sample(base, crop_px=min(crop_px, base["dtm_gt"].shape[0]), rng=rng, k_views=k_v)
        imgs = sub["images_train"].to(dev)
        suns = sub["sun_train"].to(dev)
        prior = sub["prior_lola"].to(dev)
        gt = sub["dtm_gt"].to(dev)
        px = float(sub["pixel_scale"])

        opt.zero_grad()
        h_pred, a_pred, s_pred = model(imgs, suns, prior, pixel_scale=px)

        if mode == "supervised":
            # Strictly supervised loss against NASA Stereo DTM ground truth (height + normal gradients)
            dh = (h_pred - h_pred.mean()) - (gt - gt.mean())
            loss_h = F.smooth_l1_loss(dh / max(px, 0.5), torch.zeros_like(dh), beta=0.5)
            n_p = height_to_normals(h_pred, pixel_scale=px)
            n_g = height_to_normals(gt, pixel_scale=px)
            loss_n = (1.0 - (n_p * n_g).sum(dim=-1)).mean()
            # Mild photometric albedo anchor so albedo head stays calibrated for relighting
            nadir = torch.tensor([0.0, 0.0, 1.0], device=dev)
            ren = lunar_lambert_reflectance(n_p.detach(), a_pred, suns, nadir)
            loss_a = F.smooth_l1_loss(ren, imgs, beta=0.02)
            loss = loss_h + 0.4 * loss_n + 0.3 * loss_a
        elif mode == "self_supervised":
            # ZERO ground-truth DTM used! Pure differentiable BRDF + shadow + low-freq LOLA prior loss
            loss, _ = self_supervised_physics_loss(
                height_pred=h_pred,
                albedo_pred=a_pred,
                sigma_pred=s_pred,
                height_prior=prior,
                target_images=imgs,
                target_sun_vecs=suns,
                pixel_scale=px,
                use_shadows=True,
            )
        else:
            raise ValueError(f"Unknown training mode {mode!r}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def infer_neural_model(
    model: nn.Module,
    sample: dict[str, Any],
    k_views: int | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Single-pass zero-shot inference for a trained neural PS model."""
    dev = torch.device(device)
    imgs = sample["images_train"].to(dev)
    suns = sample["sun_train"].to(dev)
    if k_views is not None and k_views < imgs.shape[0]:
        imgs = imgs[:k_views]
        suns = suns[:k_views]
    prior = sample["prior_lola"].to(dev)
    px = float(sample["pixel_scale"])

    t0 = time.perf_counter()
    with torch.no_grad():
        h_pred, a_pred, _ = model(imgs, suns, prior, pixel_scale=px)
    return h_pred.detach(), a_pred.detach(), time.perf_counter() - t0


def solve_hybrid_neural_physics(
    model: nn.Module,
    sample: dict[str, Any],
    refine_steps: int = 45,
    reflectance_model: str = "lunar_lambert",
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Ours: Self-Supervised Neural Prior initialization + 45-step BARF-INR Differentiable Physics."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    imgs = sample["images_train"].to(dev)
    suns = sample["sun_train"].to(dev)
    prior = sample["prior_lola"].to(dev)
    px = float(sample["pixel_scale"])

    with torch.no_grad():
        h_nn, a_nn, _ = model(imgs, suns, prior, pixel_scale=px)

    # Warm-start spectrally regularized FourierINR (BARF) from self-supervised neural prediction
    # while anchoring low frequencies to original LOLA prior (learn_alignment=False for orthorectified SDPPHO).
    scene = _sample_to_scene(sample, dev)
    terrain_model = FourierINR(
        base_height=h_nn.detach(),
        init_albedo=float(a_nn.mean().clamp(0.04, 0.35).item()),
        seed=seed,
    ).to(dev)
    cfg = SolverConfig(
        steps=refine_steps,
        lr=3.0e-3,
        reflectance_model=reflectance_model,
        learn_alignment=False,
        use_shadows=False,
        weight_lola=0.05,
        weight_albedo_tv=0.015,
        weight_height_smooth=0.002,
        lola_sigma_m=8.0,
        log_every=max(refine_steps + 1, 999),
    )
    res = solve_photometric_stereo(
        terrain_model, scene, cfg, model_name="hybrid_barf_inr", lola_prior=scene.height_lola, verbose=False
    )
    return res.height_pred.detach(), res.albedo_pred.detach(), time.perf_counter() - t0
