"""Self-Supervised ShadowCam PSR Bounce-Conditioned Neural Prior Study (#3b).

Extends `SolarConditionedUNet` to 100% Permanently Shadowed Regions (PSRs)!
Conditions the permutation-invariant U-Net on each ShadowCam pass's physical
1+2-bounce macro-wall dominant illumination vector `bounce.dominant_dirs`,
trains 100% self-supervised using `render_macro_bounce_images` loss (ZERO ground-truth
DEM!) on real NASA **Faustini PSR** + **Shoemaker PSR** ShadowCam passes, and evaluates
**STRICTLY ZERO-SHOT on unseen real NASA Shackleton Crater PSR (2.0 m/px)**!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from lunarsfs.data.shadowcam import load_shadowcam_psr_stack
from lunarsfs.device import get_device
from lunarsfs.models.alignment import warp_images_batch
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.neural_prior import SolarConditionedUNet, _gaussian_blur_2d, save_neural_prior
from lunarsfs.shadowcam_psr import (
    _estimate_shift_fft,
    _eval_heldout_view,
    compute_macro_wall_bounce_field,
    render_macro_bounce_images,
)


def _prepare_psr_site(data_dir: Path, device: torch.device):
    """Load real ShadowCam PSR stack, compute 1+2-bounce macro field, and FFT-register passes to LOLA."""
    data = load_shadowcam_psr_stack(data_dir / "manifest.json", device=device)
    train_sv = torch.tensor([m["sun_vec_sp"] for m in data.train_meta], device=device, dtype=torch.float32)
    test_sv = torch.tensor([m["sun_vec_sp"] for m in data.test_meta], device=device, dtype=torch.float32)
    tz = float(data.height_lola.mean().item())

    bounce_tr = compute_macro_wall_bounce_field(
        data.macro_dem, data.macro_pixel_scale, data.macro_origin_xy_m, data.center_xy_m, tz, train_sv, two_bounce_wall=True
    )
    bounce_te = compute_macro_wall_bounce_field(
        data.macro_dem, data.macro_pixel_scale, data.macro_origin_xy_m, data.center_xy_m, tz, test_sv, two_bounce_wall=True
    )

    # Pre-register each ShadowCam strip to canonical LOLA bounce shading via FFT cross-correlation
    with torch.no_grad():
        alb0 = torch.full_like(data.height_lola, 0.14)
        lola_pred = render_macro_bounce_images(data.height_lola, alb0, bounce_tr, pixel_scale=data.pixel_scale)
        dx_list, dy_list = [], []
        for i in range(data.train_images.shape[0]):
            dx, dy = _estimate_shift_fft(lola_pred[i], data.train_images[i], max_shift=22)
            dx_list.append(-dx)
            dy_list.append(-dy)
        dx_t = torch.tensor(dx_list, device=device, dtype=torch.float32)
        dy_t = torch.tensor(dy_list, device=device, dtype=torch.float32)
        rot0 = torch.zeros_like(dx_t)
        reg_train = warp_images_batch(data.train_images, dx_t, dy_t, rot0)

    return data, reg_train, bounce_tr, bounce_te


def _psr_self_supervised_loss(
    h_pred: torch.Tensor,
    a_pred: torch.Tensor,
    h_lola: torch.Tensor,
    reg_imgs: torch.Tensor,
    bounce,
    pixel_scale: float,
) -> torch.Tensor:
    pred = render_macro_bounce_images(h_pred, a_pred, bounce, pixel_scale=pixel_scale, use_local_shadows=True, shadow_steps=24)
    m = 10
    p_c = pred[:, m:-m, m:-m]
    o_c = reg_imgs[:, m:-m, m:-m]
    # Per-view affine exposure match (detached gain/bias)
    p_mean = p_c.mean(dim=(1, 2), keepdim=True)
    o_mean = o_c.mean(dim=(1, 2), keepdim=True)
    p0, o0 = p_c - p_mean, o_c - o_mean
    s = ((p0 * o0).sum(dim=(1, 2), keepdim=True) / (p0 * p0).sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)).detach().clamp(0.1, 10.0)
    pred_fit = p0 * s + o_mean
    ostd = o_c.std().clamp(min=1e-4).detach()
    diff = (pred_fit - o_c) / ostd
    loss_photo = torch.sqrt(diff * diff + 1e-4).mean()

    # High-pass micro-topography shading gradient loss
    dx_p, dy_p = pred_fit[:, :, 1:] - pred_fit[:, :, :-1], pred_fit[:, 1:, :] - pred_fit[:, :-1, :]
    dx_o, dy_o = o_c[:, :, 1:] - o_c[:, :, :-1], o_c[:, 1:, :] - o_c[:, :-1, :]
    loss_grad = (
        torch.sqrt(((dx_p - dx_o) / ostd) ** 2 + 1e-4).mean()
        + torch.sqrt(((dy_p - dy_o) / ostd) ** 2 + 1e-4).mean()
    )

    dz_px = (h_pred - h_lola) / pixel_scale
    dz_lf = _gaussian_blur_2d(dz_px, sigma_px=8.0)
    loss_lf = (dz_lf * dz_lf).mean()
    lap = dz_px[1:-1, 1:-1] * 4 - dz_px[:-2, 1:-1] - dz_px[2:, 1:-1] - dz_px[1:-1, :-2] - dz_px[1:-1, 2:]
    loss_sm = torch.sqrt(lap * lap + 1e-4).mean()
    return loss_photo + 0.45 * loss_grad + 0.25 * loss_lf + 0.02 * loss_sm


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "psr_neural_prior"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    print(f"=== ShadowCam PSR Bounce-Conditioned Neural Prior (#3b) | device={device} ===")
    print("Loading real NASA ShadowCam PSR stacks (Train: Faustini + Shoemaker | Zero-Shot Test: Shackleton)...")
    fau_data, fau_reg, fau_btr, _ = _prepare_psr_site(root / "data" / "faustini_psr", device)
    sho_data, sho_reg, sho_btr, _ = _prepare_psr_site(root / "data" / "shoemaker_psr", device)
    shk_data, shk_reg, shk_btr, shk_bte = _prepare_psr_site(root / "data" / "shackleton_psr", device)

    train_sites = [
        ("Faustini", fau_data, fau_reg, fau_btr),
        ("Shoemaker", sho_data, sho_reg, sho_btr),
    ]

    model = SolarConditionedUNet(base_ch=24, max_delta_px=8.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    steps = 120
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        _, d, reg, btr = train_sites[step % 2]
        K = reg.shape[0]
        k_in = int(rng.integers(1, K + 1))
        idx = torch.as_tensor(rng.permutation(K)[:k_in], dtype=torch.long, device=device)
        h_p, a_p, _ = model(reg[idx], btr.dominant_dirs[idx], d.height_lola, pixel_scale=d.pixel_scale)
        loss = _psr_self_supervised_loss(h_p, a_p, d.height_lola, reg, btr, d.pixel_scale)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step in (1, 40, 80, steps):
            print(f"  Step {step:3d}/{steps} | self-sup PSR radiosity loss={loss.item():.4f}")

    train_sec = time.perf_counter() - t0
    ckpt = save_neural_prior(model, out_dir / "shadowcam_psr_unet_v1.pt", metadata={"train_sites": ["faustini", "shoemaker"], "train_sec": train_sec})

    # Evaluate STRICTLY ZERO-SHOT on unseen real NASA Shackleton Crater PSR!
    model.eval()
    alb_flat = torch.full_like(shk_data.height_lola, 0.14)

    def _eval_shackleton(h_est: torch.Tensor, a_est: torch.Tensor) -> tuple[float, float]:
        _, ev = _eval_heldout_view(h_est, a_est, shk_data.test_images, shk_bte, shk_data.pixel_scale)
        return float(ev["psnr_db"]), float(ev["hf_pearson_r"])

    lola_psnr, lola_hfr = _eval_shackleton(shk_data.height_lola, alb_flat)

    # 1. Zero-shot instant forward pass on unseen Shackleton!
    t_nn0 = time.perf_counter()
    with torch.no_grad():
        h_nn, a_nn, _ = model(shk_reg, shk_btr.dominant_dirs, shk_data.height_lola, pixel_scale=shk_data.pixel_scale)
    t_nn = time.perf_counter() - t_nn0
    nn_psnr, nn_hfr = _eval_shackleton(h_nn, a_nn)

    # 2. Hybrid PSR Neural + 35 Radiosity Steps
    t_hyb0 = time.perf_counter()
    grid = MultiResHeightAlbedoGrid(base_height=h_nn.detach(), init_albedo=0.14).to(device)
    opt_h = torch.optim.Adam(grid.parameters(), lr=0.04)
    for _ in range(35):
        opt_h.zero_grad(set_to_none=True)
        hc, ac = grid()
        loss_h = _psr_self_supervised_loss(hc, ac, shk_data.height_lola, shk_reg, shk_btr, shk_data.pixel_scale)
        loss_h.backward()
        opt_h.step()
    with torch.no_grad():
        h_hyb, a_hyb = grid()
    t_hyb = t_nn + (time.perf_counter() - t_hyb0)
    hyb_psnr, hyb_hfr = _eval_shackleton(h_hyb, a_hyb)

    # 3. Scratch 180 Radiosity Steps baseline
    t_scr0 = time.perf_counter()
    grid_s = MultiResHeightAlbedoGrid(base_height=shk_data.height_lola, init_albedo=0.14).to(device)
    opt_s = torch.optim.Adam(grid_s.parameters(), lr=0.04)
    for _ in range(180):
        opt_s.zero_grad(set_to_none=True)
        hc, ac = grid_s()
        loss_s = _psr_self_supervised_loss(hc, ac, shk_data.height_lola, shk_reg, shk_btr, shk_data.pixel_scale)
        loss_s.backward()
        opt_s.step()
    with torch.no_grad():
        h_scr, a_scr = grid_s()
    t_scr = time.perf_counter() - t_scr0
    scr_psnr, scr_hfr = _eval_shackleton(h_scr, a_scr)

    print("\n=== Strict Zero-Shot Shackleton Crater PSR (100% Permanent Shadow, Unseen Crater!) ===")
    print(f"  NASA LOLA 10 m/px Only     | Unseen HF r = {lola_hfr:.3f} | PSNR = {lola_psnr:.2f} dB")
    print(f"  Zero-Shot PSR-UNet (1 pass)| Unseen HF r = {nn_hfr:.3f} | PSNR = {nn_psnr:.2f} dB | {t_nn*1000:.1f} ms ({t_scr/max(t_nn,1e-4):.0f}x faster!)")
    print(f"  Hybrid PSR-UNet + 35 Steps | Unseen HF r = {hyb_hfr:.3f} | PSNR = {hyb_psnr:.2f} dB | {t_hyb:.2f} s ({t_scr/max(t_hyb,1e-4):.1f}x faster!)")
    print(f"  Scratch Radiosity 180 Steps| Unseen HF r = {scr_hfr:.3f} | PSNR = {scr_psnr:.2f} dB | {t_scr:.2f} s")

    rep = {
        "train_sites": ["faustini_psr", "shoemaker_psr"],
        "zero_shot_test_site": "shackleton_psr",
        "train_time_sec": train_sec,
        "checkpoint": str(ckpt),
        "lola_hf_r": lola_hfr,
        "lola_psnr_db": lola_psnr,
        "zero_shot_nn_hf_r": nn_hfr,
        "zero_shot_nn_psnr_db": nn_psnr,
        "zero_shot_nn_ms": t_nn * 1000.0,
        "zero_shot_speedup_x": t_scr / max(t_nn, 1e-4),
        "hybrid_35_hf_r": hyb_hfr,
        "hybrid_35_psnr_db": hyb_psnr,
        "hybrid_35_sec": t_hyb,
        "hybrid_speedup_x": t_scr / max(t_hyb, 1e-4),
        "scratch_180_hf_r": scr_hfr,
        "scratch_180_psnr_db": scr_psnr,
        "scratch_180_sec": t_scr,
    }
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"Saved PSR neural prior report -> {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
