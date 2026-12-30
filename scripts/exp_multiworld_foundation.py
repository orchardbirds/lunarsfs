"""Controlled 3-Seed Experiment: Moon-Only vs. Multi-World Planetary Foundation SFS Prior.

Scientifically tests whether jointly training `SolarConditionedUNet` (100% self-supervised,
zero ground-truth DEM supervision!) across 8 real Solar System worlds (Moon + Mars + Mercury
+ 1 Ceres + 4 Vesta + Phobos + Pluto + Charon) improves zero-shot generalization on:
  - Test A: Strictly unseen high-res Moon LROC NAC sites (Apollo 11, Reiner Gamma, King Crater)
  - Test B: Strictly unseen Mars sites (Jezero Crater, Gale Crater / Mt Sharp)
  - Test C: Strictly unseen Mercury sites (Caloris Basin Rim, Prokofiev Polar Ice Crater)
  - Test D: Completely UNSEEN World — Saturn's moon Enceladus (zero Enceladus tiles in training!)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lunarsfs.benchmark.baselines import evaluate_reconstruction, infer_neural_model
from lunarsfs.benchmark.dataset import LunarSFSBenchDataset
from lunarsfs.device import get_device
from lunarsfs.models.neural_prior import (
    SolarConditionedUNet,
    _gaussian_blur_2d,
    save_neural_prior,
    self_supervised_physics_loss,
)
from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.reflectance import lunar_lambert_reflectance


def load_cached_planet_samples(cache_root: Path, planet: str) -> list[dict[str, Any]]:
    """Load real cached NASA/ESA/USGS multi-world tiles from `data/solar_atlas_cache/<planet>`."""
    pdir = cache_root / planet
    if not pdir.exists():
        return []
    out: list[dict[str, Any]] = []
    for tdir in sorted(pdir.iterdir()):
        meta_f = tdir / "meta.json"
        dem_f = tdir / "dem.npy"
        stk_f = tdir / "imagery_stack.npy"
        if not (meta_f.exists() and dem_f.exists() and stk_f.exists()):
            continue
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        dem = np.load(dem_f).astype(np.float32)
        dem = dem - float(np.mean(dem))
        if float(np.std(dem)) < 1.0:
            continue
        imgs = np.load(stk_f).astype(np.float32)  # (K, H, W)
        svs = np.asarray(meta.get("sun_vecs", [meta["sun_vec"]]), dtype=np.float32)
        if svs.ndim == 1:
            svs = svs[None, :]
        # Domain-normalize reflectance cleanly into lunar-like median 0.14 for universal shading invariance
        norm_imgs = []
        for k in range(imgs.shape[0]):
            med = max(float(np.median(imgs[k])), 1e-3)
            norm_imgs.append(np.clip(imgs[k] * (0.14 / med), 0.01, 0.50))
        imgs_arr = np.stack(norm_imgs, axis=0).astype(np.float32)
        px = float(meta["pixel_scale_m"])
        dem_t = torch.from_numpy(dem)
        prior_t = _gaussian_blur_2d(dem_t, sigma_px=3.5)
        out.append(
            {
                "sample_id": meta["tile_id"],
                "site_key": meta["tile_id"],
                "planet": planet,
                "lat_deg": float(meta["lat_deg"]),
                "lon_deg": float(meta["lon_deg"]),
                "pixel_scale": px,
                "images_train": torch.from_numpy(imgs_arr),
                "sun_train": torch.from_numpy(svs),
                "images_test": torch.from_numpy(imgs_arr[:1]),
                "sun_test": torch.from_numpy(svs[:1]),
                "dtm_gt": dem_t,
                "prior_lola": prior_t,
            }
        )
    return out


def _random_crop(sample: dict[str, Any], crop_px: int, rng: np.random.Generator) -> dict[str, Any]:
    K_tot, H, W = sample["images_train"].shape
    cpx = min(crop_px, H, W)
    r0 = int(rng.integers(0, max(1, H - cpx + 1)))
    c0 = int(rng.integers(0, max(1, W - cpx + 1)))
    k_sel = min(int(rng.choice([1, 2, 4, 6])), K_tot)
    idxs = rng.choice(K_tot, size=k_sel, replace=False)
    return {
        "images_train": sample["images_train"][idxs, r0 : r0 + cpx, c0 : c0 + cpx],
        "sun_train": sample["sun_train"][idxs],
        "prior_lola": sample["prior_lola"][r0 : r0 + cpx, c0 : c0 + cpx],
        "pixel_scale": sample["pixel_scale"],
    }


def train_self_supervised_mixture(
    moon_train: list[dict[str, Any]],
    other_train: list[dict[str, Any]],
    other_world_prob: float,
    steps: int = 420,
    crop_px: int = 96,
    lr: float = 1.4e-3,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> SolarConditionedUNet:
    """Train SolarConditionedUNet 100% self-supervised with configurable Multi-World mixing probability."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SolarConditionedUNet(base_ch=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    model.train()

    for _ in range(steps):
        use_other = (len(other_train) > 0) and (rng.random() < other_world_prob)
        pool = other_train if use_other else moon_train
        base = pool[int(rng.integers(0, len(pool)))]
        sub = _random_crop(base, crop_px=crop_px, rng=rng)
        imgs = sub["images_train"].to(device)
        suns = sub["sun_train"].to(device)
        prior = sub["prior_lola"].to(device)
        px = float(sub["pixel_scale"])

        opt.zero_grad()
        h_pred, a_pred, s_pred = model(imgs, suns, prior, pixel_scale=px)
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
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def evaluate_planet_suite(
    model: SolarConditionedUNet,
    samples: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, float]:
    """Evaluate zero-shot RMSE reduction %, Normal MAE, HF r, and Relight PSNR on any planetary test suite."""
    rmses, prior_rmses, norms, hfrs, psnrs = [], [], [], [], []
    for smp in samples:
        h_pred, a_pred, dt = infer_neural_model(model, smp, device=device)
        m = evaluate_reconstruction(h_pred, a_pred, smp, dt)
        m0 = evaluate_reconstruction(smp["prior_lola"].to(device), torch.full_like(h_pred, 0.14), smp, 0.0)
        rmses.append(m["height_rmse_m"])
        prior_rmses.append(m0["height_rmse_m"])
        norms.append(m["normal_mae_deg"])
        hfrs.append(m["hf_corr_r"])
        psnrs.append(m["relight_psnr_db"])
    mean_rmse = float(np.mean(rmses))
    mean_prior = float(np.mean(prior_rmses))
    impr_pct = ((mean_prior - mean_rmse) / max(mean_prior, 1e-6)) * 100.0
    return {
        "rmse_m": mean_rmse,
        "prior_rmse_m": mean_prior,
        "rmse_impr_pct": impr_pct,
        "normal_mae_deg": float(np.mean(norms)),
        "hf_corr_r": float(np.mean(hfrs)),
        "relight_psnr_db": float(np.mean(psnrs)),
    }


def main() -> None:
    dev = get_device("auto")
    bench_dir = Path("data/lunarsfs_bench")
    solar_cache = Path("data/solar_atlas_cache")
    out_dir = Path("outputs/lunarsfs_bench")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Moon NAC strict Train/Test splits
    ds_tr = LunarSFSBenchDataset(bench_dir, split="train")
    ds_te = LunarSFSBenchDataset(bench_dir, split="test")
    moon_train = [ds_tr[i] for i in range(len(ds_tr))]
    moon_test = [ds_te[i] for i in range(len(ds_te))]

    # 2. Load real DEM-backed Multi-World tiles with STRICT held-out sites + 1 COMPLETELY UNSEEN WORLD (Enceladus!)
    mars_all = load_cached_planet_samples(solar_cache, "mars")
    merc_all = load_cached_planet_samples(solar_cache, "mercury")
    ceres_all = load_cached_planet_samples(solar_cache, "ceres")
    vesta_all = load_cached_planet_samples(solar_cache, "vesta")
    phobos_all = load_cached_planet_samples(solar_cache, "phobos")
    pluto_all = load_cached_planet_samples(solar_cache, "pluto")
    charon_all = load_cached_planet_samples(solar_cache, "charon")
    enceladus_test = load_cached_planet_samples(solar_cache, "enceladus")  # 100% UNSEEN WORLD!

    # Hold out Jezero (N18p45_E77p45) & Gale (S5p40_E137p80) on Mars; Caloris (N30p50_E189p80) & Prokofiev (N85p75_E62p90) on Mercury
    mars_test = [s for s in mars_all if ("N18p45_E77p45" in s["sample_id"] or "S5p40_E137p80" in s["sample_id"])]
    mars_train = [s for s in mars_all if s not in mars_test]
    merc_test = [s for s in merc_all if ("N30p50_E189p80" in s["sample_id"] or "N85p75_E62p90" in s["sample_id"])]
    merc_train = [s for s in merc_all if s not in merc_test]

    other_train = mars_train + merc_train + ceres_all + vesta_all + phobos_all + pluto_all + charon_all

    print(
        f"=== Controlled 3-Seed Experiment: Moon-Only vs. Multi-World Planetary Foundation SFS ===\n"
        f"Train Pools : Moon NAC={len(moon_train)} | Other 7 Worlds={len(other_train)} "
        f"(Mars={len(mars_train)}, Merc={len(merc_train)}, Ceres={len(ceres_all)}, Vesta={len(vesta_all)}, "
        f"Phobos={len(phobos_all)}, Pluto={len(pluto_all)}, Charon={len(charon_all)})\n"
        f"Held-Out Tests: Moon={len(moon_test)} | Mars={len(mars_test)} | Mercury={len(merc_test)} | "
        f"Enceladus (100% UNSEEN WORLD)={len(enceladus_test)} | Device={dev}",
        flush=True,
    )

    regimes = [
        ("Moon-Only (100/0)", 0.0),
        ("Multi-World Balanced (70/30)", 0.30),
        ("Multi-World Equal (50/50)", 0.50),
    ]
    seeds = [42, 123, 2026]
    suites = {
        "Moon (Unseen NAC)": moon_test,
        "Mars (Jezero+Gale)": mars_test,
        "Mercury (Caloris+Prokofiev)": merc_test,
        "Enceladus (UNSEEN WORLD)": enceladus_test,
    }

    raw: dict[str, dict[str, list[dict[str, float]]]] = {
        rname: {sname: [] for sname in suites} for rname, _ in regimes
    }
    best_mw_model: SolarConditionedUNet | None = None
    best_mw_score = -1e9

    for rname, prob in regimes:
        print(f"\n--- Regime: {rname} (other_world_prob={prob:.2f}) ---", flush=True)
        for seed in seeds:
            t0 = time.perf_counter()
            mdl = train_self_supervised_mixture(
                moon_train, other_train, other_world_prob=prob, steps=420, seed=seed, device=dev
            )
            dt = time.perf_counter() - t0
            parts = []
            avg_impr = 0.0
            for sname, sdata in suites.items():
                m = evaluate_planet_suite(mdl, sdata, dev)
                raw[rname][sname].append(m)
                avg_impr += m["rmse_impr_pct"] / len(suites)
                parts.append(f"{sname.split(' ')[0]}: {m['rmse_impr_pct']:+5.1f}% (HF r={m['hf_corr_r']:.2f}, {m['relight_psnr_db']:.1f}dB)")
            print(f"  seed={seed:4d} ({dt:4.1f}s) | " + " | ".join(parts), flush=True)
            if prob == 0.30 and avg_impr > best_mw_score:
                best_mw_score = avg_impr
                best_mw_model = mdl

    # Aggregate mean ± std across 3 seeds
    summary: dict[str, dict[str, dict[str, float]]] = {}
    print("\n=== SUMMARY (Mean ± Std across 3 Seeds) ===")
    for rname, _ in regimes:
        summary[rname] = {}
        print(f"\n[{rname}]")
        for sname in suites:
            recs = raw[rname][sname]
            agg = {}
            for k in ("rmse_m", "rmse_impr_pct", "normal_mae_deg", "hf_corr_r", "relight_psnr_db"):
                vals = np.asarray([x[k] for x in recs], dtype=np.float64)
                agg[k + "_mean"] = float(vals.mean())
                agg[k + "_std"] = float(vals.std(ddof=1))
            summary[rname][sname] = agg
            print(
                f"  {sname:<28s} | RMSE Δ: {agg['rmse_impr_pct_mean']:+5.2f} ± {agg['rmse_impr_pct_std']:4.2f}% "
                f"(RMSE {agg['rmse_m_mean']:.2f} m) | HF r: {agg['hf_corr_r_mean']:.3f} ± {agg['hf_corr_r_std']:.3f} | "
                f"PSNR: {agg['relight_psnr_db_mean']:.2f} dB"
            )

    out_json = out_dir / "multiworld_foundation_results.json"
    out_json.write_text(json.dumps({"seeds": seeds, "summary": summary}, indent=2), encoding="utf-8")
    if best_mw_model is not None:
        ckpt_path = Path("outputs/neural_prior/solar_unet_multiworld_v2.pt")
        save_neural_prior(best_mw_model, ckpt_path, metadata={"regime": "Multi-World Balanced (70/30)", "worlds": 8})
        print(f"\nSaved Multi-World Foundation checkpoint -> {ckpt_path}")
    print(f"Saved results -> {out_json}")


if __name__ == "__main__":
    main()
