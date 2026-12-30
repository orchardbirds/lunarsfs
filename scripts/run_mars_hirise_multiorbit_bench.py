"""Evaluate real Multi-Orbit (K=3 train + 1 held-out pass) 1.0 m/px NASA Mars HiRISE Jezero stacks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from lunarsfs.benchmark.baselines import (
    evaluate_reconstruction,
    infer_neural_model,
    solve_frankot_chellappa,
    solve_hybrid_neural_physics,
    solve_physics_baseline,
)
from lunarsfs.benchmark.hirise import MarsHiRISEBenchDataset
from lunarsfs.device import get_device
from lunarsfs.models.neural_prior import load_neural_prior


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "lunarsfs_bench_mars_hirise_multiorbit"
    ds = MarsHiRISEBenchDataset(data_dir)
    samples = [ds[i] for i in range(len(ds))]
    dev = get_device("auto")
    print(f"Evaluating {len(samples)} real Multi-Orbit 1.0 m/px Mars HiRISE Jezero stacks on {dev}...", flush=True)
    for s in samples:
        k_tr = int(s["images_train"].shape[0])
        rel = float(s["dtm_gt"].max() - s["dtm_gt"].min())
        print(f"  {s['sample_id']:30s} | K_train={k_tr} + 1 unseen pass | relief={rel:5.1f} m", flush=True)

    m_v2 = load_neural_prior(root / "outputs" / "neural_prior" / "solar_unet_v1.pt", device=dev)

    def _eval(name: str, fn) -> dict[str, float]:
        recs = []
        for s in samples:
            h, a, dt = fn(s)
            recs.append(evaluate_reconstruction(h, a, s, dt))
        agg = {
            k: float(np.mean([r[k] for r in recs]))
            for k in ("height_rmse_m", "height_mae_m", "normal_mae_deg", "hf_corr_r", "relight_psnr_db", "runtime_sec")
        }
        print(
            f"  {name:<46s} | RMSE {agg['height_rmse_m']:.3f} m | Norm {agg['normal_mae_deg']:4.2f}° | "
            f"HF r {agg['hf_corr_r']:+.3f} | Unseen PSNR {agg['relight_psnr_db']:5.2f} dB | {agg['runtime_sec']:.2f}s",
            flush=True,
        )
        return agg

    summary = {
        "1. Coarse Prior (MOLA-scale)": _eval(
            "1. Coarse Prior (MOLA-scale)",
            lambda s: (s["prior_lola"].to(dev), torch.full_like(s["prior_lola"].to(dev), 0.14), 0.0),
        ),
        "2. Frankot-Chellappa PS (K=3)": _eval(
            "2. Frankot-Chellappa PS (K=3)",
            lambda s: solve_frankot_chellappa(s, device=dev),
        ),
        "3. Diff. Physics SFS (Lunar-Lambert, K=3)": _eval(
            "3. Diff. Physics SFS (Lunar-Lambert, K=3)",
            lambda s: solve_physics_baseline(s, "grid", "lunar_lambert", False, steps=100, device=dev),
        ),
        "4. Coordinate INR (BARF MLP, K=3)": _eval(
            "4. Coordinate INR (BARF MLP, K=3)",
            lambda s: solve_physics_baseline(s, "inr", "lunar_lambert", False, steps=120, seed=42, device=dev),
        ),
        "5. Multi-World Foundation v2 (0-GT, K=3)": _eval(
            "5. Multi-World Foundation v2 (0-GT, K=3)",
            lambda s: infer_neural_model(m_v2, s, device=dev),
        ),
        "6. LunarSFS-Hybrid (MW-v2 + 45-step INR, K=3)": _eval(
            "6. LunarSFS-Hybrid (MW-v2 + 45-step INR, K=3)",
            lambda s: solve_hybrid_neural_physics(m_v2, s, refine_steps=45, seed=42, device=dev),
        ),
    }

    # Also test K=1 vs K=3 scaling for LunarSFS-Hybrid on the exact same Jezero multi-orbit stacks!
    def _k1_slice(s: dict) -> dict:
        out = dict(s)
        out["images_train"] = s["images_train"][:1]
        out["sun_train"] = s["sun_train"][:1]
        return out

    summary["7. LunarSFS-Hybrid (K=1 Single-Orbit Ablation)"] = _eval(
        "7. LunarSFS-Hybrid (K=1 Single-Orbit Ablation)",
        lambda s: solve_hybrid_neural_physics(m_v2, _k1_slice(s), refine_steps=45, seed=42, device=dev),
    )

    out_json = root / "paper" / "benchmark" / "mars_hirise_multiorbit_results.json"
    out_json.write_text(
        json.dumps(
            {
                "benchmark": "LunarSFS-Bench Mars HiRISE Multi-Orbit 1.0 m/px (K=3 Train + 1 Unseen MRO Pass)",
                "n_samples": len(samples),
                "site": "Jezero Crater (Perseverance) — 3 Overlapping 4-Orbit Corridors",
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Multi-Orbit Mars HiRISE results -> {out_json}")


if __name__ == "__main__":
    main()
