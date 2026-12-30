"""Harvest & evaluate real 1.0 m/px NASA Mars HiRISE Stereo SFS Benchmark (Jezero + Gale).

Strictly zero-shot cross-planet evaluation (Moon/Multi-World -> Mars 1.0 m/px HiRISE)
comparing Coarse MOLA-scale prior, Frankot-Chellappa, Diff. Physics SFS, Legacy v1,
Multi-World Planetary Foundation v2 (0-GT), and LunarSFS-Hybrid (0-GT + 45-step BARF-INR).
"""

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
from lunarsfs.benchmark.hirise import MarsHiRISEBenchDataset, fetch_mars_hirise_benchmark
from lunarsfs.device import get_device
from lunarsfs.models.neural_prior import load_neural_prior


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "lunarsfs_bench_mars_hirise"
    if not (data_dir / "hirise_manifest.json").exists():
        print("Streaming real 1.0 m/px NASA Mars HiRISE stereo DTMs + 0.25 m/px orthophotos (Jezero & Gale)...", flush=True)
        man = fetch_mars_hirise_benchmark(data_dir, patches_per_site=4, size_px=128, prior_blur_m=16.0)
        print(f"Harvested {man['total_samples']} real 1.0 m/px Mars HiRISE stacks!", flush=True)
    else:
        print(f"Using cached Mars HiRISE dataset in {data_dir}", flush=True)

    ds = MarsHiRISEBenchDataset(data_dir)
    samples = [ds[i] for i in range(len(ds))]
    for s in samples:
        print(f"  {s['sample_id']:30s} | relief={float(s['dtm_gt'].max()-s['dtm_gt'].min()):5.1f} m | scale={s['pixel_scale']:.1f} m/px", flush=True)

    dev = get_device("auto")
    print(f"\nRunning strictly zero-shot Cross-Planet 1.0 m/px Mars HiRISE SFS Benchmark on {dev}...", flush=True)

    v1_backup = root / "outputs" / "neural_prior" / "solar_unet_v1_moon_backup.pt"
    v2_live = root / "outputs" / "neural_prior" / "solar_unet_v1.pt"
    m_v1 = load_neural_prior(v1_backup, device=dev) if v1_backup.exists() else None
    m_v2 = load_neural_prior(v2_live, device=dev)

    methods: dict[str, list[dict[str, float]]] = {}

    def _run_all(name: str, fn) -> None:
        recs = []
        for smp in samples:
            h, a, dt = fn(smp)
            recs.append(evaluate_reconstruction(h, a, smp, dt))
        methods[name] = recs

    _run_all("1. Coarse Prior (MOLA-scale)", lambda s: (s["prior_lola"].to(dev), torch.full_like(s["prior_lola"].to(dev), 0.14), 0.0))
    _run_all("2. Frankot-Chellappa PS (K=1)", lambda s: solve_frankot_chellappa(s, device=dev))
    _run_all("3. Diff. Physics SFS (Lunar-Lambert, K=1)", lambda s: solve_physics_baseline(s, "grid", "lunar_lambert", False, steps=100, device=dev))
    _run_all("4. Coordinate INR (BARF MLP, K=1)", lambda s: solve_physics_baseline(s, "inr", "lunar_lambert", False, steps=120, seed=42, device=dev))
    if m_v1 is not None:
        _run_all("5. Legacy Neural Prior v1 (Synth+Moon, K=1)", lambda s: infer_neural_model(m_v1, s, device=dev))
    _run_all("6. Multi-World Foundation v2 (0-GT, K=1)", lambda s: infer_neural_model(m_v2, s, device=dev))
    _run_all("7. LunarSFS-Hybrid (MW-v2 + 45-step INR, K=1)", lambda s: solve_hybrid_neural_physics(m_v2, s, refine_steps=45, seed=42, device=dev))

    summary: dict[str, dict[str, float]] = {}
    print("\n=== Real 1.0 m/px Mars HiRISE Cross-Planet Zero-Shot Results (n=8: 4 Jezero + 4 Gale) ===")
    for name, recs in methods.items():
        agg = {k: float(np.mean([r[k] for r in recs])) for k in ("height_rmse_m", "height_mae_m", "normal_mae_deg", "hf_corr_r", "relight_psnr_db", "runtime_sec")}
        summary[name] = agg
        print(
            f"  {name:<46s} | RMSE {agg['height_rmse_m']:.3f} m | Norm {agg['normal_mae_deg']:4.2f}° | "
            f"HF r {agg['hf_corr_r']:+.3f} | PSNR {agg['relight_psnr_db']:5.2f} dB | {agg['runtime_sec']:.3f}s",
            flush=True,
        )

    out_json = root / "paper" / "benchmark" / "mars_hirise_1m_results.json"
    out_json.write_text(
        json.dumps(
            {
                "benchmark": "LunarSFS-Bench Mars HiRISE 1.0 m/px Cross-Planet Zero-Shot Track",
                "n_samples": len(samples),
                "sites": ["Jezero Crater (Perseverance)", "Gale Crater (Curiosity)"],
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Mars HiRISE 1.0 m/px benchmark results -> {out_json}")


if __name__ == "__main__":
    main()
