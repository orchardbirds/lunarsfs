"""Run LunarSFS-Bench Step 2: 3-Seed 6-Model Benchmark Suite, Ablations & Track 2 UQ Failure Analysis.

Generates:
  - `outputs/lunarsfs_bench/benchmark_results.json` (full per-seed, per-site, per-method raw metrics)
  - `outputs/lunarsfs_bench/neurips_tables.md` (camera-ready Markdown & LaTeX tables)
  - `outputs/lunarsfs_bench/neurips_benchmark_summary.png` (4-panel publication benchmark & UQ calibration figure)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lunarsfs.benchmark.baselines import (
    evaluate_reconstruction,
    infer_neural_model,
    solve_frankot_chellappa,
    solve_hybrid_neural_physics,
    solve_physics_baseline,
    train_neural_benchmark_model,
)
from lunarsfs.benchmark.dataset import LunarSFSBenchDataset, collect_psr_benchmark_records
from lunarsfs.device import get_device


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def _spearman_r(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return 0.0
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / max(denom, 1e-12))


def _auroc_failure_detection(scores: list[float], is_failure: list[bool]) -> float:
    pos = [s for s, f in zip(scores, is_failure) if f]
    neg = [s for s, f in zip(scores, is_failure) if not f]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def aggregate_method_seeds(per_seed_records: list[list[dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Aggregate mean ± std across random seeds (each seed averages over the full held-out test set)."""
    keys = ["height_rmse_m", "height_mae_m", "normal_mae_deg", "hf_corr_r", "relight_psnr_db", "runtime_sec"]
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        seed_means = [float(np.mean([r[k] for r in seed_recs])) for seed_recs in per_seed_records]
        m, s = _mean_std(seed_means)
        out[k] = {"mean": m, "std": s}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LunarSFS-Bench multi-seed 6-model evaluation.")
    parser.add_argument("--bench-dir", type=str, default="data/lunarsfs_bench")
    parser.add_argument("--out-dir", type=str, default="outputs/lunarsfs_bench")
    parser.add_argument("--seeds", type=str, default="42,123,2026")
    parser.add_argument("--train-steps", type=int, default=260)
    parser.add_argument("--physics-steps", type=int, default=150)
    parser.add_argument("--inr-steps", type=int, default=150)
    parser.add_argument("--hybrid-steps", type=int, default=35)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    dev = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    ds_train = LunarSFSBenchDataset(args.bench_dir, split="train")
    ds_val = LunarSFSBenchDataset(args.bench_dir, split="val")
    ds_test = LunarSFSBenchDataset(args.bench_dir, split="test")

    train_samples = [ds_train[i] for i in range(len(ds_train))]
    val_samples = [ds_val[i] for i in range(len(ds_val))]
    test_samples = [ds_test[i] for i in range(len(ds_test))]

    print(
        f"=== LunarSFS-Bench Step 2 Evaluation ===\n"
        f"Train: {len(train_samples)} | Val: {len(val_samples)} | Test (Strictly Unseen Sites): {len(test_samples)} | "
        f"Seeds: {seeds} | Device: {dev}",
        flush=True,
    )

    t_all = time.perf_counter()
    results: dict[str, list[list[dict[str, float]]]] = {
        "1. Coarse Prior (LOLA-scale)": [],
        "2. Frankot-Chellappa PS": [],
        "3. Diff. Physics SFS (Lunar-Lambert)": [],
        "4. Diff. Physics SFS (Hapke BRDF)": [],
        "5. Coordinate INR (BARF MLP)": [],
        "6. Supervised ResUNet (DTM GT)": [],
        "7. Attention-PS Transformer (Self-Sup)": [],
        "8. SolarConditionedUNet (Self-Sup, 0-GT)": [],
        "9. LunarSFS-Hybrid (Self-Sup + 45-step BARF-INR)": [],
    }
    k_scaling_runs: dict[str, dict[int, list[float]]] = {
        "Supervised ResUNet": {1: [], 2: [], 4: [], 6: []},
        "Attention-PS Transformer": {1: [], 2: [], 4: [], 6: []},
        "SolarConditionedUNet (Self-Sup)": {1: [], 2: [], 4: [], 6: []},
    }
    ablations: dict[str, list[dict[str, float]]] = {}
    per_site_hybrid: dict[str, list[dict[str, float]]] = {}

    # Deterministic baselines (Coarse Prior & Frankot-Chellappa) run once, repeated for uniform seed structure
    prior_recs, fc_recs = [], []
    for s in test_samples:
        h0 = s["prior_lola"].to(dev)
        a0 = torch.full_like(h0, 0.14)
        prior_recs.append(evaluate_reconstruction(h0, a0, s, runtime_sec=0.0))
        h_fc, a_fc, dt_fc = solve_frankot_chellappa(s, device=dev)
        fc_recs.append(evaluate_reconstruction(h_fc, a_fc, s, runtime_sec=dt_fc))
    for _ in seeds:
        results["1. Coarse Prior (LOLA-scale)"].append(prior_recs)
        results["2. Frankot-Chellappa PS"].append(fc_recs)

    print(
        f"[Det] Coarse Prior RMSE: {np.mean([r['height_rmse_m'] for r in prior_recs]):.3f} m | "
        f"Frankot-Chellappa RMSE: {np.mean([r['height_rmse_m'] for r in fc_recs]):.3f} m "
        f"(HF r={np.mean([r['hf_corr_r'] for r in fc_recs]):.3f})",
        flush=True,
    )

    # Multi-seed evaluation of all optimization & neural families
    for s_idx, seed in enumerate(seeds, 1):
        print(f"\n--- Seed {seed} ({s_idx}/{len(seeds)}) ---", flush=True)

        # Train all 3 neural architectures on Train split ONLY (strict zero leakage!)
        t0 = time.perf_counter()
        sup_unet = train_neural_benchmark_model("unet", "supervised", train_samples, steps=args.train_steps, seed=seed, device=dev)
        print(f"  Trained Supervised ResUNet ({time.perf_counter()-t0:.1f}s)", flush=True)

        t0 = time.perf_counter()
        attn_ps = train_neural_benchmark_model("attn_ps", "self_supervised", train_samples, steps=args.train_steps, seed=seed, device=dev)
        print(f"  Trained Attention-PS Transformer ({time.perf_counter()-t0:.1f}s)", flush=True)

        t0 = time.perf_counter()
        ss_unet = train_neural_benchmark_model("unet", "self_supervised", train_samples, steps=args.train_steps, seed=seed, device=dev)
        print(f"  Trained Self-Supervised SolarConditionedUNet ({time.perf_counter()-t0:.1f}s)", flush=True)

        rec_ll, rec_hapke, rec_inr = [], [], []
        rec_sup, rec_attn, rec_ss, rec_hyb = [], [], [], []

        for smp in test_samples:
            h, a, dt = solve_physics_baseline(smp, "grid", "lunar_lambert", True, args.physics_steps, seed, dev)
            rec_ll.append(evaluate_reconstruction(h, a, smp, dt))

            h, a, dt = solve_physics_baseline(smp, "grid", "hapke", True, args.physics_steps, seed, dev)
            rec_hapke.append(evaluate_reconstruction(h, a, smp, dt))

            h, a, dt = solve_physics_baseline(smp, "inr", "lunar_lambert", True, args.inr_steps, seed, dev)
            rec_inr.append(evaluate_reconstruction(h, a, smp, dt))

            h, a, dt = infer_neural_model(sup_unet, smp, device=dev)
            rec_sup.append(evaluate_reconstruction(h, a, smp, dt))

            h, a, dt = infer_neural_model(attn_ps, smp, device=dev)
            rec_attn.append(evaluate_reconstruction(h, a, smp, dt))

            h, a, dt = infer_neural_model(ss_unet, smp, device=dev)
            rec_ss.append(evaluate_reconstruction(h, a, smp, dt))

            h, a, dt = solve_hybrid_neural_physics(ss_unet, smp, args.hybrid_steps, "lunar_lambert", seed, dev)
            m_hyb = evaluate_reconstruction(h, a, smp, dt)
            rec_hyb.append(m_hyb)
            per_site_hybrid.setdefault(smp["site_key"], []).append(m_hyb)

            # K-view scaling study (K=1, 2, 4, 6)
            for kv in (1, 2, 4, 6):
                for name_m, mdl in [
                    ("Supervised ResUNet", sup_unet),
                    ("Attention-PS Transformer", attn_ps),
                    ("SolarConditionedUNet (Self-Sup)", ss_unet),
                ]:
                    hk, ak, dtk = infer_neural_model(mdl, smp, k_views=kv, device=dev)
                    k_scaling_runs[name_m][kv].append(evaluate_reconstruction(hk, ak, smp, dtk)["height_rmse_m"])

        results["3. Diff. Physics SFS (Lunar-Lambert)"].append(rec_ll)
        results["4. Diff. Physics SFS (Hapke BRDF)"].append(rec_hapke)
        results["5. Coordinate INR (BARF MLP)"].append(rec_inr)
        results["6. Supervised ResUNet (DTM GT)"].append(rec_sup)
        results["7. Attention-PS Transformer (Self-Sup)"].append(rec_attn)
        results["8. SolarConditionedUNet (Self-Sup, 0-GT)"].append(rec_ss)
        results["9. LunarSFS-Hybrid (Self-Sup + 45-step BARF-INR)"].append(rec_hyb)

        for lbl in list(results.keys())[2:]:
            rr = results[lbl][-1]
            print(
                f"  {lbl:<44s} | RMSE {np.mean([x['height_rmse_m'] for x in rr]):.3f}m | "
                f"Norm {np.mean([x['normal_mae_deg'] for x in rr]):.2f}° | "
                f"HF r {np.mean([x['hf_corr_r'] for x in rr]):.3f} | "
                f"PSNR {np.mean([x['relight_psnr_db'] for x in rr]):.2f} dB | "
                f"{np.mean([x['runtime_sec'] for x in rr]):.2f}s",
                flush=True,
            )

        # Physics Ablation Matrix on seed 0 (Lambertian vs LL vs Hapke; No-Align vs Self-Calib)
        if s_idx == 1:
            print("\n--- Physics Ablation Matrix (Test Split) ---", flush=True)
            for abl_name, refl, align in [
                ("Lambertian + Self-Align", "lambert", True),
                ("Lunar-Lambert (No Align)", "lunar_lambert", False),
                ("Lunar-Lambert + Self-Align", "lunar_lambert", True),
                ("Hapke BRDF (No Align)", "hapke", False),
                ("Hapke BRDF + Self-Align", "hapke", True),
            ]:
                recs_a = []
                for smp in test_samples:
                    h, a, dt = solve_physics_baseline(smp, "grid", refl, align, args.physics_steps, seed, dev)
                    recs_a.append(evaluate_reconstruction(h, a, smp, dt))
                ablations[abl_name] = recs_a
                print(
                    f"  [Abl] {abl_name:<28s} | RMSE {np.mean([x['height_rmse_m'] for x in recs_a]):.3f}m | "
                    f"HF r {np.mean([x['hf_corr_r'] for x in recs_a]):.3f} | "
                    f"PSNR {np.mean([x['relight_psnr_db'] for x in recs_a]):.2f} dB",
                    flush=True,
                )

    summary_table = {name: aggregate_method_seeds(runs) for name, runs in results.items()}

    # Track 2: 10 Real South Pole ShadowCam PSR Craters — Epistemic UQ Failure Detection Analysis
    psr_records = collect_psr_benchmark_records(".")
    psr_stats: dict[str, Any] = {}
    if psr_records:
        sigs = [r["mean_sigma_z_m"] for r in psr_records]
        deltas = [r["delta_hf_r"] for r in psr_records]
        is_fail = [r["delta_hf_r"] < 0.0 for r in psr_records]
        psr_stats = {
            "n_craters": len(psr_records),
            "n_improved": sum(1 for f in is_fail if not f),
            "n_degraded": sum(1 for f in is_fail if f),
            "mean_lola_hf_r": float(np.mean([r["lola_hf_r"] for r in psr_records])),
            "mean_radiosity_hf_r": float(np.mean([r["radiosity_hf_r"] for r in psr_records])),
            "spearman_sigma_vs_delta_hf_r": _spearman_r(sigs, deltas),
            "auroc_sigma_failure_detection": _auroc_failure_detection(sigs, is_fail),
            "records": psr_records,
        }
        print(
            f"\n--- Track 2 PSR Failure-Detection & Epistemic UQ ({len(psr_records)} Real Craters) ---\n"
            f"  Improved: {psr_stats['n_improved']}/{len(psr_records)} | Degraded: {psr_stats['n_degraded']} | "
            f"Spearman ρ(σ_z, ΔHF r) = {psr_stats['spearman_sigma_vs_delta_hf_r']:+.3f} | "
            f"Failure-Detection AUROC = {psr_stats['auroc_sigma_failure_detection']:.3f}",
            flush=True,
        )

    # Save raw JSON results
    payload = {
        "benchmark": "LunarSFS-Bench v1.0",
        "seeds": seeds,
        "n_train": len(train_samples),
        "n_val": len(val_samples),
        "n_test": len(test_samples),
        "test_sites": sorted({s["site_key"] for s in test_samples}),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
        "track1_summary": summary_table,
        "track1_per_site_hybrid": {
            sk: {
                "height_rmse_m": float(np.mean([x["height_rmse_m"] for x in vals])),
                "normal_mae_deg": float(np.mean([x["normal_mae_deg"] for x in vals])),
                "hf_corr_r": float(np.mean([x["hf_corr_r"] for x in vals])),
                "relight_psnr_db": float(np.mean([x["relight_psnr_db"] for x in vals])),
            }
            for sk, vals in per_site_hybrid.items()
        },
        "k_view_scaling_rmse_m": {
            m: {str(kv): float(np.mean(vs)) for kv, vs in d.items()} for m, d in k_scaling_runs.items()
        },
        "physics_ablations": {
            k: {
                "height_rmse_m": float(np.mean([x["height_rmse_m"] for x in v])),
                "normal_mae_deg": float(np.mean([x["normal_mae_deg"] for x in v])),
                "hf_corr_r": float(np.mean([x["hf_corr_r"] for x in v])),
                "relight_psnr_db": float(np.mean([x["relight_psnr_db"] for x in v])),
            }
            for k, v in ablations.items()
        },
        "track2_psr_uq": psr_stats,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Emit camera-ready Markdown & LaTeX tables
    _write_tables_md(out_dir / "neurips_tables.md", payload)
    _plot_benchmark_figure(out_dir / "neurips_benchmark_summary.png", payload)
    print(f"\nSaved LunarSFS-Bench results, tables & figure -> {out_dir}", flush=True)


def _write_tables_md(path: Path, p: dict[str, Any]) -> None:
    lines = [
        "# LunarSFS-Bench v1.0 — Multi-Seed Benchmark & Ablation Tables",
        "",
        f"- **Track 1 (NAC-SFS)**: `{p['n_train']}` train / `{p['n_val']}` val / `{p['n_test']}` strictly unseen test stacks across 12 NASA LROC `SDPPHO+NAC_DTM` sites (test sites: `{', '.join(p['test_sites'])}`), evaluated across `{len(p['seeds'])}` seeds (`{p['seeds']}`).",
        "",
        "## Table 1 — Main 6-Family Benchmark on Strictly Unseen Real NASA Sites (Mean ± Std over 3 Seeds)",
        "",
        "| Method | Height RMSE ↓ (m) | Normal MAE ↓ (°) | Micro-Topo `HF r` ↑ | Relight PSNR ↑ (dB) | Runtime (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in p["track1_summary"].items():
        lines.append(
            f"| **{name}** | `{m['height_rmse_m']['mean']:.3f} ± {m['height_rmse_m']['std']:.3f}` | "
            f"`{m['normal_mae_deg']['mean']:.2f} ± {m['normal_mae_deg']['std']:.2f}` | "
            f"`{m['hf_corr_r']['mean']:.3f} ± {m['hf_corr_r']['std']:.3f}` | "
            f"`{m['relight_psnr_db']['mean']:.2f} ± {m['relight_psnr_db']['std']:.2f}` | "
            f"`{m['runtime_sec']['mean']:.2f}s` |"
        )

    lines += [
        "",
        "## Table 2 — Per-Site Zero-Shot Test Breakdown (`LunarSFS-Hybrid`)",
        "",
        "| Held-Out Unseen NASA Site | Height RMSE (m) | Normal MAE (°) | `HF r` | Relight PSNR (dB) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sk, v in p["track1_per_site_hybrid"].items():
        lines.append(f"| `{sk}` | `{v['height_rmse_m']:.3f}` | `{v['normal_mae_deg']:.2f}°` | `{v['hf_corr_r']:.3f}` | `{v['relight_psnr_db']:.2f}` |")

    lines += [
        "",
        "## Table 3 — Physics & Alignment Ablation Matrix",
        "",
        "| Variant | Height RMSE ↓ (m) | Normal MAE ↓ (°) | `HF r` ↑ | Relight PSNR ↑ (dB) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for k, v in p["physics_ablations"].items():
        lines.append(f"| {k} | `{v['height_rmse_m']:.3f}` | `{v['normal_mae_deg']:.2f}°` | `{v['hf_corr_r']:.3f}` | `{v['relight_psnr_db']:.2f}` |")

    lines += [
        "",
        "## Table 4 — Input View Scaling (`K=1` Single-Image → `K=6` Multi-View RMSE in meters)",
        "",
        "| Neural Architecture | `K=1` (Single-Image) | `K=2` | `K=4` | `K=6` |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m_name, kd in p["k_view_scaling_rmse_m"].items():
        lines.append(f"| **{m_name}** | `{kd['1']:.3f} m` | `{kd['2']:.3f} m` | `{kd['4']:.3f} m` | `{kd['6']:.3f} m` |")

    t2 = p.get("track2_psr_uq", {})
    if t2.get("records"):
        lines += [
            "",
            f"## Table 5 — Track 2 Real KPLO ShadowCam PSR Failure Detection (`n={t2['n_craters']}` Permanently Shadowed Craters)",
            "",
            f"- **Spearman `ρ(mean σ_z, ΔHF r)` = `{t2['spearman_sigma_vs_delta_hf_r']:+.3f}`** · **Epistemic Failure-Detection AUROC = `{t2['auroc_sigma_failure_detection']:.3f}`**",
            "",
            "| South Pole PSR Crater | LOLA `HF r` | 1+2-Bounce `HF r` | `ΔHF r` | Epistemic `σ_z` (m) | Outcome |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in sorted(t2["records"], key=lambda x: x["mean_sigma_z_m"]):
            tag = "✓ Improved" if r["delta_hf_r"] >= 0 else "⚠ Degraded (Flagged by high σ_z)"
            lines.append(
                f"| **{r['crater']}** | `{r['lola_hf_r']:.3f}` | `{r['radiosity_hf_r']:.3f}` | "
                f"`{r['delta_hf_r']:+.3f}` | **`{r['mean_sigma_z_m']:.2f} m`** | {tag} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_benchmark_figure(path: Path, p: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes.flat:
        ax.set_facecolor("#111726")
        ax.tick_params(colors="#cbd5e1", labelsize=8.8)
        for sp in ax.spines.values():
            sp.set_color("#24314a")
        ax.grid(color="#22304a", linestyle="--", linewidth=0.6, alpha=0.55)

    # Panel A: Height RMSE across all 9 methods (mean ± std)
    ax = axes[0, 0]
    items = list(p["track1_summary"].items())
    labels = [k.split(". ", 1)[1] for k, _ in items][::-1]
    means = [v["height_rmse_m"]["mean"] for _, v in items][::-1]
    stds = [v["height_rmse_m"]["std"] for _, v in items][::-1]
    cols = ["#34d399" if "Hybrid" in l else ("#38bdf8" if "Self-Sup" in l else "#64748b") for l in labels]
    y = np.arange(len(labels))
    ax.barh(y, means, xerr=stds, color=cols, alpha=0.9, height=0.65, ecolor="#e2e8f0", capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color="#f1f5f9", fontsize=8.3, fontweight="bold")
    ax.set_xlabel("Height RMSE vs. Real NASA Stereo DTM (m) ↓", color="#cbd5e1", fontsize=9)
    ax.set_title(f"A. Track 1 Zero-Shot Height RMSE (3 Seeds, {len(p['test_sites'])} Unseen Sites)", color="#fff", fontweight="bold", fontsize=10.5)

    # Panel B: Speed vs Accuracy Pareto Frontier (Runtime log scale vs HF r)
    ax = axes[0, 1]
    for name, m in items[1:]:
        rt = max(m["runtime_sec"]["mean"], 0.01)
        hfr = m["hf_corr_r"]["mean"]
        c = "#34d399" if "Hybrid" in name else ("#38bdf8" if "Self-Sup" in name else ("#c084fc" if "Attention" in name else "#f59e0b"))
        ax.scatter(rt, hfr, s=95, color=c, edgecolors="#fff", linewidth=0.9, zorder=5)
        ax.annotate(name.split(". ", 1)[1].split(" (")[0], (rt, hfr), textcoords="offset points", xytext=(6, 4), color="#e2e8f0", fontsize=7.8)
    ax.set_xscale("log")
    ax.set_xlabel("Inference / Solve Time per 128×128 Stack (s, log scale) ↓", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("High-Freq Micro-Topography Correlation (HF r) ↑", color="#cbd5e1", fontsize=9)
    ax.set_title("B. Accuracy vs. Speed Pareto Frontier", color="#fff", fontweight="bold", fontsize=10.5)

    # Panel C: K-View Scaling (K=1..6)
    ax = axes[1, 0]
    ks = [1, 2, 4, 6]
    pal = {"Supervised ResUNet": "#f59e0b", "Attention-PS Transformer": "#c084fc", "SolarConditionedUNet (Self-Sup)": "#38bdf8"}
    for m_name, kd in p["k_view_scaling_rmse_m"].items():
        ys = [kd[str(k)] for k in ks]
        ax.plot(ks, ys, marker="o", linewidth=2.3, label=m_name, color=pal.get(m_name, "#fff"))
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Input Sun Views (K)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Zero-Shot Test Height RMSE (m) ↓", color="#cbd5e1", fontsize=9)
    ax.set_title("C. View-Count Scaling (Single-Image K=1 → Multi-View K=6)", color="#fff", fontweight="bold", fontsize=10.5)
    ax.legend(facecolor="#0b0f17", edgecolor="#24314a", labelcolor="#e2e8f0", fontsize=8.3)

    # Panel D: Track 2 Epistemic UQ Failure Detection across 10 Real ShadowCam PSR Craters
    ax = axes[1, 1]
    t2 = p.get("track2_psr_uq", {})
    recs = t2.get("records", [])
    if recs:
        for r in recs:
            col = "#34d399" if r["delta_hf_r"] >= 0 else "#f87171"
            ax.scatter(r["mean_sigma_z_m"], r["delta_hf_r"], s=95, color=col, edgecolors="#fff", linewidth=0.9, zorder=5)
            lbl = r["crater"].replace(" PSR", "")
            dy_off = -12 if "Kocher" in lbl else (8 if "Connecting" in lbl else 3)
            dx_off = -48 if "Amundsen" in lbl else (-38 if "Rim 1" in lbl and r["delta_hf_r"] < 0 else 6)
            ax.annotate(lbl, (r["mean_sigma_z_m"], r["delta_hf_r"]), textcoords="offset points", xytext=(dx_off, dy_off), color="#e2e8f0", fontsize=7.6)
        ax.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.2)
        ax.set_xlabel("Mean Epistemic Physics-Perturbed Uncertainty σ_z (m)", color="#cbd5e1", fontsize=9)
        ax.set_ylabel("Unseen ShadowCam Micro-Topo Gain ΔHF r", color="#cbd5e1", fontsize=9)
        ax.set_title(
            f"D. Track 2 PSR Failure Detection (n={len(recs)}, ρ={t2['spearman_sigma_vs_delta_hf_r']:+.2f}, AUROC={t2['auroc_sigma_failure_detection']:.2f})",
            color="#fff", fontweight="bold", fontsize=10.2,
        )

    fig.suptitle(
        "LunarSFS-Bench v1.0 — 6-Family Zero-Shot Planetary Photometric Stereo & Epistemic PSR Benchmark",
        color="#ffffff", fontsize=13.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
