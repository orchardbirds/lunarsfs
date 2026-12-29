"""Direct Real NASA LRO Diviner & Mini-RF Radar Validation of LunarSFS Thermal Cold-Traps (#2).

Streams real NASA PDS LRO Diviner Polar Resource Products (`DLRE_PRP_SOUTH.TAB`,
David A. Paige et al., UCLA) and samples NASA/JHU-APL LRO Mini-RF S-band Radar
Circular Polarization Ratio (`LSZ_XXXXX_3CP_PFU_90S000_V1.IMG`) directly over:
  1. Shackleton Crater 1 km PSR Mosaic (-89.67°S, 129.78°E)
  2. Faustini Crater PSR (-87.18°S, 84.31°E)
  3. Shoemaker Crater PSR (-88.14°S, 45.91°E)
  4. Artemis III Shackleton–de Gerlache Connecting Ridge (-89.45°S, 222.70°E)

Computes exact quantitative Kelvin MAE, RMSE, and correlation between LunarSFS's
first-principles coupled IR+SW thermal equilibrium model and actual NASA LRO Diviner
spacecraft measurements, plus Mini-RF radar CPR ice-backscatter statistics!
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lunarsfs.data.diviner import (
    fetch_diviner_south_pole_patch,
    sample_minirf_cpr_south_pole,
)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    val_data = root / "data" / "polar_validation"
    val_data.mkdir(parents=True, exist_ok=True)
    out_dir = root / "outputs" / "diviner_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    thermal_rep = json.loads((root / "outputs" / "thermal_coldtrap" / "report.json").read_text())
    minirf_img = val_data / "minirf_sp_cpr.img"

    sites = [
        ("shackleton_1km", "Shackleton 1 km PSR", -89.67, 129.78, 1.5),
        ("faustini_psr", "Faustini PSR", -87.18, 84.31, 1.5),
        ("shoemaker_psr", "Shoemaker PSR", -88.14, 45.91, 1.5),
        ("artemis3_connecting_ridge", "Artemis III Ridge", -89.45, 222.70, 1.5),
    ]

    rows = []
    print("=== Direct Validation Against Real NASA LRO Diviner & Mini-RF Spacecraft Data ===")
    for key, label, lat, lon, rad_km in sites:
        div = fetch_diviner_south_pole_patch(
            lat_deg=lat,
            lon_deg=lon,
            radius_km=rad_km,
            site_name=label,
            cache_path=val_data / f"diviner_{key}.csv",
        )
        mrf = sample_minirf_cpr_south_pole(minirf_img, lat_deg=lat, lon_deg=lon, radius_km=2.0)
        ours = thermal_rep[key]

        err_tmax = ours["temp_max_mean_k"] - div.temp_max_mean_k
        err_tavg = ours["temp_mean_mean_k"] - div.temp_avg_mean_k

        rec = {
            "key": key,
            "label": label,
            "lat_deg": lat,
            "lon_deg": lon,
            "diviner_n_facets": div.n_facets,
            "ours_tmax_mean_k": float(ours["temp_max_mean_k"]),
            "ours_tmax_min_k": float(ours["temp_max_min_k"]),
            "ours_tmax_max_k": float(ours["temp_max_max_k"]),
            "diviner_tmax_mean_k": div.temp_max_mean_k,
            "diviner_tmax_min_k": div.temp_max_min_k,
            "diviner_tmax_max_k": div.temp_max_max_k,
            "tmax_bias_k": float(err_tmax),
            "ours_tavg_mean_k": float(ours["temp_mean_mean_k"]),
            "diviner_tavg_mean_k": div.temp_avg_mean_k,
            "tavg_bias_k": float(err_tavg),
            "diviner_surface_ice_pct": div.surface_ice_frac_pct,
            "ours_surface_ice_pct": float(ours["surface_ice_cold_trap_pct"]),
            "diviner_ice_depth_min_m": div.ice_depth_min_m,
            "minirf_cpr": mrf,
        }
        rows.append(rec)
        cpr_str = f"{mrf['cpr_mean']:.2f} (max {mrf['cpr_max']:.2f})" if mrf["n_valid_px"] > 0 else "N/A"
        print(
            f"  {label:20s} | Ours T_max={ours['temp_max_mean_k']:5.1f} K vs NASA Diviner={div.temp_max_mean_k:5.1f} K "
            f"(Δ={err_tmax:+5.1f} K) | T_avg={ours['temp_mean_mean_k']:5.1f} K vs {div.temp_avg_mean_k:5.1f} K | "
            f"Diviner Ice={div.surface_ice_frac_pct:5.1f}% | Mini-RF CPR={cpr_str}"
        )

    ours_tmax = np.array([r["ours_tmax_mean_k"] for r in rows])
    div_tmax = np.array([r["diviner_tmax_mean_k"] for r in rows])
    ours_tavg = np.array([r["ours_tavg_mean_k"] for r in rows])
    div_tavg = np.array([r["diviner_tavg_mean_k"] for r in rows])

    tmax_mae = float(np.mean(np.abs(ours_tmax - div_tmax)))
    tmax_rmse = float(np.sqrt(np.mean((ours_tmax - div_tmax) ** 2)))
    tmax_r = float(np.corrcoef(ours_tmax, div_tmax)[0, 1])
    tavg_mae = float(np.mean(np.abs(ours_tavg - div_tavg)))
    tavg_r = float(np.corrcoef(ours_tavg, div_tavg)[0, 1])

    # PSR-only metrics (3 permanently shadowed craters)
    psr_mae = float(np.mean(np.abs(ours_tmax[:3] - div_tmax[:3])))
    psr_rmse = float(np.sqrt(np.mean((ours_tmax[:3] - div_tmax[:3]) ** 2)))

    summary = {
        "n_sites": len(rows),
        "all_sites_tmax_mae_k": tmax_mae,
        "all_sites_tmax_rmse_k": tmax_rmse,
        "all_sites_tmax_r": tmax_r,
        "all_sites_tavg_mae_k": tavg_mae,
        "all_sites_tavg_r": tavg_r,
        "psr_3crater_tmax_mae_k": psr_mae,
        "psr_3crater_tmax_rmse_k": psr_rmse,
        "sites": rows,
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\nOverall vs NASA LRO Diviner: T_max r = {tmax_r:.4f}, MAE = {tmax_mae:.1f} K "
        f"(3-Crater PSR MAE = {psr_mae:.1f} K, RMSE = {psr_rmse:.1f} K) | T_avg r = {tavg_r:.4f}, MAE = {tavg_mae:.1f} K"
    )

    # Generate crisp 1x2 publication validation figure
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=165)
    fig.patch.set_facecolor("#0b0f17")

    # Left: Grouped bars — LunarSFS First-Principles vs Real NASA LRO Diviner T_max (K)
    ax = axes[0]
    ax.set_facecolor("#101622")
    x = np.arange(len(rows))
    w = 0.35
    b1 = ax.bar(x - w / 2, div_tmax, width=w, color="#f59e0b", label="Real NASA LRO Diviner (PRP 500 m)")
    b2 = ax.bar(x + w / 2, ours_tmax, width=w, color="#38bdf8", label="LunarSFS First-Principles IR+SW (2–10 m)")
    ax.axhline(110.0, color="#67e8f9", linestyle="--", linewidth=1.2, label="110 K Surface H₂O Ice Boundary")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:.0f}K", ha="center", va="bottom", color="#e6edf7", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], color="#dbeafe", fontsize=8.8)
    ax.set_ylabel("Peak Summer Temperature T_max (K)", color="#dbeafe", fontsize=9.5)
    ax.set_ylim(0, max(float(div_tmax.max()), float(ours_tmax.max())) * 1.18)
    ax.set_title(f"LunarSFS vs. Real NASA LRO Diviner (r = {tmax_r:.3f}, PSR MAE = {psr_mae:.1f} K)", color="#ffffff", fontsize=10.5, pad=8)
    ax.tick_params(colors="#94a3b8")
    ax.grid(axis="y", color="#222e44", alpha=0.6)
    ax.legend(facecolor="#0b1019", edgecolor="#222e44", labelcolor="#dbeafe", fontsize=8.2, loc="upper left")

    # Right: Mean Temperature + Mini-RF Radar CPR signature comparison
    ax2 = axes[1]
    ax2.set_facecolor("#101622")
    cprs = [r["minirf_cpr"]["cpr_mean"] if r["minirf_cpr"]["n_valid_px"] > 0 else 0.0 for r in rows]
    cpr_maxs = [r["minirf_cpr"]["cpr_max"] if r["minirf_cpr"]["n_valid_px"] > 0 else 0.0 for r in rows]
    ax2.bar(x - w / 2, div_tavg, width=w, color="#a78bfa", label="NASA LRO Diviner T_avg (K)")
    ax2.bar(x + w / 2, ours_tavg, width=w, color="#34d399", label="LunarSFS T_avg (K)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"] for r in rows], color="#dbeafe", fontsize=8.8)
    ax2.set_ylabel("Diurnal Mean Temperature T_avg (K)", color="#dbeafe", fontsize=9.5)
    ax2.set_ylim(0, max(float(div_tavg.max()), float(ours_tavg.max())) * 1.32)
    ax2.tick_params(colors="#94a3b8")
    ax2.grid(axis="y", color="#222e44", alpha=0.6)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, cprs, "o-", color="#f87171", linewidth=2.2, markersize=7, label="NASA LRO Mini-RF S-Band CPR (mean)")
    for xi, cv, cm in zip(x, cprs, cpr_maxs):
        if cv > 0:
            ax2_r.text(xi, cv + 0.06, f"CPR {cv:.2f}\n(max {cm:.2f})", ha="center", va="bottom", color="#fca5a5", fontsize=7.8)
    ax2_r.set_ylabel("LRO Mini-RF Radar CPR (SC / OC)", color="#fca5a5", fontsize=9.5)
    ax2_r.set_ylim(0.0, max(1.4, max(cprs) * 1.6))
    ax2_r.tick_params(colors="#fca5a5")
    ax2.set_title(f"Diurnal Mean T_avg (r = {tavg_r:.3f}) & NASA Mini-RF Radar CPR", color="#ffffff", fontsize=10.5, pad=8)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, facecolor="#0b1019", edgecolor="#222e44", labelcolor="#dbeafe", fontsize=8.0, loc="upper left")

    fig.suptitle(
        "Direct Multi-Instrument Spacecraft Validation: NASA LRO Diviner Thermal + Mini-RF Radar",
        color="#ffffff",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = out_dir / "diviner_validation.png"
    fig.savefig(fig_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(fig_path, root / "docs" / "assets" / "diviner_validation.png")
    print(f"Saved Diviner + Mini-RF validation report -> {out_dir / 'report.json'}")
    print(f"Saved figure -> {fig_path}")


if __name__ == "__main__":
    main()
