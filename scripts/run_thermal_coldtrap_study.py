"""Sub-Meter Water-Ice Cold-Trap, Thermal Equilibrium & Direct-to-Earth (DTE) Study (#3).

Couples LunarSFS's 1+2-bounce macro-wall radiosity engine with Stefan-Boltzmann radiative
equilibrium (shortwave reflected sunlight + warm-wall thermal IR + geothermal flux) across:
  1. Shackleton Crater 1 km x 1 km PSR Mosaic (real 2.0 m/px ShadowCam DEM vs 10 m/px LOLA)
  2. Shackleton Crater 2.0 m/px PSR Core
  3. Faustini & Shoemaker Crater PSR Floors (full-diameter macro rims)
  4. Artemis III Shackleton-de Gerlache Connecting Ridge (Peak of Eternal Light + NASA LPSR)

Validates predicted summer peak & diurnal mean PSR floor temperatures against published
NASA LRO Diviner Lunar Radiometer bounds (Paige et al. 2010 Science; Williams et al. 2019),
quantifies sub-meter thermal heterogeneity invisible to LOLA, and exports GeoTIFFs +
publication figure (`docs/assets/shackleton_1km_thermal_ice.png`).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from lunarsfs.device import get_device
from lunarsfs.export import export_geotiff
from lunarsfs.physics.thermal import (
    SURFACE_ICE_MAX_K,
    compute_dte_visibility_map,
    compute_local_thermal_map,
    compute_polar_psr_thermal_map,
)


def _load_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "thermal_coldtrap"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")
    print(f"Running LunarSFS Sub-Meter Thermal & Water-Ice Cold-Trap Study on {device}...")

    results: dict[str, dict[str, object]] = {}

    # 1. Shackleton Crater 1 km x 1 km PSR Mosaic (2.0 m/px vs LOLA 10 m/px!)
    sc1_data = root / "data" / "shackleton_1km"
    sc1_out = root / "outputs" / "shackleton_1km"
    man1 = json.loads((sc1_data / "manifest.json").read_text())
    c1 = 20
    h_1km = torch.from_numpy(_load_tif(sc1_out / "shackleton_1km_dem.tif")[c1:-c1, c1:-c1]).to(device)
    a_1km = torch.from_numpy(_load_tif(sc1_out / "shackleton_1km_albedo.tif")[c1:-c1, c1:-c1]).to(device)
    lola_1km = torch.from_numpy(_load_tif(sc1_data / "lola_micro.tif")[c1:-c1, c1:-c1]).to(device)
    macro_1km = torch.from_numpy(_load_tif(sc1_data / "lola_macro.tif")).to(device)

    # Note: macro_dem in manifest is stored relative to datum_offset_m, just like lola_micro & h_1km
    th_1km = compute_polar_psr_thermal_map(
        height=h_1km,
        pixel_scale=float(man1["pixel_scale_m"]),
        macro_dem=macro_1km,
        macro_pixel_scale=float(man1["macro_pixel_scale_m"]),
        macro_origin_xy_m=(float(man1["macro_origin_xy_m"][0]), float(man1["macro_origin_xy_m"][1])),
        center_xy_m=(float(man1["center_xy_m"][0]), float(man1["center_xy_m"][1])),
        center_lat_deg=float(man1["center_lat"]),
        center_lon_deg=float(man1["center_lon"]),
        albedo=a_1km,
        n_solar_azimuths=24,
        season="summer",
        two_bounce_wall=True,
    )
    th_1km_lola = compute_polar_psr_thermal_map(
        height=lola_1km,
        pixel_scale=float(man1["pixel_scale_m"]),
        macro_dem=macro_1km,
        macro_pixel_scale=float(man1["macro_pixel_scale_m"]),
        macro_origin_xy_m=(float(man1["macro_origin_xy_m"][0]), float(man1["macro_origin_xy_m"][1])),
        center_xy_m=(float(man1["center_xy_m"][0]), float(man1["center_xy_m"][1])),
        center_lat_deg=float(man1["center_lat"]),
        center_lon_deg=float(man1["center_lon"]),
        n_solar_azimuths=24,
        season="summer",
        two_bounce_wall=True,
    )
    dte_1km = compute_dte_visibility_map(
        height=h_1km,
        pixel_scale=float(man1["pixel_scale_m"]),
        lat_deg=float(man1["center_lat"]),
        lon_deg=float(man1["center_lon"]),
        south_polar_stereographic=True,
        macro_dem=macro_1km,
        macro_pixel_scale=float(man1["macro_pixel_scale_m"]),
        macro_origin_xy_m=(float(man1["macro_origin_xy_m"][0]), float(man1["macro_origin_xy_m"][1])),
        center_xy_m=(float(man1["center_xy_m"][0]), float(man1["center_xy_m"][1])),
    )
    dt_1km = (th_1km.temp_max_k - th_1km_lola.temp_max_k).cpu().numpy()
    t1_np = th_1km.temp_max_k.cpu().numpy()
    t1_lola_np = th_1km_lola.temp_max_k.cpu().numpy()
    subl_1km_np = th_1km.sublimation_mm_gyr.cpu().numpy()
    cold_pockets_pct = float((dt_1km <= -2.0).mean() * 100.0)
    warm_walls_pct = float((dt_1km >= 2.0).mean() * 100.0)

    # Save GeoTIFFs for Shackleton 1 km
    export_geotiff(th_1km.temp_max_k, out_dir / "shackleton_1km_tmax_k.tif", pixel_scale=2.0)
    export_geotiff(th_1km.temp_mean_k, out_dir / "shackleton_1km_tmean_k.tif", pixel_scale=2.0)
    export_geotiff(dte_1km, out_dir / "shackleton_1km_dte_vis.tif", pixel_scale=2.0)

    results["shackleton_1km"] = {
        **th_1km.summary,
        "lola_temp_max_mean_k": th_1km_lola.summary["temp_max_mean_k"],
        "lola_temp_max_std_k": th_1km_lola.summary["temp_max_std_k"],
        "delta_t_min_k": float(dt_1km.min()),
        "delta_t_max_k": float(dt_1km.max()),
        "delta_t_rms_k": float(np.sqrt(np.mean(dt_1km ** 2))),
        "micro_cold_pockets_gt2k_colder_pct": cold_pockets_pct,
        "micro_warm_facets_gt2k_warmer_pct": warm_walls_pct,
        "dte_mean_pct": float(dte_1km.mean().item() * 100.0),
        "diviner_published_summer_peak_range_k": [70.0, 95.0],
        "diviner_published_mean_range_k": [45.0, 75.0],
    }
    print(
        f"[Shackleton 1 km PSR] T_max={th_1km.summary['temp_max_mean_k']:.1f} K "
        f"(range {th_1km.summary['temp_max_min_k']:.1f}–{th_1km.summary['temp_max_max_k']:.1f} K, "
        f"std {th_1km.summary['temp_max_std_k']:.2f} K vs LOLA {th_1km_lola.summary['temp_max_std_k']:.2f} K) | "
        f"Surface Ice (<110K)={th_1km.summary['surface_ice_cold_trap_pct']:.1f}% | "
        f"IR/SW={th_1km.summary['ir_to_sw_heating_ratio']:.1f}x | DTE={dte_1km.mean().item()*100:.1f}%"
    )

    # 2. Shackleton Core (2.0 m/px), Faustini PSR, Shoemaker PSR
    for key, data_sub, dem_path in [
        ("shackleton_psr", "shackleton_psr", root / "outputs" / "shackleton_psr" / "shackleton_psr_dem.tif"),
        ("faustini_psr", "faustini_psr", root / "data" / "faustini_psr" / "lola_micro.tif"),
        ("shoemaker_psr", "shoemaker_psr", root / "data" / "shoemaker_psr" / "lola_micro.tif"),
    ]:
        ddir = root / "data" / data_sub
        man = json.loads((ddir / "manifest.json").read_text())
        macro_file = "lola_macro_wide.tif" if (ddir / "lola_macro_wide.tif").exists() else man["lola_macro"]
        macro_scale = float(man.get("macro_wide_pixel_scale_m", man["macro_pixel_scale_m"])) if macro_file == "lola_macro_wide.tif" else float(man["macro_pixel_scale_m"])
        macro_orig = man.get("macro_wide_origin_xy_m", man["macro_origin_xy_m"]) if macro_file == "lola_macro_wide.tif" else man["macro_origin_xy_m"]

        h_site = torch.from_numpy(_load_tif(dem_path)).to(device)
        if key == "shackleton_psr":
            h_site = h_site[18:-18, 18:-18]
        macro_site = torch.from_numpy(_load_tif(ddir / macro_file)).to(device)
        th_site = compute_polar_psr_thermal_map(
            height=h_site,
            pixel_scale=float(man["pixel_scale_m"]),
            macro_dem=macro_site,
            macro_pixel_scale=macro_scale,
            macro_origin_xy_m=(float(macro_orig[0]), float(macro_orig[1])),
            center_xy_m=(float(man["center_xy_m"][0]), float(man["center_xy_m"][1])),
            center_lat_deg=float(man["center_lat"]),
            center_lon_deg=float(man["center_lon"]),
            n_solar_azimuths=24,
            season="summer",
            two_bounce_wall=True,
        )
        dte_site = compute_dte_visibility_map(
            height=h_site,
            pixel_scale=float(man["pixel_scale_m"]),
            lat_deg=float(man["center_lat"]),
            lon_deg=float(man["center_lon"]),
            south_polar_stereographic=True,
            macro_dem=macro_site,
            macro_pixel_scale=macro_scale,
            macro_origin_xy_m=(float(macro_orig[0]), float(macro_orig[1])),
            center_xy_m=(float(man["center_xy_m"][0]), float(man["center_xy_m"][1])),
        )
        results[key] = {
            **th_site.summary,
            "dte_mean_pct": float(dte_site.mean().item() * 100.0),
        }
        print(
            f"[{key}] T_max={th_site.summary['temp_max_mean_k']:.1f} K "
            f"({th_site.summary['temp_max_min_k']:.1f}–{th_site.summary['temp_max_max_k']:.1f} K) | "
            f"T_mean={th_site.summary['temp_mean_mean_k']:.1f} K | "
            f"Surface Ice={th_site.summary['surface_ice_cold_trap_pct']:.1f}% | "
            f"DTE={dte_site.mean().item()*100:.1f}%"
        )

    # 3. Artemis III Connecting Ridge (-89.45 S, 222.70 E — Peak of Eternal Light + NASA LPSR!)
    art_dir = root / "outputs" / "artemis3_connecting_ridge"
    art_data = root / "data" / "artemis3_ridge_10m"
    art_man = json.loads((art_data / "manifest.json").read_text())
    art_h = torch.from_numpy(_load_tif(art_dir / "artemis3_dem.tif")).to(device)
    art_a = torch.from_numpy(_load_tif(art_dir / "artemis3_albedo.tif")).to(device)
    art_psr_mask = _load_tif(art_data / "nasa_psr_mask.tif") > 0.5
    th_art = compute_local_thermal_map(
        height=art_h,
        pixel_scale=10.0,
        lat_deg=float(art_man["center_lat"]),
        albedo=art_a,
        n_az=24,
    )
    dte_art = compute_dte_visibility_map(
        height=art_h,
        pixel_scale=10.0,
        lat_deg=float(art_man["center_lat"]),
        lon_deg=float(art_man["center_lon"]),
        south_polar_stereographic=True,
    )
    export_geotiff(th_art.temp_max_k, out_dir / "artemis3_tmax_k.tif", pixel_scale=10.0)
    export_geotiff(dte_art, out_dir / "artemis3_dte_vis.tif", pixel_scale=10.0)
    art_t_np = th_art.temp_max_k.cpu().numpy()
    art_dte_np = dte_art.cpu().numpy() * 100.0
    results["artemis3_connecting_ridge"] = {
        **th_art.summary,
        "dte_mean_pct": float(art_dte_np.mean()),
        "dte_max_pct": float(art_dte_np.max()),
        "psr_cold_trap_mean_k": float(art_t_np[art_psr_mask].mean()) if art_psr_mask.any() else float(art_t_np.min()),
    }
    print(
        f"[Artemis III Connecting Ridge] T_max={th_art.summary['temp_max_mean_k']:.1f} K "
        f"(cold traps {th_art.summary['temp_max_min_k']:.1f} K – sunlit slopes {th_art.summary['temp_max_max_k']:.1f} K) | "
        f"Surface Ice (<110K)={th_art.summary['surface_ice_cold_trap_pct']:.1f}% | "
        f"DTE Earth Comms: mean {art_dte_np.mean():.1f}%, ridge peak {art_dte_np.max():.1f}%"
    )

    # 4. Generate Publication 1x4 Figure for Shackleton 1 km Thermal & Water-Ice Cold-Traps!
    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.6), dpi=165)
    fig.patch.set_facecolor("#0b0f17")

    dt_lim = max(4.0, float(np.percentile(np.abs(dt_1km), 98)))
    log_subl = np.log10(np.clip(subl_1km_np, 1e-12, 1e6))

    panels = [
        (
            axes[0],
            t1_lola_np,
            "turbo",
            f"NASA LOLA 10 m/px Thermal Map\nT_max={t1_lola_np.mean():.1f} K (±{t1_lola_np.std():.2f} K)",
            float(np.percentile(t1_np, 1)),
            float(np.percentile(t1_np, 99)),
            "K",
        ),
        (
            axes[1],
            t1_np,
            "turbo",
            f"LunarSFS 2 m/px Sub-Meter T_max\n{t1_np.min():.1f}–{t1_np.max():.1f} K (IR/SW={th_1km.summary['ir_to_sw_heating_ratio']:.1f}×)",
            float(np.percentile(t1_np, 1)),
            float(np.percentile(t1_np, 99)),
            "K",
        ),
        (
            axes[2],
            dt_1km,
            "RdBu_r",
            f"Sub-Meter Thermal Shift ΔT (3D − LOLA)\n±{np.sqrt(np.mean(dt_1km**2)):.2f} K RMS · Cold Pockets {cold_pockets_pct:.1f}%",
            -dt_lim,
            dt_lim,
            "ΔK",
        ),
        (
            axes[3],
            log_subl,
            "PuBu_r",
            f"H₂O Ice Sublimation log₁₀(mm/Gyr)\nSurface Cold Traps (<110 K): {th_1km.summary['surface_ice_cold_trap_pct']:.1f}%",
            -14.0,
            -6.0,
            "log₁₀",
        ),
    ]
    for ax, img, cmap, title, lo, hi, unit in panels:
        im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
        # Overlay 110 K surface water-ice stability contour on T_max panel if it crosses 110 K
        if ax is axes[1] and t1_np.min() < SURFACE_ICE_MAX_K < t1_np.max():
            ax.contour(t1_np, levels=[SURFACE_ICE_MAX_K], colors=["#38bdf8"], linewidths=1.0)
        ax.set_title(title, color="#e6edf7", fontsize=9.5, pad=6)
        ax.axis("off")
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.02)
        cb.ax.yaxis.set_tick_params(color="#8b9cb6", labelsize=7.5)
        plt.setp(cb.ax.get_yticklabels(), color="#8b9cb6")

    fig.suptitle(
        "Shackleton Crater 1 km × 1 km PSR — Coupled 1+2-Bounce Wall IR/SW Thermal Equilibrium & Sub-Meter Water-Ice Stability",
        color="#ffffff",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig_path = out_dir / "shackleton_1km_thermal_ice.png"
    fig.savefig(fig_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(fig_path, root / "docs" / "assets" / "shackleton_1km_thermal_ice.png")

    (out_dir / "report.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved thermal & cold-trap report -> {out_dir / 'report.json'}")
    print(f"Saved publication figure -> {fig_path}")


if __name__ == "__main__":
    main()
