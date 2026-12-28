"""Kilometer-Scale (1 km × 1 km at 2.0 m/px) Shackleton Crater PSR 3D Mosaic (#2).

Demonstrates spatially varying two-scale macro-wall radiosity stitched seamlessly across
a 3 × 3 overlapping tiled grid (500 × 500 px = 1,000 m × 1,000 m inside 100% permanent shadow!):
  - Recomputes the physical 1+2-bounce macro-wall light field at EVERY tile's true `(cx, cy)`
    coordinate inside Shackleton Crater (eliminating single-point floor transfer error!).
  - Runs Epistemic Physics-Perturbed UQ on every tile and blends seamlessly with 2D Hann windows.
  - Exports full 1 km GeoTIFFs, 3D glTF mesh, Artemis III kilometer-scale landing hazard map,
    and a high-res publication mosaic figure (`docs/assets/shackleton_1km_mosaic.png`).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.data.shadowcam import RealShadowCamPSRData, load_shadowcam_psr_stack
from lunarsfs.device import get_device
from lunarsfs.export import export_geotiff, export_glb_mesh
from lunarsfs.shadowcam_psr import solve_real_shadowcam_psr
from lunarsfs.viewer import export_interactive_viewer


def _hann_2d(h: int, w: int, device: torch.device) -> torch.Tensor:
    wy = torch.hann_window(h, periodic=False, device=device).clamp(min=1e-3)
    wx = torch.hann_window(w, periodic=False, device=device).clamp(min=1e-3)
    return wy.unsqueeze(1) * wx.unsqueeze(0)


def solve_tiled_shadowcam_psr(
    data: RealShadowCamPSRData,
    tile_size: int = 200,
    stride: int = 150,
    steps: int = 140,
    ensemble_size: int = 3,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, object]:
    """Run spatially varying 1+2-bounce radiosity + epistemic UQ over overlapping tiles & Hann-blend."""
    t0 = time.perf_counter()
    H, W = data.height_lola.shape
    device = data.height_lola.device
    scale = data.pixel_scale

    # Build tile start indices covering [0, H) and [0, W) cleanly
    def _starts(total: int) -> list[int]:
        if total <= tile_size:
            return [0]
        pts = list(range(0, total - tile_size + 1, stride))
        if pts[-1] != total - tile_size:
            pts.append(total - tile_size)
        return pts

    r_starts = _starts(H)
    c_starts = _starts(W)
    n_tiles = len(r_starts) * len(c_starts)
    if verbose:
        print(
            f"Solving {H}×{W} ({H*scale:.0f}m × {W*scale:.0f}m) PSR mosaic in "
            f"{len(r_starts)}×{len(c_starts)}={n_tiles} overlapping {tile_size}×{tile_size} tiles "
            f"(spatially varying 1+2-bounce radiosity + Epistemic UQ)..."
        )

    h_acc = torch.zeros((H, W), device=device)
    u_acc = torch.zeros((H, W), device=device)
    a_acc = torch.zeros((H, W), device=device)
    w_acc = torch.zeros((H, W), device=device)
    hann = _hann_2d(tile_size, tile_size, device)

    # Full-mosaic top-left in South Polar Stereographic
    cx0, cy0 = data.center_xy_m
    mosaic_left = cx0 - 0.5 * W * scale
    mosaic_top = cy0 + 0.5 * H * scale

    tile_hf_lola, tile_hf_3d = [], []
    t_idx = 0
    for r0 in r_starts:
        for c0 in c_starts:
            t_idx += 1
            r1, c1 = r0 + tile_size, c0 + tile_size
            # Exact physical center (X, Y) of THIS tile inside Shackleton Crater!
            tcx = mosaic_left + (c0 + 0.5 * tile_size) * scale
            tcy = mosaic_top - (r0 + 0.5 * tile_size) * scale

            tile_data = RealShadowCamPSRData(
                site_name=f"{data.site_name} [tile {t_idx}/{n_tiles}]",
                pixel_scale=scale,
                macro_pixel_scale=data.macro_pixel_scale,
                center_xy_m=(tcx, tcy),
                height_lola=data.height_lola[r0:r1, c0:c1],
                psr_mask=data.psr_mask[r0:r1, c0:c1],
                macro_dem=data.macro_dem,
                macro_origin_xy_m=data.macro_origin_xy_m,
                train_images=data.train_images[:, r0:r1, c0:c1],
                train_meta=data.train_meta,
                test_images=data.test_images[:, r0:r1, c0:c1],
                test_meta=data.test_meta,
                geo=data.geo,
            )
            res = solve_real_shadowcam_psr(
                tile_data,
                steps=steps,
                ensemble_size=ensemble_size,
                seed=seed + t_idx * 7,
                verbose=False,
                two_bounce_wall=True,
                physics_perturbed_uq=True,
            )
            h_acc[r0:r1, c0:c1] += res.height_mean * hann
            u_acc[r0:r1, c0:c1] += res.height_std * hann
            a_acc[r0:r1, c0:c1] += res.albedo_mean * hann
            w_acc[r0:r1, c0:c1] += hann

            tile_hf_lola.append(res.metrics["lola_only_hf_r"])
            tile_hf_3d.append(res.metrics["radiosity_3d_hf_r"])
            if verbose:
                print(
                    f"  Tile {t_idx:2d}/{n_tiles} @ (X={tcx:.0f}m, Y={tcy:.0f}m) | "
                    f"LOLA HF r={res.metrics['lola_only_hf_r']:.3f} -> 3D HF r={res.metrics['radiosity_3d_hf_r']:.3f} | "
                    f"sub-LOLA RMS={res.metrics['sub_lola_relief_rms_m']:.2f}m | σ_z={res.metrics['mean_uncertainty_m']:.2f}m"
                )

    height_mosaic = h_acc / w_acc.clamp(min=1e-6)
    unc_mosaic = u_acc / w_acc.clamp(min=1e-6)
    albedo_mosaic = a_acc / w_acc.clamp(min=1e-6)
    elapsed = time.perf_counter() - t0

    return {
        "height_mean": height_mosaic,
        "height_std": unc_mosaic,
        "albedo_mean": albedo_mosaic,
        "num_tiles": n_tiles,
        "mean_lola_hf_r": float(np.mean(tile_hf_lola)),
        "mean_3d_hf_r": float(np.mean(tile_hf_3d)),
        "elapsed_sec": elapsed,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data" / "shackleton_1km"
    out_dir = root / "outputs" / "shackleton_1km"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")

    manifest_path = data_dir / "manifest.json"
    data = load_shadowcam_psr_stack(manifest_path, device=device)
    print(f"Loaded {data.site_name}: {data.height_lola.shape} at {data.pixel_scale} m/px ({data.train_images.shape[0]} train, {data.test_images.shape[0]} test)")

    res = solve_tiled_shadowcam_psr(
        data, tile_size=200, stride=150, steps=140, ensemble_size=3, seed=42, verbose=True
    )
    h_m = res["height_mean"]
    u_m = res["height_std"]
    a_m = res["albedo_mean"]

    # Crop outer 20 px margin -> spotless 920 m × 920 m kilometer-scale PSR mosaic
    c = 20
    h_np = h_m[c:-c, c:-c].cpu().numpy()
    u_np = u_m[c:-c, c:-c].cpu().numpy()
    a_np = a_m[c:-c, c:-c].cpu().numpy()
    lola_np = data.height_lola[c:-c, c:-c].cpu().numpy()
    dz_np = h_np - lola_np

    export_geotiff(h_m, out_dir / "shackleton_1km_dem.tif", geo=data.geo, pixel_scale=data.pixel_scale)
    export_geotiff(u_m, out_dir / "shackleton_1km_uncertainty.tif", geo=data.geo, pixel_scale=data.pixel_scale)
    export_geotiff(a_m, out_dir / "shackleton_1km_albedo.tif", geo=data.geo, pixel_scale=data.pixel_scale)
    # Downsample 2x for compact glTF & snappy 60 FPS WebGL viewer
    h_250 = torch.nn.functional.interpolate(torch.from_numpy(h_np)[None, None], size=(230, 230), mode="bilinear", align_corners=True)[0, 0]
    a_250 = torch.nn.functional.interpolate(torch.from_numpy(a_np)[None, None], size=(230, 230), mode="bilinear", align_corners=True)[0, 0]
    u_250 = torch.nn.functional.interpolate(torch.from_numpy(u_np)[None, None], size=(230, 230), mode="bilinear", align_corners=True)[0, 0]
    export_glb_mesh(h_250, a_250, out_dir / "shackleton_1km_3d.glb", pixel_scale=4.0)

    haz = analyze_landing_hazards(torch.from_numpy(h_np), pixel_scale=2.0, uncertainty=torch.from_numpy(u_np), lander_diameter_m=15.0, min_boulder_height_m=1.5)
    export_interactive_viewer(
        h_250,
        a_250,
        out_dir / "shackleton_1km_viewer.html",
        pixel_scale=4.0,
        uncertainty=u_250,
        title="LunarSFS — Shackleton Crater 1 km × 1 km PSR Mosaic (Real ShadowCam)",
        subtitle="Seamless 9-Tile Spatially Varying 1+2-Bounce Radiosity + Epistemic UQ inside 100% Permanent Shadow",
    )

    # Save crisp 1×4 publication mosaic overview figure
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.5), dpi=165)
    fig.patch.set_facecolor("#0b0f17")
    obs_img = data.test_images[0, c:-c, c:-c].cpu().numpy()
    dlim = max(1.5, float(np.percentile(np.abs(dz_np), 98)))

    panels = [
        (axes[0], obs_img, "gray", "Unseen Real NASA ShadowCam\n(920 m × 920 m · 100% PSR)", np.percentile(obs_img, 2), np.percentile(obs_img, 98)),
        (axes[1], h_np, "viridis", f"Stitched 2.0 m/px 3D PSR DEM\nRelief: {h_np.max()-h_np.min():.1f} m ({res['num_tiles']} Hann tiles)", np.percentile(h_np, 2), np.percentile(h_np, 98)),
        (axes[2], dz_np, "RdBu_r", f"Recovered Sub-LOLA Relief Δz\nHF r: {res['mean_lola_hf_r']:.2f} (LOLA) → {res['mean_3d_hf_r']:.2f} (3D)", -dlim, dlim),
        (axes[3], haz.ucb_slope_deg, "RdYlGn_r", f"Artemis +2σ Epistemic Slope\nSafe (<10°): {haz.summary['safe_landing_area_pct']:.1f}% · σ_z={u_np.mean():.2f}m", 0.0, 22.0),
    ]
    for ax, img, cmap, title, lo, hi in panels:
        im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, color="#e6edf7", fontsize=9.8, pad=6)
        ax.axis("off")
        cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.02)
        cb.ax.yaxis.set_tick_params(color="#8b9cb6", labelsize=7.5)
        plt.setp(cb.ax.get_yticklabels(), color="#8b9cb6")

    fig.suptitle(
        "Shackleton Crater 1 km × 1 km Permanently Shadowed Floor — Spatially Varying Tiled 1+2-Bounce Radiosity Mosaic",
        color="#ffffff",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig_path = out_dir / "shackleton_1km_mosaic.png"
    fig.savefig(fig_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(fig_path, root / "docs" / "assets" / "shackleton_1km_mosaic.png")

    report = {
        "site_name": data.site_name,
        "extent_m": 1000.0,
        "crop_extent_m": float(h_np.shape[0] * 2.0),
        "pixel_scale_m": 2.0,
        "num_tiles": res["num_tiles"],
        "mean_lola_hf_r": res["mean_lola_hf_r"],
        "mean_3d_hf_r": res["mean_3d_hf_r"],
        "gain_pct": 100.0 * (res["mean_3d_hf_r"] - res["mean_lola_hf_r"]) / max(res["mean_lola_hf_r"], 1e-4),
        "sub_lola_relief_rms_m": float(np.sqrt(np.mean(dz_np ** 2))),
        "mean_epistemic_sigma_m": float(u_np.mean()),
        "relief_m": float(h_np.max() - h_np.min()),
        "hazard_summary": haz.summary,
        "elapsed_sec": res["elapsed_sec"],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("\n=== Shackleton 1 km × 1 km PSR Mosaic Summary ===")
    print(f"Tiles: {res['num_tiles']} | Time: {res['elapsed_sec']:.1f}s | Relief: {report['relief_m']:.1f} m")
    print(f"Tile-Mean Unseen ShadowCam HF r: {res['mean_lola_hf_r']:.3f} (LOLA) -> {res['mean_3d_hf_r']:.3f} ({report['gain_pct']:+.1f}%)")
    print(f"Sub-LOLA Relief RMS: {report['sub_lola_relief_rms_m']:.2f} m | Mean Epistemic σ_z: {report['mean_epistemic_sigma_m']:.2f} m | Safe Area: {haz.summary['safe_landing_area_pct']:.1f}%")


if __name__ == "__main__":
    main()
