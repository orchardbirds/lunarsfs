"""Seamless Hann-windowed overlapping tiled solver for large lunar regions."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from lunarsfs.data.synthetic import SyntheticLunarScene
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.solver import SolverConfig, evaluate_reconstruction, solve_photometric_stereo


@dataclass
class TiledReconstructionResult:
    """Stitched heightfield, albedo map, overlap-consistency std, and metrics."""

    height_pred: torch.Tensor
    albedo_pred: torch.Tensor
    relight_pred: torch.Tensor
    num_tiles: int
    elapsed_sec: float
    metrics: dict[str, float]


def _hann_2d(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Smooth 2D raised-cosine window with positive floor for seamless tile blending."""
    wy = torch.hann_window(h, periodic=False, device=device, dtype=dtype).clamp(min=0.05)
    wx = torch.hann_window(w, periodic=False, device=device, dtype=dtype).clamp(min=0.05)
    return wy.unsqueeze(1) * wx.unsqueeze(0)


def _tile_starts(total: int, tile_size: int, overlap: int) -> list[int]:
    if total <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    starts = list(range(0, total - tile_size, stride))
    if not starts or starts[-1] != total - tile_size:
        starts.append(total - tile_size)
    return starts


def solve_tiled_photometric_stereo(
    scene: SyntheticLunarScene,
    config: SolverConfig,
    tile_size: int = 128,
    overlap: int = 32,
    init_albedo: float = 0.12,
    verbose: bool = True,
) -> TiledReconstructionResult:
    """Reconstruct arbitrarily large lunar patches by solving overlapping tiles and Hann-blending."""
    H, W = scene.height_gt.shape
    device = scene.height_gt.device
    dtype = scene.height_gt.dtype

    row_starts = _tile_starts(H, tile_size, overlap)
    col_starts = _tile_starts(W, tile_size, overlap)
    total_tiles = len(row_starts) * len(col_starts)

    h_accum = torch.zeros((H, W), device=device, dtype=dtype)
    a_accum = torch.zeros((H, W), device=device, dtype=dtype)
    w_accum = torch.zeros((H, W), device=device, dtype=dtype)

    t0 = time.perf_counter()
    tile_idx = 0
    for r0 in row_starts:
        r1 = min(H, r0 + tile_size)
        for c0 in col_starts:
            c1 = min(W, c0 + tile_size)
            tile_idx += 1
            if verbose:
                print(f"[TiledSFS] Solving tile {tile_idx}/{total_tiles} (rows {r0}:{r1}, cols {c0}:{c1})")

            sub_scene = SyntheticLunarScene(
                height_gt=scene.height_gt[r0:r1, c0:c1],
                albedo_gt=scene.albedo_gt[r0:r1, c0:c1],
                height_lola=scene.height_lola[r0:r1, c0:c1],
                pixel_scale=scene.pixel_scale,
                train_images=scene.train_images[:, r0:r1, c0:c1],
                train_sun_vecs=scene.train_sun_vecs,
                train_view_vecs=scene.train_view_vecs,
                train_sun_az_el=scene.train_sun_az_el,
                test_images=scene.test_images[:, r0:r1, c0:c1],
                test_sun_vecs=scene.test_sun_vecs,
                test_view_vecs=scene.test_view_vecs,
                test_sun_az_el=scene.test_sun_az_el,
                boulder_mask=scene.boulder_mask[r0:r1, c0:c1],
                true_shift_dx_px=scene.true_shift_dx_px,
                true_shift_dy_px=scene.true_shift_dy_px,
                true_rot_rad=scene.true_rot_rad,
                true_gain=scene.true_gain,
            )

            model = MultiResHeightAlbedoGrid(sub_scene.height_lola, init_albedo=init_albedo)
            res = solve_photometric_stereo(
                model,
                sub_scene,
                config,
                model_name=f"Tile{tile_idx}",
                verbose=False,
            )

            win = _hann_2d(r1 - r0, c1 - c0, device=device, dtype=dtype)
            # Align tile piston to LOLA prior mean before blending so seams vanish smoothly
            h_tile = res.height_pred
            h_tile = h_tile - (h_tile.mean() - sub_scene.height_lola.mean())

            h_accum[r0:r1, c0:c1] += win * h_tile
            a_accum[r0:r1, c0:c1] += win * res.albedo_pred
            w_accum[r0:r1, c0:c1] += win

    elapsed = time.perf_counter() - t0
    height_pred = h_accum / w_accum.clamp(min=1e-6)
    albedo_pred = a_accum / w_accum.clamp(min=1e-6)

    metrics, relight_pred = evaluate_reconstruction(
        scene, height_pred, albedo_pred, shadow_steps=config.shadow_steps
    )
    metrics["num_tiles"] = float(total_tiles)
    return TiledReconstructionResult(
        height_pred=height_pred.detach(),
        albedo_pred=albedo_pred.detach(),
        relight_pred=relight_pred.detach(),
        num_tiles=total_tiles,
        elapsed_sec=elapsed,
        metrics=metrics,
    )
