"""Uncertainty-aware Artemis/CLPS landing hazard and 3D boulder catalog analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from lunarsfs.data.synthetic import _gaussian_blur_2d


@dataclass
class BoulderRecord:
    """Morphological measurements for a single detected 3D lunar boulder."""

    boulder_id: int
    east_m: float
    south_m: float
    diameter_m: float
    height_m: float
    volume_m3: float
    height_uncertainty_m: float


@dataclass
class LandingSiteCandidate:
    """Candidate touchdown pad ranked by uncertainty-aware safety margin."""

    rank: int
    east_m: float
    south_m: float
    max_slope_deg: float
    ucb_slope_deg: float
    max_roughness_m: float
    mean_uncertainty_m: float
    safety_score: float


@dataclass
class HazardAnalysisResult:
    """Full Artemis-style terrain hazard assessment and 3D boulder catalog."""

    slope_deg: np.ndarray               # (H, W) nominal local slope (deg)
    ucb_slope_deg: np.ndarray           # (H, W) conservative +2σ slope (deg)
    roughness_m: np.ndarray             # (H, W) detrended positive relief (m)
    safe_pad_mask: np.ndarray           # (H, W) bool mask of safe lander touchdown centers
    boulders: list[BoulderRecord] = field(default_factory=list)
    top_landing_sites: list[LandingSiteCandidate] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)


def analyze_landing_hazards(
    height: torch.Tensor | np.ndarray,
    pixel_scale: float = 0.5,
    uncertainty: torch.Tensor | np.ndarray | None = None,
    lander_diameter_m: float = 8.0,
    max_safe_slope_deg: float = 10.0,
    max_safe_rock_m: float = 0.45,
    min_boulder_height_m: float = 0.65,
    top_k_sites: int = 3,
) -> HazardAnalysisResult:
    """Compute conservative slope/roughness hazard maps, 3D boulder catalog, and top landing pads."""
    h_t = (
        height.detach().cpu().float()
        if isinstance(height, torch.Tensor)
        else torch.as_tensor(height, dtype=torch.float32)
    )
    H, W = h_t.shape
    if uncertainty is not None:
        u_t = (
            uncertainty.detach().cpu().float()
            if isinstance(uncertainty, torch.Tensor)
            else torch.as_tensor(uncertainty, dtype=torch.float32)
        )
    else:
        u_t = torch.zeros_like(h_t)

    # 1. Local slope (degrees) + conservative +2σ upper-confidence-bound slope
    h_np = h_t.numpy()
    u_np = u_t.numpy()
    gy, gx = np.gradient(h_np, pixel_scale)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    slope_deg = np.degrees(np.arctan(grad_mag)).astype(np.float32)

    # Worst-case +2σ height differential across a 2-pixel baseline adds to slope uncertainty
    ucb_grad = grad_mag + (2.0 * u_np) / max(2.0 * pixel_scale, 1e-4)
    ucb_slope_deg = np.degrees(np.arctan(ucb_grad)).astype(np.float32)

    # 2. Detrended local roughness / positive protrusion above local ~5 m terrain baseline
    baseline_sigma_px = max(2.0, 2.5 / pixel_scale)
    local_trend = _gaussian_blur_2d(h_t, sigma_px=baseline_sigma_px).numpy()
    roughness_m = np.maximum(h_np - local_trend, 0.0).astype(np.float32)

    # 3. Automated 3D boulder detection & volume cataloging via local-peak flood segmentation
    boulders = _catalog_3d_boulders(
        roughness_m, u_np, pixel_scale=pixel_scale, min_height_m=min_boulder_height_m
    )

    # 4. Circular lander-footprint safety evaluation via max-pooling over footprint radius
    rad_px = max(1, int(round((0.5 * lander_diameter_m) / pixel_scale)))
    k = 2 * rad_px + 1
    yy, xx = np.ogrid[-rad_px : rad_px + 1, -rad_px : rad_px + 1]
    disk = (xx * xx + yy * yy) <= (rad_px * rad_px)

    # Evaluate footprint worst-case slope and roughness cleanly using sliding windows
    pad = rad_px
    slope_p = np.pad(slope_deg, pad, mode="edge")
    ucb_p = np.pad(ucb_slope_deg, pad, mode="edge")
    rough_p = np.pad(roughness_m, pad, mode="edge")
    unc_p = np.pad(u_np, pad, mode="edge")

    # Fast strided views (H, W, k, k)
    from numpy.lib.stride_tricks import sliding_window_view

    w_slope = sliding_window_view(slope_p, (k, k))
    w_ucb = sliding_window_view(ucb_p, (k, k))
    w_rough = sliding_window_view(rough_p, (k, k))
    w_unc = sliding_window_view(unc_p, (k, k))

    fp_max_slope = np.where(disk, w_slope, -1.0).max(axis=(-2, -1))
    fp_max_ucb = np.where(disk, w_ucb, -1.0).max(axis=(-2, -1))
    fp_max_rough = np.where(disk, w_rough, -1.0).max(axis=(-2, -1))
    fp_mean_unc = (w_unc * disk).sum(axis=(-2, -1)) / max(int(disk.sum()), 1)

    # Exclude outer border where footprint would clip image edge
    margin = max(rad_px + 2, 6)
    interior = np.zeros((H, W), dtype=bool)
    interior[margin:-margin, margin:-margin] = True

    safe_pad_mask = (
        interior
        & (fp_max_slope <= max_safe_slope_deg)
        & (fp_max_rough <= max_safe_rock_m)
    )

    # Continuous safety score (higher = flatter, smoother, lower uncertainty)
    score_map = (
        1.0
        - 0.45 * (fp_max_ucb / max(max_safe_slope_deg, 1.0))
        - 0.45 * (fp_max_rough / max(max_safe_rock_m, 0.1))
        - 0.10 * (fp_mean_unc / 0.25)
    )
    score_map = np.where(interior, score_map, -1e9)

    # Greedily select top_k non-overlapping candidate landing pads
    top_sites: list[LandingSiteCandidate] = []
    avail = score_map.copy()
    min_sep_px = max(k, int(round((1.5 * lander_diameter_m) / pixel_scale)))
    for rank in range(1, top_k_sites + 1):
        flat_idx = int(np.argmax(avail))
        if avail.ravel()[flat_idx] < -1e8:
            break
        r, c = divmod(flat_idx, W)
        top_sites.append(
            LandingSiteCandidate(
                rank=rank,
                east_m=float(c * pixel_scale),
                south_m=float(r * pixel_scale),
                max_slope_deg=float(fp_max_slope[r, c]),
                ucb_slope_deg=float(fp_max_ucb[r, c]),
                max_roughness_m=float(fp_max_rough[r, c]),
                mean_uncertainty_m=float(fp_mean_unc[r, c]),
                safety_score=float(score_map[r, c]),
            )
        )
        r0, r1 = max(0, r - min_sep_px), min(H, r + min_sep_px + 1)
        c0, c1 = max(0, c - min_sep_px), min(W, c + min_sep_px + 1)
        avail[r0:r1, c0:c1] = -1e9

    safe_pct = float(100.0 * safe_pad_mask[interior].mean()) if interior.any() else 0.0
    summary = {
        "mean_slope_deg": float(slope_deg[interior].mean()) if interior.any() else float(slope_deg.mean()),
        "p95_slope_deg": float(np.percentile(slope_deg[interior], 95)) if interior.any() else float(np.percentile(slope_deg, 95)),
        "safe_landing_area_pct": safe_pct,
        "num_boulders_detected": float(len(boulders)),
        "max_boulder_height_m": float(max((b.height_m for b in boulders), default=0.0)),
        "total_boulder_volume_m3": float(sum(b.volume_m3 for b in boulders)),
    }

    return HazardAnalysisResult(
        slope_deg=slope_deg,
        ucb_slope_deg=ucb_slope_deg,
        roughness_m=roughness_m,
        safe_pad_mask=safe_pad_mask,
        boulders=boulders,
        top_landing_sites=top_sites,
        summary=summary,
    )


def _catalog_3d_boulders(
    roughness_m: np.ndarray,
    uncertainty_m: np.ndarray,
    pixel_scale: float,
    min_height_m: float = 0.65,
) -> list[BoulderRecord]:
    """Detect protruding 3D boulders via connected components above threshold."""
    H, W = roughness_m.shape
    margin = 4
    mask = np.zeros((H, W), dtype=bool)
    mask[margin:-margin, margin:-margin] = roughness_m[margin:-margin, margin:-margin] >= (0.35 * min_height_m)

    visited = np.zeros((H, W), dtype=bool)
    records: list[BoulderRecord] = []
    cell_area = pixel_scale * pixel_scale

    for r in range(margin, H - margin):
        for c in range(margin, W - margin):
            if not mask[r, c] or visited[r, c]:
                continue
            # BFS flood-fill connected positive-relief component
            queue = [(r, c)]
            visited[r, c] = True
            pixels: list[tuple[int, int]] = []
            while queue:
                cr, cc = queue.pop()
                pixels.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        queue.append((nr, nc))

            if len(pixels) < 3:
                continue
            rs = np.array([p[0] for p in pixels])
            cs = np.array([p[1] for p in pixels])
            vals = roughness_m[rs, cs]
            peak_h = float(vals.max())
            if peak_h < min_height_m:
                continue

            area_m2 = len(pixels) * cell_area
            equiv_diam = float(2.0 * np.sqrt(area_m2 / np.pi))
            # Filter out long continuous crater rim ridges (huge footprint area)
            if equiv_diam > 14.0:
                continue

            peak_idx = int(np.argmax(vals))
            pr, pc = int(rs[peak_idx]), int(cs[peak_idx])
            vol = float(vals.sum() * cell_area)
            records.append(
                BoulderRecord(
                    boulder_id=len(records) + 1,
                    east_m=float(pc * pixel_scale),
                    south_m=float(pr * pixel_scale),
                    diameter_m=equiv_diam,
                    height_m=peak_h,
                    volume_m3=vol,
                    height_uncertainty_m=float(uncertainty_m[pr, pc]),
                )
            )

    records.sort(key=lambda b: b.height_m, reverse=True)
    for i, b in enumerate(records, start=1):
        b.boulder_id = i
    return records
