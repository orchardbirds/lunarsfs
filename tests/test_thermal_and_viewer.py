"""Unit tests for sub-meter lunar thermal cold-trap physics, DTE radio visibility, and upgraded 3D viewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from lunarsfs.physics.thermal import (
    SURFACE_ICE_MAX_K,
    classify_cold_traps,
    compute_dte_visibility_map,
    compute_local_thermal_map,
    compute_sky_view_factor,
    water_ice_sublimation_rate_mm_gyr,
)
from lunarsfs.viewer import export_interactive_viewer


def test_water_ice_sublimation_paige_threshold() -> None:
    """At 102 K H2O sublimation is ~1 mm/Gyr; at 110 K ~122 mm/Gyr (Paige et al. 2010 cutoff)."""
    temps = torch.tensor([70.0, 90.0, 102.0, 110.0, 130.0])
    rates = water_ice_sublimation_rate_mm_gyr(temps)
    assert float(rates[0]) < 1e-10
    assert float(rates[1]) < 1e-3
    assert 0.2 < float(rates[2]) < 5.0
    assert 50.0 < float(rates[3]) < 250.0
    assert float(rates[4]) > 1e5

    cls = classify_cold_traps(torch.tensor([75.0, 125.0, 220.0]))
    assert cls.tolist() == [2, 1, 0]


def test_sky_view_factor_crater_vs_flat() -> None:
    """A flat plain has f_sky ~ 1.0, while a deep crater floor has significantly lower f_sky."""
    H, W = 48, 48
    flat = torch.zeros((H, W))
    sv_flat = compute_sky_view_factor(flat, pixel_scale=2.0, n_az=12, max_steps=16)
    assert float(sv_flat.mean()) > 0.99

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    r2 = xx * xx + yy * yy
    crater = -18.0 * torch.exp(-r2 / 0.12)
    sv_crater = compute_sky_view_factor(crater, pixel_scale=2.0, n_az=12, max_steps=16)
    assert float(sv_crater[H // 2, W // 2]) < 0.85


def test_dte_visibility_nearside_vs_farside_and_pole() -> None:
    """Mid-latitude nearside has 100% DTE, farside has 0% DTE, and flat South Pole has ~50% DTE."""
    flat = torch.zeros((24, 24))
    dte_a11 = compute_dte_visibility_map(flat, pixel_scale=2.0, lat_deg=0.67, lon_deg=23.47)
    assert float(dte_a11.mean()) > 0.99

    dte_far = compute_dte_visibility_map(flat, pixel_scale=2.0, lat_deg=0.0, lon_deg=180.0)
    assert float(dte_far.mean()) == 0.0

    dte_pole = compute_dte_visibility_map(flat, pixel_scale=2.0, lat_deg=-89.5, lon_deg=0.0, south_polar_stereographic=True)
    assert 0.35 < float(dte_pole.mean()) < 0.70


def test_local_thermal_polar_vs_equatorial() -> None:
    """Equatorial noon reaches ~370-400 K while a polar PSR stays cryogenic (<110 K)."""
    flat = torch.zeros((24, 24))
    th_eq = compute_local_thermal_map(flat, pixel_scale=2.0, lat_deg=0.5, n_az=16)
    assert 350.0 < th_eq.summary["temp_max_mean_k"] < 410.0

    th_psr = compute_local_thermal_map(flat, pixel_scale=2.0, lat_deg=-89.6, is_polar_psr=True)
    assert th_psr.summary["temp_max_mean_k"] < SURFACE_ICE_MAX_K
    assert th_psr.summary["surface_ice_cold_trap_pct"] == 100.0


def test_upgraded_viewer_exports_split_wipe_thermal_and_dte(tmp_path: Path) -> None:
    """Verify standalone viewer embeds prior_height, temp_max_k, dte_vis, and Split Wipe controls."""
    H, W = 32, 32
    h = np.random.default_rng(0).normal(0, 1.5, (H, W)).astype(np.float32)
    a = np.full((H, W), 0.14, dtype=np.float32)
    t = np.full((H, W), 82.0, dtype=np.float32)
    d = np.full((H, W), 0.45, dtype=np.float32)

    out = export_interactive_viewer(
        h,
        a,
        tmp_path / "test_viewer.html",
        pixel_scale=2.0,
        prior_height=np.zeros_like(h),
        temp_max_k=t,
        dte_vis=d,
        is_psr=True,
    )
    html = out.read_text(encoding="utf-8")
    assert "splitWipeBtn" in html
    assert "u_splitEnabled" in html
    assert "thermalIceMap" in html
    assert "dteCommsMap" in html
    assert "Ice Cold-Traps" in html
    assert "Earth Comms DTE" in html
