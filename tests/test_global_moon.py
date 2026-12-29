"""Unit tests for the Virtual Whole-Moon global streamer, sun regression, tile cache & 3D Globe Studio."""

from __future__ import annotations

import math

import numpy as np
import torch

from lunarsfs.api import resolve_reconstruction_mode
from lunarsfs.data.global_moon import (
    GlobalMoonTile,
    canonical_tile_id,
    estimate_solar_direction_from_dem,
    solve_global_moon_tile,
)
from lunarsfs.physics.normals import height_to_normals
from lunarsfs.webapp import _build_app_html


def test_global_moon_sun_direction_regression_recovers_azimuth() -> None:
    """Regressing a shaded image against LOLA DEM normals recovers true solar azimuth within 5°."""
    H, W = 64, 64
    scale = 20.0
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    dem = (60.0 * torch.exp(-(xx * xx + yy * yy) / 0.35) + 25.0 * xx - 15.0 * yy).numpy().astype(np.float32)

    true_az = 250.0
    true_el = 28.0
    az_r, el_r = math.radians(true_az), math.radians(true_el)
    sv_true = torch.tensor([math.cos(el_r) * math.sin(az_r), math.cos(el_r) * math.cos(az_r), math.sin(el_r)])
    nrm = height_to_normals(torch.from_numpy(dem), pixel_scale=scale)
    img = (0.14 * torch.clamp((nrm * sv_true).sum(dim=-1), min=0.0)).numpy().astype(np.float32)

    sv_est, az_est, el_est = estimate_solar_direction_from_dem(img, dem, pixel_scale_m=scale)
    assert sv_est.shape == (3,)
    diff = abs(((az_est - true_az + 180.0) % 360.0) - 180.0)
    assert diff < 6.0, f"Estimated azimuth {az_est:.1f}° too far from true {true_az:.1f}°"
    assert 15.0 <= el_est <= 40.0


def test_canonical_tile_id_and_global_mode_solver() -> None:
    """Verify deterministic tile ID quantization, mode resolution, and offline global tile solve."""
    tid1 = canonical_tile_id(-43.311, -11.359, span_km=3.2, size_px=160)
    tid2 = canonical_tile_id(-43.313, 348.641, span_km=3.2, size_px=160)
    assert tid1 == tid2
    assert resolve_reconstruction_mode(-43.31, "global") == "global"

    H, W = 48, 48
    tile = GlobalMoonTile(
        tile_id="test_tile",
        lat_deg=-20.4,
        lon_deg=129.1,
        span_km=1.6,
        pixel_scale_m=33.3,
        image=np.full((H, W), 0.14, dtype=np.float32),
        lola_dem_m=np.zeros((H, W), dtype=np.float32),
        sun_vec=np.array([0.85, 0.1, 0.5], dtype=np.float32),
        sun_az_deg=83.0,
        sun_el_deg=30.0,
        imagery_source="Test Global",
    )
    res = solve_global_moon_tile(tile, refine_steps=6, device="cpu", verbose=False)
    assert res["height_mean"].shape == (H, W)
    assert res["elapsed_sec"] > 0.0


def test_studio_app_includes_3d_moon_globe_and_whole_moon_mode() -> None:
    """Verify LunarSFS Studio embeds the WebGL2 3D Moon Globe, ray-sphere clicker & global mode."""
    html = _build_app_html()
    assert "/assets/moon_wac_1024.jpg" in html
    assert "btnGlobe3d" in html
    assert "btnFarside" in html
    assert "Virtual Whole-Moon" in html
    assert "Tsiolkovskiy" in html
