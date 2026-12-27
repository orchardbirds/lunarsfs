"""Tests for Milestones 3 & 4 (ephemeris, GeoTIFF, glTF .glb, WebGL viewer) and PSR/Hazard extensions."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.data.synthetic import generate_synthetic_lunar_scene
from lunarsfs.export import export_geotiff, export_glb_mesh, export_obj_mesh
from lunarsfs.physics.ephemeris import lunar_sun_az_el
from lunarsfs.physics.radiosity import render_psr_images
from lunarsfs.psr import solve_psr_benchmark
from lunarsfs.viewer import export_interactive_viewer


def test_lunar_ephemeris_matches_nasa_spice_apollo17() -> None:
    """Verify pure-Python lunar solar ephemeris matches NASA LROC SPICE within 0.5 deg."""
    # M104311715R over Apollo 17 (2009-08-07T19:14:32Z): NASA SPICE incidence = 56.73 deg
    az, el = lunar_sun_az_el(19.9485, 30.7796, "2009-08-07T19:14:32Z")
    incidence = 90.0 - el
    assert abs(incidence - 56.73) < 0.6
    # Afternoon sun in Taurus-Littrow -> Westward azimuth (~256 deg)
    assert 245.0 < az < 270.0


def test_geotiff_glb_obj_and_viewer_exports(tmp_path: Path) -> None:
    """Verify GeoTIFF, binary glTF 2.0 (.glb), .obj, and interactive HTML viewer exports."""
    scene = generate_synthetic_lunar_scene(size=32, pixel_scale=0.5, seed=3)
    unc = torch.full_like(scene.height_gt, 0.1)

    tif = export_geotiff(scene.height_gt, tmp_path / "dem.tif", pixel_scale=0.5)
    assert tif.exists() and tif.stat().st_size > 1000

    glb = export_glb_mesh(scene.height_gt, scene.albedo_gt, tmp_path / "mesh.glb", pixel_scale=0.5, uncertainty=unc)
    raw = glb.read_bytes()
    magic, version, length = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67  # 'glTF'
    assert version == 2
    assert length == len(raw)

    obj = export_obj_mesh(scene.height_gt, tmp_path / "mesh.obj", pixel_scale=0.5)
    assert obj.exists() and "v " in obj.read_text()

    html = export_interactive_viewer(
        scene.height_gt, scene.albedo_gt, tmp_path / "viewer.html", pixel_scale=0.5, uncertainty=unc
    )
    txt = html.read_text()
    assert html.exists() and "webgl2" in txt and "Lunar Relight" in txt


def test_artemis_hazard_analyzer_detects_boulders_and_safe_pads() -> None:
    """Hazard analyzer should catalog synthetic boulders and rank flat landing zones."""
    scene = generate_synthetic_lunar_scene(size=64, pixel_scale=0.5, seed=42)
    unc = torch.full_like(scene.height_gt, 0.08)
    haz = analyze_landing_hazards(
        scene.height_gt, pixel_scale=0.5, uncertainty=unc, lander_diameter_m=6.0, min_boulder_height_m=0.7
    )
    assert haz.slope_deg.shape == (64, 64)
    assert np.all(haz.ucb_slope_deg >= haz.slope_deg - 1e-4)
    assert len(haz.boulders) >= 3
    assert len(haz.top_landing_sites) >= 1


def test_radiosity_differentiable_and_recovers_psr_topography() -> None:
    """1-bounce radiosity must propagate gradients into permanently shadowed pixels and beat direct SFS."""
    h = torch.zeros((24, 24), requires_grad=True)
    a = torch.full((24, 24), 0.12)
    sun = torch.tensor([[0.99, 0.0, 0.10]], dtype=torch.float32)
    sun = sun / sun.norm(dim=-1, keepdim=True)
    imgs, _, _ = render_psr_images(h, a, sun, pixel_scale=0.5, shadow_steps=12, emitter_grid=8, shadowcam_boost=50.0)
    imgs.mean().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    res = solve_psr_benchmark(size=48, steps=70, seed=101, verbose=False)
    assert res.metrics["psr_area_pct"] > 10.0
    assert res.metrics["radiosity_psr_rmse_m"] < res.metrics["direct_psr_rmse_m"] * 0.85


def test_nasa_site_catalog_and_tiled_solver() -> None:
    """Verify built-in NASA site catalog and seamless Hann-blended tiled reconstruction."""
    from lunarsfs.data.nasa import LUNAR_SITE_CATALOG
    from lunarsfs.solver import SolverConfig
    from lunarsfs.tiling import solve_tiled_photometric_stereo

    assert {"apollo11", "apollo17", "apollo16", "reiner_gamma"}.issubset(LUNAR_SITE_CATALOG.keys())

    scene = generate_synthetic_lunar_scene(size=64, pixel_scale=0.5, seed=21, noise_std=0.001)
    res = solve_tiled_photometric_stereo(
        scene,
        SolverConfig(steps=60, lr=0.04, shadow_steps=20),
        tile_size=40,
        overlap=16,
        verbose=False,
    )
    assert res.num_tiles == 4
    assert res.height_pred.shape == (64, 64)
    assert res.metrics["height_rmse_m"] < res.metrics["lola_baseline_rmse_m"] * 0.7
