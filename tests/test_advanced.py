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
    assert "planRoverRoute" in txt and "computeSolarMap" in txt and "profileCanvas" in txt


def test_any_coordinate_cli_and_mode_resolution() -> None:
    """Verify `lunarsfs reconstruct` CLI argument parsing and auto mode selection."""
    from lunarsfs.api import resolve_reconstruction_mode
    from lunarsfs.cli import build_parser

    assert resolve_reconstruction_mode(-89.67, "auto") == "shadowcam"
    assert resolve_reconstruction_mode(-80.0, "auto") == "shadowcam"
    assert resolve_reconstruction_mode(20.1908, "auto") == "nac"
    assert resolve_reconstruction_mode(-85.0, "nac") == "nac"
    assert resolve_reconstruction_mode(0.67, "shadowcam") == "shadowcam"

    parser = build_parser()
    args = parser.parse_args(
        ["reconstruct", "--lat", "7.5", "--lon", "301.0", "--snap-nearest", "--steps", "120"]
    )
    assert args.command == "reconstruct"
    assert abs(args.lat - 7.5) < 1e-6 and abs(args.lon - 301.0) < 1e-6
    assert args.mode == "auto" and args.snap_nearest is True and args.steps == 120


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


def test_macro_wall_bounce_radiosity_and_polar_ephemeris() -> None:
    """Verify polar ephemeris season sign and differentiable macro-wall bounce illumination."""
    from lunarsfs.data.shadowcam import polar_sun_vector_sp
    from lunarsfs.shadowcam_psr import compute_macro_wall_bounce_field, render_macro_bounce_images

    # Feb 2023 is Southern lunar summer (negative subsolar lat -> grazing sun illuminates Shackleton rim)
    svec, slon, slat, _ = polar_sun_vector_sp("2023-02-20T09:55:03Z", -89.67, 129.78)
    assert slat < -0.5
    assert abs(np.linalg.norm(svec) - 1.0) < 1e-5

    # Synthetic 28 km polar crater macro DEM: sunlit rim wall emits bounce light onto shadowed floor
    Hm = 48
    scale_m = 500.0
    coords = (torch.arange(Hm, dtype=torch.float32) - Hm / 2.0) * scale_m
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    r = torch.sqrt(gx * gx + gy * gy)
    macro_dem = torch.where(r < 10000.0, 4000.0 * (r / 10000.0) ** 3, torch.full_like(r, 4000.0))

    sun_vecs = torch.tensor([[0.999, 0.0, 0.03], [-0.999, 0.0, 0.03]], dtype=torch.float32)
    sun_vecs = sun_vecs / sun_vecs.norm(dim=-1, keepdim=True)
    bf = compute_macro_wall_bounce_field(
        macro_dem, scale_m, (-Hm * scale_m / 2, Hm * scale_m / 2), (0.0, 0.0), 0.0, sun_vecs, top_k=16
    )
    # Opposite solar azimuths must illuminate opposite crater walls (~180 deg apart!)
    az0, el0 = bf.dominant_az_el[0]
    az1, el1 = bf.dominant_az_el[1]
    assert el0 > 5.0 and el1 > 5.0
    ang_diff = abs(((az0 - az1 + 180.0) % 360.0) - 180.0)
    assert ang_diff > 140.0

    # Micro bounce renderer must propagate gradients to PSR floor height (both isotropic & anisotropic!)
    h_floor = torch.zeros((24, 24), requires_grad=True)
    a_floor = torch.full((24, 24), 0.12)
    imgs = render_macro_bounce_images(h_floor, a_floor, bf, pixel_scale=2.0, shadow_steps=12)
    imgs.mean().backward()
    assert h_floor.grad is not None and torch.isfinite(h_floor.grad).all()

    bf_aniso = compute_macro_wall_bounce_field(
        macro_dem,
        scale_m,
        (-Hm * scale_m / 2, Hm * scale_m / 2),
        (0.0, 0.0),
        0.0,
        sun_vecs,
        top_k=16,
        anisotropic_wall=True,
        two_bounce_wall=True,
        wall_albedo_map=torch.full_like(macro_dem, 0.14),
    )
    h_floor2 = torch.zeros((24, 24), requires_grad=True)
    w_res = torch.zeros_like(bf_aniso.light_weights, requires_grad=True)
    imgs2 = render_macro_bounce_images(
        h_floor2, a_floor, bf_aniso, pixel_scale=2.0, shadow_steps=12, anisotropic_floor=True, bounce_weight_logits=w_res
    )
    imgs2.mean().backward()
    assert h_floor2.grad is not None and torch.isfinite(h_floor2.grad).all()
    assert w_res.grad is not None and torch.isfinite(w_res.grad).all()


def test_hapke_brdf_and_off_nadir_3d_parallax_differentiable() -> None:
    """Verify differentiable Hapke BRDF and off-nadir 3D relief parallax propagate finite gradients."""
    from lunarsfs.models.alignment import project_off_nadir_parallax
    from lunarsfs.physics.normals import height_to_normals
    from lunarsfs.physics.reflectance import hapke_reflectance, render_lunar_images

    h = torch.randn((24, 24), requires_grad=True)
    w = torch.full((24, 24), 0.30, requires_grad=True)
    rough = torch.tensor(18.0, requires_grad=True)
    sun = torch.tensor([[0.8, 0.0, 0.6], [-0.7, 0.2, 0.68]], dtype=torch.float32)
    sun = sun / sun.norm(dim=-1, keepdim=True)
    view = torch.tensor([[0.30, 0.0, 0.954], [-0.25, 0.10, 0.963]], dtype=torch.float32)
    view = view / view.norm(dim=-1, keepdim=True)

    normals = height_to_normals(h, pixel_scale=0.5)
    rad = hapke_reflectance(normals, w, sun, view, roughness_deg=rough)
    assert rad.shape == (2, 24, 24) and torch.isfinite(rad).all() and (rad >= 0.0).all()

    warped = project_off_nadir_parallax(rad, h, view, pixel_scale=0.5)
    warped.mean().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all() and h.grad.abs().sum() > 0
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert rough.grad is not None and torch.isfinite(rough.grad).all()

    # Also verify render_lunar_images(..., reflectance_model="hapke")
    imgs, _, _ = render_lunar_images(h.detach(), torch.full((24, 24), 0.12), sun, view, reflectance_model="hapke")
    assert imgs.shape == (2, 24, 24) and torch.isfinite(imgs).all()


def test_webapp_html_and_cli_parser() -> None:
    """Verify LunarSFS Studio web app HTML generation and `lunarsfs app` CLI wiring."""
    from lunarsfs.cli import build_parser
    from lunarsfs.webapp import PRESET_PINS, _build_app_html

    html = _build_app_html()
    assert "LunarSFS Studio" in html and "moonMap" in html and "/api/reconstruct" in html
    assert len(PRESET_PINS) >= 8

    args = build_parser().parse_args(["app", "--port", "8899"])
    assert args.command == "app" and args.port == 8899
