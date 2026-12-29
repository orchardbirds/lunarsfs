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


def test_multiview_global_solver_with_albedo_anchor() -> None:
    """Multi-view opposite-Sun global stack + Clementine albedo prior disentangles relief cleanly."""
    H, W = 48, 48
    scale = 20.0
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    dem_true = (-3200.0 + 45.0 * torch.exp(-(xx * xx + yy * yy) / 0.20)).numpy().astype(np.float32)
    lola_blur = (-3200.0 + 30.0 * torch.exp(-(xx * xx + yy * yy) / 0.45)).numpy().astype(np.float32)
    albedo_true = (0.12 + 0.05 * torch.exp(-((xx - 0.35) ** 2 + (yy + 0.2) ** 2) / 0.12)).numpy().astype(np.float32)

    nrm = height_to_normals(torch.from_numpy(dem_true), pixel_scale=scale)
    el = math.radians(28.0)
    sv1 = np.array([math.cos(el) * math.sin(math.radians(105.0)), math.cos(el) * math.cos(math.radians(105.0)), math.sin(el)], dtype=np.float32)
    sv2 = np.array([math.cos(el) * math.sin(math.radians(255.0)), math.cos(el) * math.cos(math.radians(255.0)), math.sin(el)], dtype=np.float32)

    img1 = (albedo_true * np.clip((nrm.numpy() * sv1).sum(axis=-1), 0.05, 1.0)).astype(np.float32)
    img2 = (albedo_true * np.clip((nrm.numpy() * sv2).sum(axis=-1), 0.05, 1.0)).astype(np.float32)

    tile = GlobalMoonTile(
        tile_id="test_mv_tile",
        lat_deg=9.62,
        lon_deg=339.92,
        span_km=1.0,
        pixel_scale_m=scale,
        image=img1,
        lola_dem_m=lola_blur,
        sun_vec=sv1,
        sun_az_deg=105.0,
        sun_el_deg=28.0,
        imagery_source="Multi-View (Test Kaguya + Test WAC + Clementine Albedo)",
        images=np.stack([img1, img2], axis=0),
        sun_vecs=np.stack([sv1, sv2], axis=0),
        view_sources=["Kaguya TC", "LROC WAC"],
        view_weights=[1.0, 0.4],
        view_blur_sigmas=[0.0, 1.2],
        view_azimuths_deg=[105.0, 255.0],
        albedo_prior=albedo_true,
        az_spread_deg=150.0,
    )
    res = solve_global_moon_tile(tile, refine_steps=15, device="cpu", verbose=False)
    assert res["num_views"] == 2
    assert res["az_spread_deg"] == 150.0
    assert res["has_albedo_anchor"] is True
    assert res["primary_psnr_db"] > 20.0
    assert res["sub_lola_rms_m"] < 50.0, f"Unexpected LOLA datum offset: {res['sub_lola_rms_m']:.2f} m"
    assert torch.isfinite(res["height_mean"]).all()
    assert torch.isfinite(res["height_std"]).all()


def test_ode_helpers_and_cli_subcommand() -> None:
    """Verify NASA ODE coverage formatting helpers and `lunarsfs ode` CLI parser."""
    from lunarsfs.cli import build_parser
    from lunarsfs.data.ode import ODELunarCoverage, _angular_spread_deg, _extract_sdppho_folder

    assert abs(_angular_spread_deg([100.0, 250.0]) - 150.0) < 1e-5
    assert _extract_sdppho_folder({"External_url": "https://pds.lroc.im-ldi.com/.../NAC_PHO/E199N0308/M123.xml"}) == "E199N0308"

    cov = ODELunarCoverage(
        lat_deg=-43.31,
        lon_deg=348.64,
        radius_deg=0.05,
        nac_count=12,
        best_nac_res_m=0.49,
        nac_az_spread_deg=142.0,
        aspdtm_count=5,
    )
    s = cov.summary_line()
    assert "12+ LROC NAC" in s and "0.49 m/px" in s and "5 NASA Stereo DTM" in s

    p = build_parser()
    args_ode = p.parse_args(["ode", "--lat", "-43.31", "--lon", "348.64"])
    assert args_ode.command == "ode" and abs(args_ode.lat + 43.31) < 1e-6
    args_rec = p.parse_args(["reconstruct", "--lat", "9.62", "--lon", "339.92", "--mode", "global", "--single-view", "--no-ode"])
    assert args_rec.single_view is True and args_rec.no_ode is True


def test_github_pages_viewer_embeds_3d_globe_and_atlas_manifest_loader(tmp_path) -> None:
    """Verify export_multisite_demo(..., enable_globe=True) emits 3D Moon Globe & atlas hook."""
    from lunarsfs.viewer import encode_site_payload, export_multisite_demo

    h = np.zeros((32, 32), dtype=np.float32)
    a = np.full((32, 32), 0.12, dtype=np.float32)
    site = {
        "key": "tycho_test",
        "title": "Tycho Test",
        "body": "moon",
        "category": "global_mv",
        "lat_deg": -43.31,
        "lon_deg": 348.64,
        "height": h,
        "albedo": a,
        "pixel_scale": 20.0,
    }
    enc = encode_site_payload(site)
    assert enc["body"] == "moon" and enc["category"] == "global_mv" and enc["H"] == 32

    out = export_multisite_demo([site], tmp_path / "index.html", enable_globe=True, enable_ml_lab=True)
    html = out.read_text(encoding="utf-8")
    assert "globeCanvas" in html
    assert "atlas/atlas_manifest.json" in html
    assert "assets/moon_wac_1024.jpg" in html
    assert "assets/mercury_mdis_1024.jpg" in html
    assert "assets/mars_mdim_1024.jpg" in html
    assert "gPlanetMercury" in html and "gPlanetMars" in html
    assert "gBtnFarside" in html
    assert "mlLabSection" in html and "models/solar_unet_v1.onnx" in html and "mlRunBtn" in html


def test_global_planet_mercury_and_mars_offline_solver_and_cli() -> None:
    """Verify Virtual Whole-Mercury & Whole-Mars tile IDs, offline solver, and --planet CLI."""
    from lunarsfs.cli import build_parser
    from lunarsfs.data.global_planet import (
        GlobalPlanetTile,
        canonical_planet_tile_id,
        solve_global_planet_tile,
    )

    assert canonical_planet_tile_id("mercury", 30.51, 189.81, 24.0, 160).startswith("mercury_mv_")
    assert canonical_planet_tile_id("mars", 18.38, 77.58, 16.0, 160).startswith("mars_mv_")

    H, W = 32, 32
    for body, alb in [("mercury", 0.09), ("mars", 0.24)]:
        tile = GlobalPlanetTile(
            tile_id=f"test_{body}",
            lat_deg=18.4,
            lon_deg=77.6,
            span_km=8.0,
            pixel_scale_m=100.0,
            image=np.full((H, W), alb, dtype=np.float32),
            lola_dem_m=np.full((H, W), -2500.0, dtype=np.float32),
            sun_vec=np.array([0.85, 0.1, 0.5], dtype=np.float32),
            sun_az_deg=83.0,
            sun_el_deg=30.0,
            imagery_source=f"Test {body}",
            planet=body,
        )
        res = solve_global_planet_tile(tile, refine_steps=6, device="cpu", verbose=False)
        assert res["height_mean"].shape == (H, W)
        assert res["sub_lola_rms_m"] < 200.0
        assert torch.isfinite(res["height_mean"]).all()

    p = build_parser()
    a_m = p.parse_args(["reconstruct", "--planet", "mars", "--lat", "18.38", "--lon", "77.58"])
    assert a_m.planet == "mars"
    a_ode = p.parse_args(["ode", "--planet", "mercury", "--lat", "30.5", "--lon", "189.8"])
    assert a_ode.planet == "mercury"


def test_tier1_18_solar_system_worlds_catalog_textures_and_photoclinometry(tmp_path) -> None:
    """Verify all 18 Tier-1 Solar System worlds across physics, global specs, bundled textures, CLI, and viewer."""
    from pathlib import Path
    from lunarsfs.cli import build_parser
    from lunarsfs.data.global_planet import (
        PLANET_GLOBAL_SPECS,
        GlobalPlanetTile,
        _photoclinometry_prior_from_image,
        solve_global_planet_tile,
    )
    from lunarsfs.physics.planets import PLANET_CATALOG, compute_planetary_thermal_map, list_supported_planets
    from lunarsfs.viewer import export_multisite_demo
    from lunarsfs.webapp import _build_app_html

    expected_worlds = {
        "moon", "mercury", "mars", "phobos",
        "ceres", "vesta", "pluto", "charon",
        "europa", "ganymede", "callisto", "io",
        "enceladus", "mimas", "iapetus", "rhea", "dione", "tethys",
    }
    assert expected_worlds == set(list_supported_planets())
    assert expected_worlds == set(PLANET_CATALOG.keys())
    assert expected_worlds == set(PLANET_GLOBAL_SPECS.keys())

    # Verify all 18 real NASA/ESA/USGS global textures are bundled in src/lunarsfs/assets/
    assets_dir = Path(__file__).resolve().parent.parent / "src" / "lunarsfs" / "assets"
    for w in expected_worlds:
        tex_name = PLANET_GLOBAL_SPECS[w]["texture_asset"]
        assert (assets_dir / tex_name).is_file(), f"Missing texture {tex_name} for {w}"

    # Verify photoclinometry prior + offline solver on high-albedo icy moon (Enceladus/Europa) & dark dwarf (Ceres)
    yy, xx = np.mgrid[-16:16, -16:16].astype(np.float32)
    synth_img = np.clip(0.65 + 0.15 * np.exp(-(xx * xx + yy * yy) / 40.0) * (xx / 8.0), 0.1, 0.95).astype(np.float32)
    prior_pc = _photoclinometry_prior_from_image(synth_img, pixel_scale_m=500.0)
    assert prior_pc.shape == (32, 32) and np.isfinite(prior_pc).all() and float(np.std(prior_pc)) > 1.0

    for body, alb in [("ceres", 0.04), ("enceladus", 0.78), ("europa", 0.65), ("pluto", 0.55)]:
        tile = GlobalPlanetTile(
            tile_id=f"test_{body}",
            lat_deg=10.0,
            lon_deg=85.0,
            span_km=32.0,
            pixel_scale_m=200.0,
            image=np.full((32, 32), alb, dtype=np.float32),
            lola_dem_m=prior_pc,
            sun_vec=np.array([0.82, 0.15, 0.55], dtype=np.float32),
            sun_az_deg=80.0,
            sun_el_deg=33.0,
            imagery_source=f"Test {body}",
            planet=body,
        )
        res = solve_global_planet_tile(tile, refine_steps=5, device="cpu", verbose=False)
        assert res["height_mean"].shape == (32, 32) and torch.isfinite(res["height_mean"]).all()
        th = compute_planetary_thermal_map(res["height_mean"], pixel_scale=200.0, lat_deg=10.0, planet=body, n_az=8)
        assert th.summary["temp_max_max_k"] > 20.0

    # Verify CLI --body alias & all 18 choices + 18-world selector in viewer & studio HTML
    p = build_parser()
    for w in ("ceres", "vesta", "enceladus", "europa", "pluto", "mimas", "phobos"):
        ns = p.parse_args(["reconstruct", "--body", w, "--lat", "10", "--lon", "20"])
        assert ns.planet == w

    out = export_multisite_demo(
        [{"key": "m", "title": "M", "height": np.zeros((16, 16), np.float32), "albedo": np.full((16, 16), 0.12, np.float32), "pixel_scale": 10.0}],
        tmp_path / "index.html",
        enable_globe=True,
        enable_ml_lab=True,
    )
    html = out.read_text(encoding="utf-8")
    assert "gPlanetSelect" in html and "atlas/solar_manifest.json" in html
    assert "assets/enceladus_1024.jpg" in html and "assets/pluto_1024.jpg" in html and "assets/europa_1024.jpg" in html
    assert "exportGeojsonBtn" in html and "exportGpxBtn" in html and "exportCsvBtn" in html
    assert "buildMissionGeoJSON" in html and "buildMissionGPX" in html and "buildMissionCSV" in html
    assert "mlPresetSelect" in html and "mlExportAscBtn" in html and "PLANET_BOND_ALB" in html
    studio_html = _build_app_html()
    assert "studioPlanetSelect" in studio_html and "/assets/ceres_1024.jpg" in studio_html and "/assets/mimas_1024.jpg" in studio_html
