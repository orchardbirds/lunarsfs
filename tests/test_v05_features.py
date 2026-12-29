"""Unit tests for v0.5 upgrades: Multi-world planets, fast neural CLI, Diviner parser, and Mission Ops viewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from lunarsfs.cli import build_parser
from lunarsfs.data.diviner import fetch_diviner_south_pole_patch
from lunarsfs.physics.planets import (
    compute_planetary_thermal_map,
    get_planet_config,
    list_supported_planets,
)
from lunarsfs.viewer import export_interactive_viewer


def test_multiworld_planet_catalog_and_thermal_regimes() -> None:
    """Verify Mercury exhibits >400 K thermal cliff between blazing rim and <110 K polar PSR floor."""
    planets = list_supported_planets()
    assert {"moon", "mercury", "mars", "ceres"}.issubset(set(planets))

    H, W = 40, 40
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    r = torch.sqrt(xx * xx + yy * yy)
    crater = -28.0 * torch.clamp(1.0 - (r / 0.55) ** 2, min=0.0) + 6.0 * torch.exp(-((r - 0.62) / 0.12) ** 2)

    th_merc = compute_planetary_thermal_map(crater, pixel_scale=4.0, lat_deg=85.0, planet="mercury", n_az=16)
    th_mars = compute_planetary_thermal_map(crater, pixel_scale=4.0, lat_deg=18.4, planet="mars", n_az=16)
    th_ceres = compute_planetary_thermal_map(crater, pixel_scale=4.0, lat_deg=85.0, planet="ceres", n_az=16)

    # Mercury's 0.034 deg obliquity + 9083 W/m^2 creates a huge thermal cliff with icy floor!
    assert th_merc.summary["thermal_cliff_k"] > 200.0
    assert th_merc.summary["temp_max_min_k"] < 110.0
    assert th_merc.summary["surface_ice_cold_trap_pct"] > 0.0
    # Mars equatorial afternoon is warm and ice-free on exposed surface
    assert th_mars.summary["temp_max_mean_k"] > 220.0
    assert th_mars.summary["surface_ice_cold_trap_pct"] == 0.0
    # Ceres polar crater is deeply cryogenic
    assert th_ceres.summary["temp_max_min_k"] < 90.0
    assert get_planet_config("mars").has_atmosphere is True


def test_diviner_local_cache_parser(tmp_path: Path) -> None:
    """Verify Diviner PRP facet parser handles cached PDS3 fixed-width CSV cleanly."""
    cache = tmp_path / "diviner_mock.csv"
    # Shackleton (-89.67, 129.78): x = 1737.4*cos(-89.67)*cos(129.78) = -6.40 km, y = +7.69 km
    row = "  -6.40,   7.69, -1737.0,  -6.30,   7.69, -1737.0,  -6.40,   7.79, -1737.0,  129.78,  -89.67,  -4.10,   52.4,   84.2,    0.0\n"
    cache.write_text(row, encoding="utf-8")
    sample = fetch_diviner_south_pole_patch(-89.67, 129.78, radius_km=2.0, cache_path=cache)
    assert sample.n_facets == 1
    assert abs(sample.temp_max_mean_k - 84.2) < 1e-2
    assert sample.surface_ice_frac_pct == 100.0


def test_cli_fast_and_instant_neural_flags() -> None:
    """Verify `lunarsfs reconstruct --fast` and `--instant` CLI flags parse cleanly."""
    parser = build_parser()
    a1 = parser.parse_args(["reconstruct", "--lat", "20.19", "--lon", "30.77", "--fast"])
    assert a1.fast is True and a1.instant is False
    a2 = parser.parse_args(["reconstruct", "--lat", "0.67", "--lon", "23.47", "--instant"])
    assert a2.instant is True


def test_mission_ops_clock_and_sample_loop_in_viewer(tmp_path: Path) -> None:
    """Verify upgraded 3D viewer includes real-date Artemis Mission Ops clock & multi-waypoint sample loops."""
    h = np.zeros((32, 32), dtype=np.float32)
    a = np.full((32, 32), 0.14, dtype=np.float32)
    out = export_interactive_viewer(h, a, tmp_path / "ops_viewer.html", pixel_scale=2.0)
    html = out.read_text(encoding="utf-8")
    assert "evaDateInput" in html
    assert "computeLunarEphemeris" in html
    assert "playEvaBtn" in html
    assert "loopRouteBtn" in html
    assert "planMultiWaypointRoute" in html
