"""Build the checkpointed 18-World Solar System Atlas Sweep (Moon, Mars, Mercury + all 15 Tier 1 worlds).

Streams real NASA/ESA/USGS global DEMs & mosaics, runs neural-physics multi-view SFS + planetary
thermophysics + landing hazard analysis on Apple Silicon MPS/CUDA/CPU, and exports compact
WebGL2 JSON tiles + `docs/atlas/solar_manifest.json` for the interactive 18-World 3D Globe.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lunarsfs.analysis.hazards import analyze_landing_hazards
from lunarsfs.data.global_planet import PLANET_GLOBAL_SPECS, fetch_global_planet_tile, solve_global_planet_tile
from lunarsfs.device import get_device
from lunarsfs.physics.planets import compute_planetary_thermal_map, get_planet_config
from lunarsfs.physics.thermal import compute_dte_visibility_map
from lunarsfs.viewer import encode_site_payload


@dataclass(frozen=True)
class SolarLandmark:
    tile_id: str
    planet: str
    title: str
    lat_deg: float
    lon_deg: float
    span_km: float | None = None
    note: str = ""


SOLAR_LANDMARKS: list[SolarLandmark] = [
    # --- MOON GLOBAL SWEEP (10 iconic regions across Nearside, Farside, Maria, Highlands, Basins) ---
    SolarLandmark("moon_copernicus", "moon", "Copernicus Crater", 9.62, 339.92, 3.2, "Iconic terraced complex crater with central peaks & bright ejecta rays."),
    SolarLandmark("moon_tycho", "moon", "Tycho Central Peak", -43.31, 348.64, 3.2, "Young 108 Myr ray crater with 2 km impact-melt draped central peak."),
    SolarLandmark("moon_tsiolkovskiy", "moon", "Tsiolkovskiy Farside", -20.40, 129.10, 3.2, "Radio-quiet lunar farside crater with dark basalt mare floor & bright central peak."),
    SolarLandmark("moon_aristarchus", "moon", "Aristarchus Plateau", 23.73, 312.51, 3.2, "Brightest large lunar crater & pyroclastic volcanic plateau."),
    SolarLandmark("moon_orientale", "moon", "Mare Orientale Rim", -19.40, 267.20, 3.2, "Multi-ring impact basin on the western limb exposing deep lunar crust."),
    SolarLandmark("moon_plato", "moon", "Plato Crater Rim", 51.62, 350.62, 3.2, "Lava-flooded northern highlands crater famed for dramatic low-sun rim shadows."),
    SolarLandmark("moon_clavius", "moon", "Clavius Highlands", -58.62, 345.27, 3.2, "Ancient 231 km southern highland basin where SOFIA detected sunlit H2O."),
    SolarLandmark("moon_schrodinger", "moon", "Schrödinger Basin", -75.00, 132.40, 3.2, "Farside peak-ring basin & NASA CLPS / Artemis farside science target."),
    SolarLandmark("moon_kepler", "moon", "Kepler Ray Crater", 8.12, 322.00, 3.2, "Fresh Copernican-age crater across Oceanus Procellarum."),
    SolarLandmark("moon_marius_hills", "moon", "Marius Hills Domes", 13.50, 306.80, 3.2, "Densest volcanic dome & lava-tube skylight field on the Moon."),
    # --- MARS GLOBAL SWEEP (10 iconic regions across Mars) ---
    SolarLandmark("mars_jezero", "mars", "Jezero Crater (Perseverance)", 18.44, 77.45, 16.0, "Ancient river delta & NASA Perseverance rover landing site."),
    SolarLandmark("mars_gale", "mars", "Gale Crater · Mt Sharp", -5.40, 137.80, 16.0, "5.5 km layered sedimentary peak explored by NASA Curiosity."),
    SolarLandmark("mars_olympus_mons", "mars", "Olympus Mons Caldera", 18.65, 226.20, 28.0, "Tallest volcano in the Solar System (21.9 km summit caldera)."),
    SolarLandmark("mars_valles_marineris", "mars", "Valles Marineris · Coprates", -13.40, 299.20, 24.0, "7 km deep tectonic rift canyon spanning 4,000 km across Mars."),
    SolarLandmark("mars_arcadia", "mars", "Arcadia Planitia Ice Plains", 39.10, 188.00, 18.0, "Smooth northern lowland plains with shallow buried glacial ice sheets."),
    SolarLandmark("mars_hellas", "mars", "Hellas Planitia Rim", -42.40, 70.50, 24.0, "Deepest impact basin on Mars (-7.1 km below datum)."),
    SolarLandmark("mars_korolev", "mars", "Korolev Water-Ice Crater", 72.80, 164.50, 24.0, "82 km northern crater holding a permanent 1.8 km-thick water-ice mound."),
    SolarLandmark("mars_syrtis_major", "mars", "Syrtis Major Shield", 8.40, 69.50, 20.0, "Dark basaltic low-relief shield volcano bordering Jezero Crater."),
    SolarLandmark("mars_mawrth_vallis", "mars", "Mawrth Vallis Clays", 23.95, 341.00, 16.0, "Ancient outflow channel exposing thick phyllosilicate clay strata."),
    SolarLandmark("mars_elysium_mons", "mars", "Elysium Mons Summit", 25.02, 147.21, 24.0, "14 km volcanic edifice in Mars's second-largest volcanic province."),
    # --- MERCURY GLOBAL SWEEP (8 iconic regions across Mercury) ---
    SolarLandmark("mercury_caloris", "mercury", "Caloris Basin Rim", 30.50, 189.80, 24.0, "1,550 km giant impact basin rimmed by 2 km thrust-fault mountains."),
    SolarLandmark("mercury_prokofiev", "mercury", "Prokofiev Polar Ice Crater", 85.77, 62.90, 24.0, "North polar crater hosting radar-bright permanently shadowed H2O ice despite 600 K rims."),
    SolarLandmark("mercury_rachmaninoff", "mercury", "Rachmaninoff Basin", 27.60, 57.60, 28.0, "Double-ring basin containing Mercury's lowest elevation & young smooth plains."),
    SolarLandmark("mercury_rembrandt", "mercury", "Rembrandt Impact Basin", -32.90, 87.90, 28.0, "715 km southern basin sliced by a 1,000 km contractional lobate scarp."),
    SolarLandmark("mercury_pantheon", "mercury", "Pantheon Fossae (Spider)", 30.20, 162.80, 28.0, "Radial graben trough system radiating from Apollodorus inside Caloris."),
    SolarLandmark("mercury_discovery", "mercury", "Discovery Rupes Scarp", -56.30, 321.70, 24.0, "650 km-long, 2 km-high lobate scarp formed as Mercury's core cooled and shrank."),
    SolarLandmark("mercury_debussy", "mercury", "Debussy Ray Crater", -33.95, 347.54, 24.0, "Fresh 81 km bright-ray impact crater visible across a hemisphere."),
    SolarLandmark("mercury_kandinsky", "mercury", "Kandinsky Polar Ice Crater", 87.89, 78.78, 22.0, "Near-polar 60 km crater harboring permanent cryogenic ice cold traps."),
    # --- PHOBOS (Mars I) ---
    SolarLandmark("phobos_stickney", "phobos", "Stickney Crater", 1.00, 311.00, 4.5, "9 km crater spanning nearly half of Phobos's diameter with radiating grooves."),
    SolarLandmark("phobos_kepler", "phobos", "Kepler Dorsum", -45.00, 355.00, 4.0, "Prominent ridge & parallel tidal-stress grooves on Phobos's southern hemisphere."),
    # --- 1 CERES (Dwarf Planet — Dawn) ---
    SolarLandmark("ceres_occator", "ceres", "Occator Crater (Cerealia Facula)", 19.82, 239.33, 45.0, "92 km crater with ultra-bright sodium-carbonate cryovolcanic brine domes."),
    SolarLandmark("ceres_ahuna_mons", "ceres", "Ahuna Mons Cryovolcano", -10.48, 316.20, 36.0, "Isolated 4 km-tall solitary icy cryovolcanic dome."),
    SolarLandmark("ceres_haulani", "ceres", "Haulani Fresh Crater", 5.80, 10.77, 36.0, "Young polygonal crater with bright bluish-white excavated material."),
    # --- 4 VESTA (Protoplanet — Dawn) ---
    SolarLandmark("vesta_rheasilvia", "vesta", "Rheasilvia 22 km Peak", -71.90, 86.30, 40.0, "500 km South Pole basin with a 22 km central peak—taller than Olympus Mons."),
    SolarLandmark("vesta_marcia", "vesta", "Marcia Crater", 8.98, 339.55, 32.0, "Young 68 km crater with pitted floor & dark hydrated impact material."),
    SolarLandmark("vesta_divalia", "vesta", "Divalia Fossae Troughs", -9.00, 196.00, 36.0, "Giant equatorial tectonic graben formed by the Rheasilvia impact."),
    # --- PLUTO (Dwarf Planet — New Horizons) ---
    SolarLandmark("pluto_sputnik", "pluto", "Sputnik Planitia Heart", 25.00, 175.00, 90.0, "Convecting polygonal nitrogen-ice glacier basin inside Tombaugh Regio."),
    SolarLandmark("pluto_wright_mons", "pluto", "Wright Mons Cryovolcano", -21.40, 172.80, 90.0, "150 km-wide, 4 km-tall hummocky water-ice cryovolcano."),
    SolarLandmark("pluto_tenzing", "pluto", "Tenzing Montes", -16.00, 160.00, 80.0, "6 km-tall jagged water-ice mountains bordering Sputnik Planitia."),
    # --- CHARON (Pluto I — New Horizons) ---
    SolarLandmark("charon_serenity", "charon", "Serenity Chasma Canyon", 12.00, 12.00, 65.0, "1,800 km-long, 7 km-deep global tectonic canyon belt."),
    SolarLandmark("charon_mordor", "charon", "Mordor Macula Pole", 65.00, 18.00, 65.0, "Reddish tholin-stained north polar cap trapped from Pluto's escaping methane."),
    # --- EUROPA (Jupiter II — Galileo / Europa Clipper) ---
    SolarLandmark("europa_conamara", "europa", "Conamara Chaos", 9.70, 87.30, 110.0, "Disrupted ice-raft chaos terrain above Europa's global subsurface ocean."),
    SolarLandmark("europa_pwyll", "europa", "Pwyll Bright Crater", -25.20, 88.60, 110.0, "Fresh 45 km impact crater excavating clean water-ice rays across 1,000 km."),
    SolarLandmark("europa_thera", "europa", "Thera Macula", -46.70, 178.80, 120.0, "Collapsed chaos basin modeled as sitting over a shallow liquid water lens."),
    # --- GANYMEDE (Jupiter III — Galileo / JUICE) ---
    SolarLandmark("ganymede_galileo", "ganymede", "Galileo Regio", 47.00, 230.00, 180.0, "Ancient heavily cratered dark icy crust furrowed by concentric troughs."),
    SolarLandmark("ganymede_uruk", "ganymede", "Uruk Sulcus Grooves", 0.80, 199.70, 180.0, "Bright tectonically resurfaced grooved water-ice terrain."),
    # --- CALLISTO (Jupiter IV — Galileo) ---
    SolarLandmark("callisto_valhalla", "callisto", "Valhalla Multi-Ring Basin", 14.70, 304.00, 180.0, "3,800 km concentric ringed impact structure—largest in the Solar System."),
    SolarLandmark("callisto_asgard", "callisto", "Asgard Impact Basin", 32.20, 220.10, 180.0, "1,600 km ancient multi-ring basin on Callisto's heavily cratered ice shell."),
    # --- IO (Jupiter I — Galileo / Juno) ---
    SolarLandmark("io_loki", "io", "Loki Patera Lava Lake", 13.00, 51.20, 150.0, "202 km-wide active silicate magma lake—brightest volcano on Io."),
    SolarLandmark("io_tvashtar", "io", "Tvashtar Paterae Caldera", 62.80, 236.50, 150.0, "Nested volcanic calderas erupting 385 km-high sulfur plumes."),
    # --- ENCELADUS (Saturn II — Cassini) ---
    SolarLandmark("enceladus_damascus", "enceladus", "Damascus Sulcus Tiger Stripe", -80.50, 74.00, 32.0, "Active south polar rift venting subsurface ocean water-ice geysers."),
    SolarLandmark("enceladus_baghdad", "enceladus", "Baghdad Sulcus Plume Rift", -84.50, 330.00, 32.0, "Warmest active cryovolcanic fracture inside Enceladus's South Polar Terrain."),
    SolarLandmark("enceladus_samarkand", "enceladus", "Samarkand Sulci", 30.50, 33.20, 34.0, "Crisscrossing tectonic ridge belts on Enceladus's trailing hemisphere."),
    # --- MIMAS (Saturn I — Cassini) ---
    SolarLandmark("mimas_herschel", "mimas", "Herschel Crater (Death Star)", -1.40, 248.20, 56.0, "139 km impact crater with a 6 km central peak spanning a third of Mimas."),
    SolarLandmark("mimas_oeta", "mimas", "Oeta Chasma", 19.00, 237.30, 48.0, "Ancient fault trough slicing Mimas's heavily cratered icy crust."),
    # --- IAPETUS (Saturn VIII — Cassini) ---
    SolarLandmark("iapetus_ridge", "iapetus", "Equatorial Mountain Ridge", 0.00, 180.00, 120.0, "20 km-high equatorial mountain chain wrapping halfway around Iapetus."),
    SolarLandmark("iapetus_turgis", "iapetus", "Turgis Giant Basin", -16.90, 331.60, 120.0, "580 km impact basin inside dark Cassini Regio with massive landslide scarps."),
    # --- RHEA (Saturn V — Cassini) ---
    SolarLandmark("rhea_tirawa", "rhea", "Tirawa Impact Basin", 34.20, 208.30, 100.0, "360 km ancient multi-ring basin on Saturn's second-largest moon."),
    SolarLandmark("rhea_inktomi", "rhea", "Inktomi Fresh Ray Crater", -14.10, 247.90, 90.0, "Young 47 km crater excavating pure bright water ice across Rhea."),
    # --- DIONE (Saturn IV — Cassini) ---
    SolarLandmark("dione_aeneas", "dione", "Aeneas Crater", 25.90, 313.70, 64.0, "161 km crater on Dione's bright leading icy hemisphere."),
    SolarLandmark("dione_eurotas", "dione", "Eurotas Chasmata Cliffs", 4.90, 58.60, 64.0, "Bright tectonic ice-cliff canyons ('wispy terrain') on Dione's trailing side."),
    # --- TETHYS (Saturn III — Cassini) ---
    SolarLandmark("tethys_odysseus", "tethys", "Odysseus 450 km Basin", 32.80, 231.10, 90.0, "Giant 450 km crater nearly half Tethys's diameter with relaxed floor."),
    SolarLandmark("tethys_ithaca", "tethys", "Ithaca Chasma Giant Rift", -14.00, 353.50, 80.0, "2,000 km-long, 4 km-deep valley system spanning 3/4 of Tethys."),
]


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def process_landmark(
    lm: SolarLandmark,
    out_dir: Path,
    cache_dir: Path,
    size_px: int = 128,
    refine_steps: int = 35,
    device: torch.device | str = "auto",
) -> dict[str, Any]:
    dev = get_device(device) if isinstance(device, str) else device
    cfg = get_planet_config(lm.planet)
    spec = PLANET_GLOBAL_SPECS[lm.planet]
    span = lm.span_km if lm.span_km is not None else float(spec["default_span_km"])

    t0 = time.perf_counter()
    tile = fetch_global_planet_tile(
        planet=lm.planet,
        lat_deg=lm.lat_deg,
        lon_deg=lm.lon_deg,
        span_km=span,
        size_px=size_px,
        multiview=True,
        query_ode=(lm.planet in ("moon", "mars", "mercury")),
        cache_dir=cache_dir / lm.planet,
        verbose=False,
    )
    res = solve_global_planet_tile(tile, refine_steps=refine_steps, device=dev, verbose=False)

    h_t = res["height_mean"]
    a_t = res["albedo_mean"]
    u_t = res["height_std"]
    prior_t = res["height_lola"]

    # Center relative height cleanly around 0 m for crisp WebGL2 rendering
    h_np = h_t.detach().cpu().numpy().astype(np.float32)
    h_med = float(np.median(h_np))
    h_np = h_np - h_med
    prior_np = (prior_t.detach().cpu().numpy().astype(np.float32) - h_med)
    a_np = a_t.detach().cpu().numpy().astype(np.float32)
    u_np = u_t.detach().cpu().numpy().astype(np.float32)

    haz = analyze_landing_hazards(
        h_np,
        pixel_scale=tile.pixel_scale_m,
        uncertainty=u_np,
        lander_diameter_m=max(20.0, tile.pixel_scale_m * 1.5),
        min_boulder_height_m=max(2.0, tile.pixel_scale_m * 0.12),
    )

    th = compute_planetary_thermal_map(
        height=torch.from_numpy(h_np).to(dev),
        pixel_scale=tile.pixel_scale_m,
        lat_deg=tile.lat_deg,
        planet=lm.planet,
        albedo=torch.from_numpy(a_np).to(dev),
        n_az=20,
    )
    tmax_np = th.temp_max_k.detach().cpu().numpy().astype(np.float32)

    dte_np: np.ndarray | None = None
    if lm.planet == "moon":
        dte_np = (
            compute_dte_visibility_map(
                height=torch.from_numpy(h_np).to(dev),
                pixel_scale=tile.pixel_scale_m,
                lat_deg=tile.lat_deg,
                lon_deg=tile.lon_deg,
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    # Pick optimal low-slope pad + scenic traverse target
    hz_np = haz.ucb_slope_deg.astype(np.float32)
    margin = max(6, size_px // 12)
    inner = np.zeros_like(hz_np, dtype=bool)
    inner[margin:-margin, margin:-margin] = True
    pad_r, pad_c = np.unravel_index(int(np.argmin(np.where(inner, hz_np, 1e9))), hz_np.shape)
    goal_r, goal_c = np.unravel_index(int(np.argmax(np.where(inner, h_np, -1e9))), h_np.shape)
    if abs(goal_r - pad_r) + abs(goal_c - pad_c) < size_px // 6:
        goal_r, goal_c = np.unravel_index(int(np.argmin(np.where(inner, h_np, 1e9))), h_np.shape)

    pad_e, pad_s = float(pad_c * tile.pixel_scale_m), float(pad_r * tile.pixel_scale_m)
    goal_e, goal_s = float(goal_c * tile.pixel_scale_m), float(goal_r * tile.pixel_scale_m)

    relief_m = float(np.percentile(h_np, 99) - np.percentile(h_np, 1))
    safe_pct = float(haz.summary["safe_landing_area_pct"])
    t_min_k = float(th.summary["temp_max_min_k"])
    t_max_k = float(th.summary["temp_max_max_k"])
    ice_pct = float(th.summary["surface_ice_cold_trap_pct"])
    ode_s = f" · ODE: {tile.ode_coverage['summary']}" if tile.ode_coverage and tile.ode_coverage.get("summary") else ""

    metrics_line = (
        f"{cfg.display_name.split(' (')[0]} · {span:.1f} km ({tile.pixel_scale_m:.0f} m/px) · "
        f"{res['num_views']}v (Δaz {res['az_spread_deg']:.0f}°) · PSNR {res['primary_psnr_db']:.1f} dB · "
        f"Relief {relief_m:.0f} m · Safe {safe_pct:.0f}% · T {t_min_k:.0f}–{t_max_k:.0f} K{ode_s}"
    )

    payload = encode_site_payload(
        {
            "key": lm.tile_id,
            "title": f"{cfg.display_name.split(' (')[0]} · {lm.title}",
            "badge": f"{cfg.emoji} {cfg.display_name.split(' (')[0]} · {tile.dem_source}",
            "body": lm.planet,
            "category": "solar_atlas",
            "prior_label": tile.dem_source,
            "is_psr": False,
            "lat_deg": tile.lat_deg,
            "lon_deg": tile.lon_deg,
            "description": (
                f"{lm.note} Streamed live from {tile.imagery_source} + {tile.dem_source} "
                f"({tile.lat_deg:+.2f}°, {tile.lon_deg:.2f}°E, {span:.1f} km span)."
            ),
            "metrics_line": metrics_line,
            "height": h_np,
            "albedo": a_np,
            "uncertainty": u_np,
            "hazard_score": hz_np,
            "prior_height": prior_np,
            "temp_max_k": tmax_np,
            "dte_vis": dte_np,
            "pixel_scale": tile.pixel_scale_m,
            "default_az": float(tile.sun_az_deg),
            "default_el": 22.0,
            "default_exag": 1.6 if lm.planet in ("moon", "mars", "mercury", "ceres", "vesta", "phobos") else 2.2,
            "landmarks": [
                {
                    "name": f"Optimal Low-Slope Pad ({hz_np[pad_r, pad_c]:.1f}° +2σ)",
                    "east_m": round(pad_e, 1),
                    "south_m": round(pad_s, 1),
                    "detail": f"Safest landing zone in {lm.title} ({safe_pct:.0f}% area <10°).",
                },
                {
                    "name": "Science Target Peak / Rim",
                    "east_m": round(goal_e, 1),
                    "south_m": round(goal_s, 1),
                    "detail": f"Primary topographic feature ({relief_m:.0f} m local relief, {t_min_k:.0f}–{t_max_k:.0f} K).",
                },
            ],
            "rover_mission": {
                "start": [round(pad_e, 1), round(pad_s, 1)],
                "goal": [round(goal_e, 1), round(goal_s, 1)],
                "max_slope_deg": 18.0,
            },
        }
    )

    web_file = out_dir / f"{lm.tile_id}.json"
    _atomic_write_json(web_file, payload)
    elapsed = time.perf_counter() - t0

    return {
        "tile_id": lm.tile_id,
        "planet": lm.planet,
        "title": lm.title,
        "lat_deg": round(tile.lat_deg, 3),
        "lon_deg": round(tile.lon_deg, 3),
        "span_km": round(span, 2),
        "pixel_scale_m": round(tile.pixel_scale_m, 1),
        "dem_source": tile.dem_source,
        "imagery_source": tile.imagery_source,
        "payload_url": f"atlas/solar/{lm.tile_id}.json",
        "status": "done",
        "metrics": {
            "num_views": int(res["num_views"]),
            "az_spread_deg": round(float(res["az_spread_deg"]), 1),
            "psnr_db": round(float(res["primary_psnr_db"]), 2),
            "sub_dem_rms_m": round(float(res["sub_lola_rms_m"]), 1),
            "relief_m": round(relief_m, 1),
            "safe_landing_area_pct": round(safe_pct, 1),
            "temp_min_k": round(t_min_k, 1),
            "temp_max_k": round(t_max_k, 1),
            "ice_cold_trap_pct": round(ice_pct, 1),
            "elapsed_sec": round(elapsed, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the 18-World Solar System Atlas Sweep.")
    parser.add_argument("--web-dir", type=str, default="docs/atlas/solar")
    parser.add_argument("--manifest", type=str, default="docs/atlas/solar_manifest.json")
    parser.add_argument("--cache-dir", type=str, default="data/solar_atlas_cache")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--planets", type=str, default=None, help="Optional comma-separated filter.")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.web_dir)
    man_path = Path(args.manifest)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, Any]] = {}
    if man_path.exists() and not args.no_resume:
        try:
            prev = json.loads(man_path.read_text(encoding="utf-8"))
            for t in prev.get("tiles", []):
                if t.get("status") == "done" and (out_dir / f"{t['tile_id']}.json").exists():
                    existing[t["tile_id"]] = t
        except Exception:
            pass

    planet_filter = {p.strip().lower() for p in args.planets.split(",")} if args.planets else None
    targets = [lm for lm in SOLAR_LANDMARKS if planet_filter is None or lm.planet in planet_filter]
    todo = [lm for lm in targets if lm.tile_id not in existing]
    dev = get_device(args.device)

    print(
        f"=== LunarSFS 18-World Solar System Atlas Sweep ===\n"
        f"Total landmarks: {len(targets)} across {len({lm.planet for lm in targets})} worlds | "
        f"Cached: {len(targets) - len(todo)} | Remaining: {len(todo)} | Grid: {args.size}×{args.size} | Device: {dev}",
        flush=True,
    )

    t_start = time.perf_counter()
    results_by_id = dict(existing)
    failed: list[tuple[str, str]] = []

    for i, lm in enumerate(todo, 1):
        try:
            entry = process_landmark(
                lm, out_dir=out_dir, cache_dir=cache_dir, size_px=args.size, refine_steps=args.steps, device=dev
            )
            results_by_id[lm.tile_id] = entry
            m = entry["metrics"]
            print(
                f"[{i:2d}/{len(todo)}] ✓ {lm.planet.upper():9s} | {lm.title:<32s} | "
                f"PSNR {m['psnr_db']:5.1f} dB | Relief {m['relief_m']:6.0f} m | "
                f"T {m['temp_min_k']:3.0f}–{m['temp_max_k']:3.0f} K | {m['elapsed_sec']:.1f}s",
                flush=True,
            )
        except Exception as exc:
            failed.append((lm.tile_id, str(exc)))
            print(f"[{i:2d}/{len(todo)}] ✗ {lm.planet.upper():9s} | {lm.title:<32s} | {exc}", flush=True)

        # Checkpoint manifest incrementally
        ordered = [results_by_id[x.tile_id] for x in SOLAR_LANDMARKS if x.tile_id in results_by_id]
        _atomic_write_json(
            man_path,
            {
                "schema_version": 1,
                "description": "LunarSFS 18-World Solar System Atlas (Moon, Mars, Mercury + all 15 Tier-1 worlds).",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "world_count": len({x["planet"] for x in ordered}),
                "tile_count": len(ordered),
                "tiles": ordered,
            },
        )

    tot_s = time.perf_counter() - t_start
    ordered = [results_by_id[x.tile_id] for x in SOLAR_LANDMARKS if x.tile_id in results_by_id]
    print(
        f"\n=== Sweep Complete in {tot_s:.1f}s | Done: {len(ordered)}/{len(SOLAR_LANDMARKS)} "
        f"across {len({x['planet'] for x in ordered})} worlds | Failed: {len(failed)} ===",
        flush=True,
    )
    if failed:
        for tid, err in failed:
            print(f"  FAILED {tid}: {err}")


if __name__ == "__main__":
    main()
