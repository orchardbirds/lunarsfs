"""Multi-world planetary surface & thermal physics registry (18 Solar System worlds).

Generalizes LunarSFS's differentiable photometric stereo, off-nadir 3D parallax,
cast shadows, and radiative equilibrium thermal cold-trap physics across airless
and tenuous-atmosphere planets, dwarf planets, protoplanets, and major moons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from lunarsfs.physics.normals import height_to_normals
from lunarsfs.physics.shadows import compute_soft_visibility
from lunarsfs.physics.thermal import (
    SIGMA_SB,
    ThermalColdTrapResult,
    classify_cold_traps,
    compute_sky_view_factor,
    water_ice_sublimation_rate_mm_gyr,
)


@dataclass(frozen=True)
class PlanetConfig:
    """Physical constants & default photometric/thermal parameters for a planetary body."""

    name: str
    display_name: str
    radius_km: float
    solar_constant_w_m2: float
    obliquity_deg: float
    gravity_m_s2: float
    bond_albedo: float
    emissivity: float
    geothermal_w_m2: float
    default_hapke_w: float
    default_roughness_deg: float
    ambient_sky_frac: float
    night_temp_k: float
    has_atmosphere: bool = False
    typical_sensor: str = "LROC NAC / ShadowCam"
    group: str = "inner"
    emoji: str = "🌕"


PLANET_CATALOG: dict[str, PlanetConfig] = {
    "moon": PlanetConfig(
        name="moon",
        display_name="Moon (Earth I)",
        radius_km=1737.4,
        solar_constant_w_m2=1361.0,
        obliquity_deg=1.54242,
        gravity_m_s2=1.625,
        bond_albedo=0.12,
        emissivity=0.95,
        geothermal_w_m2=0.018,
        default_hapke_w=0.33,
        default_roughness_deg=18.0,
        ambient_sky_frac=0.008,
        night_temp_k=55.0,
        has_atmosphere=False,
        typical_sensor="NASA LROC NAC (0.4-1.5 m/px) & KPLO ShadowCam (2 m/px)",
        group="inner",
        emoji="🌕",
    ),
    "mercury": PlanetConfig(
        name="mercury",
        display_name="Mercury (MESSENGER / BepiColombo)",
        radius_km=2439.7,
        solar_constant_w_m2=9082.7,
        obliquity_deg=0.034,
        gravity_m_s2=3.70,
        bond_albedo=0.088,
        emissivity=0.90,
        geothermal_w_m2=0.020,
        default_hapke_w=0.22,
        default_roughness_deg=20.0,
        ambient_sky_frac=0.006,
        night_temp_k=80.0,
        has_atmosphere=False,
        typical_sensor="MESSENGER MDIS & BepiColombo SIMBIO-SYS",
        group="inner",
        emoji="☿",
    ),
    "mars": PlanetConfig(
        name="mars",
        display_name="Mars (MRO HiRISE / CTX)",
        radius_km=3389.5,
        solar_constant_w_m2=588.6,
        obliquity_deg=25.19,
        gravity_m_s2=3.721,
        bond_albedo=0.25,
        emissivity=0.96,
        geothermal_w_m2=0.025,
        default_hapke_w=0.52,
        default_roughness_deg=16.0,
        ambient_sky_frac=0.085,
        night_temp_k=175.0,
        has_atmosphere=True,
        typical_sensor="NASA MRO HiRISE (0.25-0.50 m/px) & CTX (6 m/px)",
        group="inner",
        emoji="🔴",
    ),
    "phobos": PlanetConfig(
        name="phobos",
        display_name="Phobos (Mars I · Viking / HRSC)",
        radius_km=11.27,
        solar_constant_w_m2=588.6,
        obliquity_deg=0.05,
        gravity_m_s2=0.0057,
        bond_albedo=0.071,
        emissivity=0.95,
        geothermal_w_m2=0.001,
        default_hapke_w=0.14,
        default_roughness_deg=24.0,
        ambient_sky_frac=0.004,
        night_temp_k=110.0,
        has_atmosphere=False,
        typical_sensor="ESA Mars Express HRSC/SRC & Viking Orbiter",
        group="inner",
        emoji="🪨",
    ),
    "ceres": PlanetConfig(
        name="ceres",
        display_name="1 Ceres (NASA Dawn)",
        radius_km=469.7,
        solar_constant_w_m2=178.4,
        obliquity_deg=4.0,
        gravity_m_s2=0.28,
        bond_albedo=0.034,
        emissivity=0.95,
        geothermal_w_m2=0.005,
        default_hapke_w=0.12,
        default_roughness_deg=22.0,
        ambient_sky_frac=0.005,
        night_temp_k=45.0,
        has_atmosphere=False,
        typical_sensor="NASA Dawn Framing Camera (35 m/px) & HAMO DTM",
        group="dwarf",
        emoji="☄️",
    ),
    "vesta": PlanetConfig(
        name="vesta",
        display_name="4 Vesta (NASA Dawn)",
        radius_km=262.7,
        solar_constant_w_m2=244.4,
        obliquity_deg=29.0,
        gravity_m_s2=0.25,
        bond_albedo=0.20,
        emissivity=0.95,
        geothermal_w_m2=0.002,
        default_hapke_w=0.45,
        default_roughness_deg=20.0,
        ambient_sky_frac=0.005,
        night_temp_k=60.0,
        has_atmosphere=False,
        typical_sensor="NASA Dawn Framing Camera (20 m/px) & HAMO DTM",
        group="dwarf",
        emoji="🪨",
    ),
    "pluto": PlanetConfig(
        name="pluto",
        display_name="Pluto (NASA New Horizons)",
        radius_km=1188.3,
        solar_constant_w_m2=0.87,
        obliquity_deg=57.47,
        gravity_m_s2=0.62,
        bond_albedo=0.58,
        emissivity=0.90,
        geothermal_w_m2=0.004,
        default_hapke_w=0.72,
        default_roughness_deg=15.0,
        ambient_sky_frac=0.008,
        night_temp_k=33.0,
        has_atmosphere=False,
        typical_sensor="NASA New Horizons LORRI / MVIC (300 m/px Global DEM)",
        group="dwarf",
        emoji="❄️",
    ),
    "charon": PlanetConfig(
        name="charon",
        display_name="Charon (Pluto I · New Horizons)",
        radius_km=606.0,
        solar_constant_w_m2=0.87,
        obliquity_deg=57.47,
        gravity_m_s2=0.288,
        bond_albedo=0.35,
        emissivity=0.92,
        geothermal_w_m2=0.002,
        default_hapke_w=0.55,
        default_roughness_deg=18.0,
        ambient_sky_frac=0.004,
        night_temp_k=35.0,
        has_atmosphere=False,
        typical_sensor="NASA New Horizons LORRI (300 m/px Global DEM)",
        group="dwarf",
        emoji="🌑",
    ),
    "europa": PlanetConfig(
        name="europa",
        display_name="Europa (Jupiter II · Galileo / Clipper)",
        radius_km=1560.8,
        solar_constant_w_m2=50.3,
        obliquity_deg=0.1,
        gravity_m_s2=1.315,
        bond_albedo=0.67,
        emissivity=0.92,
        geothermal_w_m2=0.050,
        default_hapke_w=0.82,
        default_roughness_deg=12.0,
        ambient_sky_frac=0.004,
        night_temp_k=50.0,
        has_atmosphere=False,
        typical_sensor="Galileo SSI / Voyager Mosaic (500 m/px)",
        group="jupiter",
        emoji="🧊",
    ),
    "ganymede": PlanetConfig(
        name="ganymede",
        display_name="Ganymede (Jupiter III · Galileo / JUICE)",
        radius_km=2634.1,
        solar_constant_w_m2=50.3,
        obliquity_deg=0.2,
        gravity_m_s2=1.428,
        bond_albedo=0.43,
        emissivity=0.93,
        geothermal_w_m2=0.012,
        default_hapke_w=0.65,
        default_roughness_deg=16.0,
        ambient_sky_frac=0.004,
        night_temp_k=70.0,
        has_atmosphere=False,
        typical_sensor="Galileo SSI / Voyager Mosaic (1 km/px)",
        group="jupiter",
        emoji="🪐",
    ),
    "callisto": PlanetConfig(
        name="callisto",
        display_name="Callisto (Jupiter IV · Galileo)",
        radius_km=2410.3,
        solar_constant_w_m2=50.3,
        obliquity_deg=0.2,
        gravity_m_s2=1.235,
        bond_albedo=0.22,
        emissivity=0.94,
        geothermal_w_m2=0.005,
        default_hapke_w=0.42,
        default_roughness_deg=22.0,
        ambient_sky_frac=0.004,
        night_temp_k=80.0,
        has_atmosphere=False,
        typical_sensor="Galileo SSI / Voyager Mosaic (1 km/px)",
        group="jupiter",
        emoji="🌑",
    ),
    "io": PlanetConfig(
        name="io",
        display_name="Io (Jupiter I · Galileo / Juno)",
        radius_km=1821.6,
        solar_constant_w_m2=50.3,
        obliquity_deg=0.05,
        gravity_m_s2=1.796,
        bond_albedo=0.63,
        emissivity=0.92,
        geothermal_w_m2=2.25,
        default_hapke_w=0.78,
        default_roughness_deg=16.0,
        ambient_sky_frac=0.006,
        night_temp_k=95.0,
        has_atmosphere=False,
        typical_sensor="Galileo SSI / Voyager Color Mosaic (1 km/px)",
        group="jupiter",
        emoji="🌋",
    ),
    "enceladus": PlanetConfig(
        name="enceladus",
        display_name="Enceladus (Saturn II · Cassini)",
        radius_km=252.1,
        solar_constant_w_m2=14.8,
        obliquity_deg=0.02,
        gravity_m_s2=0.113,
        bond_albedo=0.81,
        emissivity=0.92,
        geothermal_w_m2=0.080,
        default_hapke_w=0.92,
        default_roughness_deg=14.0,
        ambient_sky_frac=0.004,
        night_temp_k=35.0,
        has_atmosphere=False,
        typical_sensor="NASA Cassini ISS (100 m/px) & Bland 2019 Global DEM",
        group="saturn",
        emoji="⛲",
    ),
    "mimas": PlanetConfig(
        name="mimas",
        display_name="Mimas (Saturn I · Cassini)",
        radius_km=198.2,
        solar_constant_w_m2=14.8,
        obliquity_deg=1.57,
        gravity_m_s2=0.064,
        bond_albedo=0.60,
        emissivity=0.93,
        geothermal_w_m2=0.004,
        default_hapke_w=0.76,
        default_roughness_deg=18.0,
        ambient_sky_frac=0.004,
        night_temp_k=40.0,
        has_atmosphere=False,
        typical_sensor="NASA Cassini ISS Global Mosaic",
        group="saturn",
        emoji="🛰️",
    ),
    "iapetus": PlanetConfig(
        name="iapetus",
        display_name="Iapetus (Saturn VIII · Cassini)",
        radius_km=734.5,
        solar_constant_w_m2=14.8,
        obliquity_deg=15.47,
        gravity_m_s2=0.223,
        bond_albedo=0.30,
        emissivity=0.94,
        geothermal_w_m2=0.002,
        default_hapke_w=0.48,
        default_roughness_deg=20.0,
        ambient_sky_frac=0.004,
        night_temp_k=55.0,
        has_atmosphere=False,
        typical_sensor="NASA Cassini ISS / Voyager Mosaic (783 m/px)",
        group="saturn",
        emoji="☯️",
    ),
    "rhea": PlanetConfig(
        name="rhea",
        display_name="Rhea (Saturn V · Cassini)",
        radius_km=763.8,
        solar_constant_w_m2=14.8,
        obliquity_deg=0.35,
        gravity_m_s2=0.264,
        bond_albedo=0.65,
        emissivity=0.93,
        geothermal_w_m2=0.003,
        default_hapke_w=0.80,
        default_roughness_deg=18.0,
        ambient_sky_frac=0.004,
        night_temp_k=45.0,
        has_atmosphere=False,
        typical_sensor="NASA Cassini ISS / Voyager Mosaic (417 m/px)",
        group="saturn",
        emoji="⚪",
    ),
    "dione": PlanetConfig(
        name="dione",
        display_name="Dione (Saturn IV · Cassini)",
        radius_km=561.4,
        solar_constant_w_m2=14.8,
        obliquity_deg=0.02,
        gravity_m_s2=0.232,
        bond_albedo=0.63,
        emissivity=0.93,
        geothermal_w_m2=0.004,
        default_hapke_w=0.78,
        default_roughness_deg=18.0,
        ambient_sky_frac=0.004,
        night_temp_k=45.0,
        has_atmosphere=False,
        typical_sensor="NASA Cassini ISS / Voyager Mosaic (154 m/px)",
        group="saturn",
        emoji="❄️",
    ),
    "tethys": PlanetConfig(
        name="tethys",
        display_name="Tethys (Saturn III · Cassini)",
        radius_km=531.1,
        solar_constant_w_m2=14.8,
        obliquity_deg=1.12,
        gravity_m_s2=0.146,
        bond_albedo=0.67,
        emissivity=0.93,
        geothermal_w_m2=0.003,
        default_hapke_w=0.82,
        default_roughness_deg=18.0,
        ambient_sky_frac=0.004,
        night_temp_k=45.0,
        has_atmosphere=False,
        typical_sensor="NASA Cassini ISS Global Mosaic (293 m/px)",
        group="saturn",
        emoji="🧊",
    ),
}


def get_planet_config(planet: str | PlanetConfig = "moon") -> PlanetConfig:
    """Resolve a planet name or PlanetConfig instance."""
    if isinstance(planet, PlanetConfig):
        return planet
    key = planet.strip().lower()
    if key not in PLANET_CATALOG:
        raise KeyError(f"Unknown planet {planet!r}. Available: {sorted(PLANET_CATALOG.keys())}")
    return PLANET_CATALOG[key]


def list_supported_planets() -> list[str]:
    """Return sorted list of supported planetary bodies."""
    return sorted(PLANET_CATALOG.keys())


@torch.no_grad()
def compute_planetary_thermal_map(
    height: torch.Tensor,
    pixel_scale: float,
    lat_deg: float,
    planet: str | PlanetConfig = "moon",
    albedo: torch.Tensor | None = None,
    n_az: int = 24,
) -> ThermalColdTrapResult:
    """Compute sub-meter summer peak/mean temperature & H2O cold-trap stability on any supported world.

    Automatically handles extreme planetary regimes:
      - Mercury's 0.034° obliquity + 9,083 W/m² solar flux -> 600+ K sunlit crater rims
        bordering <100 K permanently shadowed water-ice crater floors!
      - Moon's 1.54° obliquity + 1,361 W/m² -> ~390 K equatorial noon, ~55-90 K polar PSRs.
      - Mars's 25.19° obliquity + 589 W/m² + dusty sky fill -> ~260-295 K summer afternoons.
      - Ceres's 4.0° obliquity + 178 W/m² -> ~215-240 K equatorial noon, <65 K polar PSRs.
    """
    cfg = get_planet_config(planet)
    device, dtype = height.device, height.dtype
    H, W = height.shape

    if albedo is not None:
        a_mean = float(albedo.mean().clamp(min=1e-4))
        bond_alb = (cfg.bond_albedo * (albedo / a_mean)).clamp(0.02, 0.45)
    else:
        bond_alb = torch.full((H, W), cfg.bond_albedo, device=device, dtype=dtype)

    normals = height_to_normals(height, pixel_scale=pixel_scale)
    sky_view = compute_sky_view_factor(height, pixel_scale=pixel_scale, n_az=16, max_steps=28)

    phi = math.radians(lat_deg)
    sub_lat = math.radians(-cfg.obliquity_deg if lat_deg < 0 else cfg.obliquity_deg)

    sun_vecs = []
    for k in range(n_az):
        ha = (2.0 * math.pi * k) / n_az - math.pi
        east = math.cos(sub_lat) * math.sin(ha)
        north = math.cos(phi) * math.sin(sub_lat) - math.sin(phi) * math.cos(sub_lat) * math.cos(ha)
        up = math.sin(phi) * math.sin(sub_lat) + math.cos(phi) * math.cos(sub_lat) * math.cos(ha)
        if up > 1e-4:
            sun_vecs.append([east, north, up])

    if not sun_vecs:
        q_ir = torch.full((H, W), cfg.emissivity * SIGMA_SB * (cfg.night_temp_k ** 4), device=device, dtype=dtype)
        q_sw = torch.zeros_like(q_ir)
        temp_max_k = torch.full((H, W), cfg.night_temp_k, device=device, dtype=dtype)
        temp_mean_k = temp_max_k.clone()
    else:
        sv = torch.tensor(sun_vecs, device=device, dtype=dtype)
        vis = compute_soft_visibility(height, sv, pixel_scale=pixel_scale, max_steps=min(48, max(H, W) // 2), softness=70.0)
        mu0 = torch.clamp(torch.einsum("hwc,nc->nhw", normals, sv), min=0.0)
        q_dir = (1.0 - bond_alb).unsqueeze(0) * cfg.solar_constant_w_m2 * mu0 * vis

        # Crater-wall radiative IR bounce heating inside shadowed bowls (scales with lit neighbor flux!)
        # For concave bowls (sky_view < 1), lit opposing walls radiate thermal IR (~4-8% of mean lit rim Q)
        # while an atmosphere (Mars) adds diffuse sky thermal & scattered fill.
        lit_wall_scale = 0.045 if not cfg.has_atmosphere else 0.14
        q_wall_ir = (lit_wall_scale * q_dir.mean(dim=(1, 2), keepdim=True) + 0.15) * (1.0 - sky_view).unsqueeze(0)
        if cfg.has_atmosphere:
            q_wall_ir = q_wall_ir + 0.09 * cfg.solar_constant_w_m2 * (1.0 - bond_alb).unsqueeze(0) * 0.25
        else:
            q_wall_ir = q_wall_ir + cfg.emissivity * SIGMA_SB * ((cfg.night_temp_k * 0.72) ** 4)

        q_tot = q_dir + q_wall_ir + cfg.geothermal_w_m2
        f_sky_eff = (0.35 + 0.65 * sky_view).unsqueeze(0)
        t_day = torch.pow((q_tot / (cfg.emissivity * SIGMA_SB * f_sky_eff)).clamp(min=1e-6), 0.25)

        temp_max_k = t_day.max(dim=0).values
        n_night = max(0, n_az - sv.shape[0])
        temp_mean_k = (t_day.sum(dim=0) + n_night * cfg.night_temp_k) / float(n_az)
        q_ir = q_wall_ir.max(dim=0).values
        q_sw = cfg.bond_albedo * q_ir

    subl = water_ice_sublimation_rate_mm_gyr(temp_max_k)
    cold_cls = classify_cold_traps(temp_max_k)
    summary = {
        "planet": cfg.name,
        "solar_constant_w_m2": cfg.solar_constant_w_m2,
        "obliquity_deg": cfg.obliquity_deg,
        "temp_max_min_k": float(temp_max_k.min().item()),
        "temp_max_mean_k": float(temp_max_k.mean().item()),
        "temp_max_max_k": float(temp_max_k.max().item()),
        "thermal_cliff_k": float((temp_max_k.max() - temp_max_k.min()).item()),
        "temp_mean_mean_k": float(temp_mean_k.mean().item()),
        "surface_ice_cold_trap_pct": float((cold_cls == 2).float().mean().item() * 100.0),
        "subsurface_ice_stable_pct": float((cold_cls >= 1).float().mean().item() * 100.0),
    }
    return ThermalColdTrapResult(
        temp_max_k=temp_max_k,
        temp_mean_k=temp_mean_k,
        sublimation_mm_gyr=subl,
        cold_trap_class=cold_cls,
        sky_view_factor=sky_view,
        peak_wall_ir_w_m2=q_ir,
        peak_wall_sw_w_m2=q_sw,
        summary=summary,
    )
