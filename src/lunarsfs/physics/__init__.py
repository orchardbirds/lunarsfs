"""Differentiable planetary surface physics: normals, reflectance, shadows, thermal & DTE."""

from lunarsfs.physics.normals import height_to_normals, sun_vector_from_az_el
from lunarsfs.physics.planets import (
    PLANET_CATALOG,
    PlanetConfig,
    compute_planetary_thermal_map,
    get_planet_config,
    list_supported_planets,
)
from lunarsfs.physics.reflectance import (
    hapke_reflectance,
    lambert_reflectance,
    lunar_lambert_reflectance,
    render_lunar_images,
)
from lunarsfs.physics.shadows import compute_soft_visibility
from lunarsfs.physics.thermal import (
    ThermalColdTrapResult,
    classify_cold_traps,
    compute_dte_visibility_map,
    compute_local_thermal_map,
    compute_polar_psr_thermal_map,
    compute_sky_view_factor,
    water_ice_sublimation_rate_mm_gyr,
)

__all__ = [
    "height_to_normals",
    "sun_vector_from_az_el",
    "hapke_reflectance",
    "lambert_reflectance",
    "lunar_lambert_reflectance",
    "render_lunar_images",
    "compute_soft_visibility",
    "ThermalColdTrapResult",
    "classify_cold_traps",
    "compute_dte_visibility_map",
    "compute_local_thermal_map",
    "compute_polar_psr_thermal_map",
    "compute_sky_view_factor",
    "water_ice_sublimation_rate_mm_gyr",
    "PLANET_CATALOG",
    "PlanetConfig",
    "compute_planetary_thermal_map",
    "get_planet_config",
    "list_supported_planets",
]
