"""Differentiable planetary surface physics: normals, reflectance, and shadows."""

from lunarsfs.physics.normals import height_to_normals, sun_vector_from_az_el
from lunarsfs.physics.reflectance import (
    lambert_reflectance,
    lunar_lambert_reflectance,
    render_lunar_images,
)
from lunarsfs.physics.shadows import compute_soft_visibility

__all__ = [
    "height_to_normals",
    "sun_vector_from_az_el",
    "lambert_reflectance",
    "lunar_lambert_reflectance",
    "render_lunar_images",
    "compute_soft_visibility",
]
