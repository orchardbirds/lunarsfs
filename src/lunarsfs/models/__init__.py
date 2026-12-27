"""Pluggable ML terrain representations and differentiable alignment modules."""

from lunarsfs.models.alignment import DifferentiableImageAligner, warp_images_batch
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.inr import FourierINR

__all__ = [
    "MultiResHeightAlbedoGrid",
    "FourierINR",
    "DifferentiableImageAligner",
    "warp_images_batch",
]
