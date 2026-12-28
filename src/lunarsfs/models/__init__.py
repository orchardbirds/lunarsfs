"""Pluggable ML terrain representations, neural priors, and differentiable alignment modules."""

from lunarsfs.models.alignment import DifferentiableImageAligner, warp_images_batch
from lunarsfs.models.grid import MultiResHeightAlbedoGrid
from lunarsfs.models.inr import FourierINR
from lunarsfs.models.neural_prior import (
    HybridNeuralSFSResult,
    SolarConditionedUNet,
    load_neural_prior,
    reconstruct_with_neural_prior,
    save_neural_prior,
    self_supervised_physics_loss,
)

__all__ = [
    "MultiResHeightAlbedoGrid",
    "FourierINR",
    "DifferentiableImageAligner",
    "warp_images_batch",
    "SolarConditionedUNet",
    "HybridNeuralSFSResult",
    "self_supervised_physics_loss",
    "reconstruct_with_neural_prior",
    "save_neural_prior",
    "load_neural_prior",
]
