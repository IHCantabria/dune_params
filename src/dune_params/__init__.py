"""Dune-parameter identification from cross-shore beach profiles."""

from .config import DuneDetectionConfig
from .api import detect_dune_parameters, feature_points, save_outputs, dune_crossing_mask
from .io import load_profiles, load_structures
from .plotting import plot_profile_detections, plot_planview_map

__all__ = [
    "DuneDetectionConfig",
    "detect_dune_parameters",
    "feature_points",
    "save_outputs",
    "dune_crossing_mask",
    "load_profiles",
    "load_structures",
    "plot_profile_detections",
    "plot_planview_map",
]

__version__ = "0.1.0"
