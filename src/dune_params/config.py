from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass
class DuneDetectionConfig:
    """Configuration for dune toe, crest and heel identification.

    The defaults are tuned for checked Spanish cross-shore profiles where the
    profile distance ``d`` increases seaward. The dune polygon layer is used to
    decide which profiles are dune candidates and to define an approximate search
    window; the final morphology is still selected from the profile topography.
    """

    # Profile columns
    profile_id_col: str = "id"
    d_col: str = "d"
    z_col: str = "z_corregido"
    z_fallback_col: str = "z"
    x_col: str = "X"
    y_col: str = "Y"
    beach_col: str = "Playa"

    # Polygon classification
    structure_class_col: str = "Clase"
    dune_values: tuple[str, ...] = ("Duna", "duna")
    assume_all_polygons_are_dunes_if_no_class: bool = False
    structures_fallback_crs: str = "EPSG:4326"

    # Detection backend
    detection_mode: str = "ensemble_with_pybeach"  # ensemble | ensemble_with_pybeach | pybeach_only
    use_pybeach: bool | None = None
    pybeach_methods: tuple[str, ...] = ("ml", "mc", "rr", "pd")
    pybeach_ml_models: tuple[str, ...] = ("mixed_clf",)
    pybeach_min_points: int = 20
    pybeach_use_smoothed_profile: bool = True
    pybeach_smooth_median_window_m: float = 7.0
    pybeach_smooth_mean_window_m: float = 17.0
    pybeach_only_toe_method_priority: tuple[str, ...] = ("ml", "mc", "rr", "pd")
    pybeach_only_refine_crest_freeboard: bool = False
    pybeach_only_allow_internal_crest_fallback: bool = False

    # Search window relative to dune polygon intersections
    search_landward_buffer_m: float = 50.0
    search_seaward_buffer_m: float = 50.0

    # Internal ensemble parameters
    median_window_m: float = 7.0
    sg_window_m: float = 17.0
    sg_polyorder: int = 3
    min_points_in_search: int = 20
    max_crest_candidates: int = 14
    min_toe_crest_gap_m: float = 4.0
    max_toe_from_crest_m: float = 200.0
    min_heel_crest_gap_m: float = 4.0
    preferred_min_heel_crest_gap_m: float = 15.0
    max_heel_from_crest_m: float = 300.0
    min_crest_toe_relief_m: float = 0.20
    beach_slope_window_m: float = 50.0
    beach_slope_min: float = 0.005
    beach_slope_max: float = 0.20
    max_beach_to_dune_slope_ratio: float = 0.90
    polygon_prior_weight: float = 0.05
    min_confidence_ok: float = 0.35

    # Longshore smoothing
    smooth_toe: bool = True
    smooth_crest: bool = True
    smooth_heel: bool = True
    smoothing_outlier_window: int = 9
    smoothing_xy_k: float = 2.5
    smoothing_xy_abs_dev_m: float = 8.0
    smoothing_z_k: float = 2.5
    smoothing_z_abs_dev_m: float = 0.60
    smoothing_window: int = 6
    smoothing_polyorder: int = 2
    smoothing_max_candidate_spread_m: float = 25.0

    # IO/export
    output_crs: str | None = "EPSG:4326"
    progress_bars: bool = True

    # Plan-view plotting
    planview_plot_crs: str = "EPSG:3857"
    planview_extent_buffer_ratio: float = 0.03
    planview_figsize: tuple[float, float] = (10, 8)
    planview_basemap: bool = True
    planview_max_profiles: int | None = 250

    def detector_kwargs(self) -> dict:
        """Return keyword arguments consumed by :func:`dune_params.detector.apply_to_dataset`."""
        use_pybeach = self.use_pybeach
        if use_pybeach is None:
            use_pybeach = self.detection_mode in {"ensemble_with_pybeach", "pybeach_only"}
        return dict(
            detection_mode=self.detection_mode,
            use_pybeach=use_pybeach,
            pybeach_methods=self.pybeach_methods,
            pybeach_ml_models=self.pybeach_ml_models,
            pybeach_min_points=self.pybeach_min_points,
            pybeach_use_smoothed_profile=self.pybeach_use_smoothed_profile,
            pybeach_smooth_median_window_m=self.pybeach_smooth_median_window_m,
            pybeach_smooth_mean_window_m=self.pybeach_smooth_mean_window_m,
            pybeach_only_toe_method_priority=self.pybeach_only_toe_method_priority,
            pybeach_only_refine_crest_freeboard=self.pybeach_only_refine_crest_freeboard,
            pybeach_only_allow_internal_crest_fallback=self.pybeach_only_allow_internal_crest_fallback,
            detector="constrained_piecewise",
            d_col=self.d_col,
            z_col=self.z_col,
            search_landward_col="d_dune_landward_polygon",
            search_seaward_col="d_dune_seaward_polygon",
            search_landward_buffer_m=self.search_landward_buffer_m,
            search_seaward_buffer_m=self.search_seaward_buffer_m,
            median_window_m=self.median_window_m,
            sg_window_m=self.sg_window_m,
            sg_polyorder=self.sg_polyorder,
            min_points_in_search=self.min_points_in_search,
            max_crest_candidates=self.max_crest_candidates,
            min_toe_crest_gap_m=self.min_toe_crest_gap_m,
            max_toe_from_crest_m=self.max_toe_from_crest_m,
            min_heel_crest_gap_m=self.min_heel_crest_gap_m,
            preferred_min_heel_crest_gap_m=self.preferred_min_heel_crest_gap_m,
            max_heel_from_crest_m=self.max_heel_from_crest_m,
            min_crest_toe_relief_m=self.min_crest_toe_relief_m,
            beach_slope_window_m=self.beach_slope_window_m,
            beach_slope_min=self.beach_slope_min,
            beach_slope_max=self.beach_slope_max,
            max_beach_to_dune_slope_ratio=self.max_beach_to_dune_slope_ratio,
            polygon_prior_weight=self.polygon_prior_weight,
            min_confidence_ok=self.min_confidence_ok,
        )

    def smoothing_kwargs(self) -> dict:
        """Return keyword arguments consumed by :func:`smooth_longitudinal_feature`."""
        return dict(
            outlier_window=self.smoothing_outlier_window,
            xy_k=self.smoothing_xy_k,
            xy_abs_dev_m=self.smoothing_xy_abs_dev_m,
            z_k=self.smoothing_z_k,
            z_abs_dev_m=self.smoothing_z_abs_dev_m,
            smooth_window=self.smoothing_window,
            smooth_polyorder=self.smoothing_polyorder,
            max_candidate_spread_m=self.smoothing_max_candidate_spread_m,
        )
