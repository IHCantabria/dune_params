from dune_params import (
    DuneDetectionConfig,
    detect_dune_parameters,
    feature_points,
    save_outputs,
    load_profiles,
    load_structures,
    plot_profile_detections,
    plot_planview_map,
)


def test_imports():
    assert DuneDetectionConfig is not None
    assert detect_dune_parameters is not None
    assert feature_points is not None
    assert save_outputs is not None
    assert load_profiles is not None
    assert load_structures is not None
    assert plot_profile_detections is not None
    assert plot_planview_map is not None
