from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

from .config import DuneDetectionConfig
from .io import load_profiles, load_structures
from .proxy import DuneProxyConfig, annotate_profiles_with_dune_proxy, normalize_geodataframe_columns
from .detector import apply_to_dataset, smooth_longitudinal_feature
from .utils import coerce_numeric_1d, finite_float, is_true


def ensure_profile_id(gdf: gpd.GeoDataFrame, config: DuneDetectionConfig) -> gpd.GeoDataFrame:
    """Make the configured profile id explicit and, when possible, use it as index."""
    out = normalize_geodataframe_columns(gdf).copy()
    col = config.profile_id_col
    if col in out.columns:
        ids = pd.to_numeric(out[col], errors="coerce")
        if ids.notna().all() and not ids.duplicated().any():
            out[col] = ids.astype(int)
            out = out.set_index(col, drop=False)
            out.index.name = None
            return out
    out[col] = out.index
    return out


def dune_crossing_mask(gdf: gpd.GeoDataFrame | pd.DataFrame) -> pd.Series:
    """Profiles that cross a dune polygon and have a valid polygon interval."""
    if "is_dune" not in gdf.columns:
        return pd.Series(False, index=gdf.index, dtype=bool)
    mask = gdf["is_dune"].map(is_true).fillna(False).astype(bool)
    land = pd.to_numeric(gdf.get("d_dune_landward_polygon", np.nan), errors="coerce")
    sea = pd.to_numeric(gdf.get("d_dune_seaward_polygon", np.nan), errors="coerce")
    mask &= np.isfinite(land) & np.isfinite(sea) & (sea > land)
    return mask


def _map_results_to_profiles(profiles: gpd.GeoDataFrame, results: pd.DataFrame, config: DuneDetectionConfig) -> gpd.GeoDataFrame:
    out = profiles.copy()
    if results.empty:
        return out
    if results.columns.duplicated().any():
        results = results.loc[:, ~results.columns.duplicated()]
    indexed = results.drop_duplicates("profile_idx").set_index("profile_idx")
    ids = out[config.profile_id_col] if config.profile_id_col in out.columns else pd.Series(out.index, index=out.index)
    for col in indexed.columns:
        if col == out.geometry.name:
            continue
        mapper = indexed[col]
        if isinstance(mapper, pd.DataFrame):
            mapper = mapper.iloc[:, 0]
        out[col] = ids.map(mapper.to_dict())
    return out


def detect_dune_parameters(
    profiles: str | Path | gpd.GeoDataFrame,
    structures: str | Path | gpd.GeoDataFrame,
    *,
    profile_prj: str | Path | None = None,
    config: DuneDetectionConfig | None = None,
    show_progress: bool | None = None,
) -> gpd.GeoDataFrame:
    """Identify dune toe, crest and heel and return the original profiles with added columns.

    Parameters
    ----------
    profiles:
        Path to profiles or an already loaded GeoDataFrame. Supported paths are
        pickle, GeoParquet, GPKG, GeoJSON and Shapefile. Shapefiles need either
        parseable profile arrays in DBF fields or 3D line coordinates.
    structures:
        Path or GeoDataFrame with coastal structures/dune polygons. The default
        config expects a ``Clase`` column with value ``Duna`` for dune polygons.
    profile_prj:
        Optional PRJ file used when the profile source has no CRS.
    config:
        Detection configuration.
    show_progress:
        Override ``config.progress_bars``.

    Returns
    -------
    geopandas.GeoDataFrame
        A copy of the profile GeoDataFrame with polygon-intersection columns and
        detected/smoothed ``d_toe_*``, ``d_crest*`` and ``d_heel_*`` columns.
    """
    cfg = config or DuneDetectionConfig()
    progress = cfg.progress_bars if show_progress is None else bool(show_progress)

    if isinstance(profiles, (str, Path)):
        prof = load_profiles(profiles, prj_path=profile_prj, config=cfg)
    else:
        prof = profiles.copy()
    prof = ensure_profile_id(prof, cfg)

    if isinstance(structures, (str, Path)):
        dunes = load_structures(structures, profiles_crs=prof.crs, config=cfg)
    else:
        dunes = structures.copy()
        if dunes.crs is None:
            dunes = dunes.set_crs(cfg.structures_fallback_crs, allow_override=True)
        if prof.crs is not None and dunes.crs != prof.crs:
            dunes = dunes.to_crs(prof.crs)

    proxy_cfg = DuneProxyConfig(
        d_col=cfg.d_col,
        geometry_col=prof.geometry.name,
        x_col=cfg.x_col,
        y_col=cfg.y_col,
        output_cross_col="is_dune",
    )
    annotated = annotate_profiles_with_dune_proxy(
        prof,
        dunes,
        config=proxy_cfg,
        exact_fallback=True,
        show_progress=progress,
        progress_desc="Dune polygon intersections",
    )

    candidates = annotated.loc[dune_crossing_mask(annotated)].copy()
    if candidates.empty:
        return annotated

    results = apply_to_dataset(
        candidates,
        show_progress=progress,
        progress_desc="Detecting dune toe/crest/heel",
        **cfg.detector_kwargs(),
    )

    smooth_kwargs = cfg.smoothing_kwargs()
    if cfg.smooth_toe:
        results = smooth_longitudinal_feature(
            results,
            gdf=candidates,
            feature_col="d_toe_final",
            profile_col="profile_idx",
            out_col="d_toe_final_smooth",
            beach_col=cfg.beach_col,
            show_progress=progress,
            progress_desc="Smoothing dune toe by beach",
            **smooth_kwargs,
        )
    if cfg.smooth_crest:
        results = smooth_longitudinal_feature(
            results,
            gdf=candidates,
            feature_col="d_crest",
            profile_col="profile_idx",
            out_col="d_crest_smooth",
            beach_col=cfg.beach_col,
            show_progress=progress,
            progress_desc="Smoothing dune crest by beach",
            **smooth_kwargs,
        )
    if cfg.smooth_heel:
        results = smooth_longitudinal_feature(
            results,
            gdf=candidates,
            feature_col="d_heel_final",
            profile_col="profile_idx",
            out_col="d_heel_final_smooth",
            beach_col=cfg.beach_col,
            show_progress=progress,
            progress_desc="Smoothing dune heel by beach",
            **smooth_kwargs,
        )

    return _map_results_to_profiles(annotated, results, cfg)


def _profile_xy_control_points(row: pd.Series, config: DuneDetectionConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d0 = coerce_numeric_1d(row.get(config.d_col, []))
    x0 = coerce_numeric_1d(row.get(config.x_col, []))
    y0 = coerce_numeric_1d(row.get(config.y_col, []))
    if len(d0) < 2 or len(x0) < 2 or len(y0) < 2:
        return np.asarray([]), np.asarray([]), np.asarray([])
    if len(x0) == len(d0) and len(y0) == len(d0):
        d_ctrl, x_ctrl, y_ctrl = d0, x0, y0
    elif len(x0) == 2 and len(y0) == 2:
        d_ctrl = np.asarray([float(np.nanmin(d0)), float(np.nanmax(d0))], dtype=float)
        x_ctrl = np.asarray([x0[0], x0[-1]], dtype=float)
        y_ctrl = np.asarray([y0[0], y0[-1]], dtype=float)
    else:
        n = min(len(d0), len(x0), len(y0))
        d_ctrl, x_ctrl, y_ctrl = d0[:n], x0[:n], y0[:n]
    mask = np.isfinite(d_ctrl) & np.isfinite(x_ctrl) & np.isfinite(y_ctrl)
    d_ctrl, x_ctrl, y_ctrl = d_ctrl[mask], x_ctrl[mask], y_ctrl[mask]
    if len(d_ctrl) < 2:
        return np.asarray([]), np.asarray([]), np.asarray([])
    order = np.argsort(d_ctrl)
    d_ctrl, x_ctrl, y_ctrl = d_ctrl[order], x_ctrl[order], y_ctrl[order]
    d_unique, idx = np.unique(d_ctrl, return_index=True)
    return d_unique, x_ctrl[idx], y_ctrl[idx]


def interpolate_xy(row: pd.Series, d_target: float, config: DuneDetectionConfig) -> tuple[float, float]:
    d_ctrl, x_ctrl, y_ctrl = _profile_xy_control_points(row, config)
    if len(d_ctrl) < 2 or not np.isfinite(d_target):
        return np.nan, np.nan
    if d_target < d_ctrl.min() or d_target > d_ctrl.max():
        return np.nan, np.nan
    return float(np.interp(d_target, d_ctrl, x_ctrl)), float(np.interp(d_target, d_ctrl, y_ctrl))


def interpolate_z(row: pd.Series, d_target: float, config: DuneDetectionConfig) -> float:
    d = coerce_numeric_1d(row.get(config.d_col, []))
    z = coerce_numeric_1d(row.get(config.z_col, []))
    n = min(len(d), len(z))
    if n < 2 or not np.isfinite(d_target):
        return np.nan
    d, z = d[:n], z[:n]
    mask = np.isfinite(d) & np.isfinite(z)
    d, z = d[mask], z[mask]
    if len(d) < 2:
        return np.nan
    order = np.argsort(d)
    d, z = d[order], z[order]
    if d_target < d.min() or d_target > d.max():
        return np.nan
    return float(np.interp(d_target, d, z))


def _feature_distance(row: pd.Series, kind: str) -> float:
    if kind == "toe":
        return finite_float(row.get("d_toe_final_smooth", row.get("d_toe_final", np.nan)))
    if kind == "crest":
        return finite_float(row.get("d_crest_smooth", row.get("d_crest", np.nan)))
    if kind == "heel":
        return finite_float(row.get("d_heel_final_smooth", row.get("d_heel_final", np.nan)))
    raise ValueError(kind)


def feature_points(
    gdf: gpd.GeoDataFrame,
    *,
    config: DuneDetectionConfig | None = None,
    features: Sequence[str] = ("toe", "crest", "heel"),
    output_crs: str | None = None,
) -> dict[str, gpd.GeoDataFrame]:
    """Build point GeoDataFrames for selected dune features."""
    cfg = config or DuneDetectionConfig()
    layers: dict[str, list[dict[str, Any]]] = {feat: [] for feat in features}
    mask = dune_crossing_mask(gdf)
    for _, row in gdf.loc[mask].iterrows():
        for feat in features:
            d = _feature_distance(row, feat)
            if not np.isfinite(d):
                continue
            x, y = interpolate_xy(row, d, cfg)
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            z = interpolate_z(row, d, cfg)
            layers[feat].append(
                {
                    "geometry": Point(x, y),
                    "profile_id": row.get(cfg.profile_id_col, np.nan),
                    "playa": str(row.get(cfg.beach_col, ""))[:80],
                    "kind": feat,
                    "d": float(d),
                    "z": float(z) if np.isfinite(z) else np.nan,
                    "status": str(row.get("detection_status", ""))[:40],
                    "conf": finite_float(row.get("detection_confidence", np.nan)),
                    "toe_conf": finite_float(row.get("toe_confidence", np.nan)),
                    "crest_conf": finite_float(row.get("crest_confidence", np.nan)),
                    "heel_conf": finite_float(row.get("heel_confidence", np.nan)),
                    "toe_src": str(row.get("toe_source", ""))[:40],
                    "crest_src": str(row.get("crest_source", ""))[:40],
                    "heel_src": str(row.get("heel_source", ""))[:40],
                    "pb_used": bool(is_true(row.get("pybeach_used", False))),
                    "d_land": finite_float(row.get("d_dune_landward_polygon", np.nan)),
                    "d_sea": finite_float(row.get("d_dune_seaward_polygon", np.nan)),
                }
            )
    out: dict[str, gpd.GeoDataFrame] = {}
    for feat, records in layers.items():
        layer = gpd.GeoDataFrame(records, geometry="geometry", crs=gdf.crs)
        target_crs = output_crs if output_crs is not None else cfg.output_crs
        if not layer.empty and target_crs:
            layer = layer.to_crs(target_crs)
        out[feat] = layer
    return out


def save_outputs(
    gdf: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    config: DuneDetectionConfig | None = None,
    basename: str = "dune_parameters",
    formats: Sequence[str] = ("gpkg", "shp", "parquet", "pkl", "csv"),
    features: Sequence[str] = ("toe", "crest", "heel"),
) -> dict[str, Path]:
    """Save detected parameters and optional point layers.

    Formats can include ``gpkg``, ``shp``, ``parquet``, ``pkl`` and ``csv``.
    The profile table with added detection columns is saved for ``parquet``,
    ``pkl`` and ``csv``. Point layers are saved for ``gpkg`` and ``shp``.
    """
    cfg = config or DuneDetectionConfig()
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    fmts = {f.lower() for f in formats}
    if "pkl" in fmts or "pickle" in fmts:
        path = outdir / f"{basename}.pkl"
        gdf.to_pickle(path)
        paths["profiles_pkl"] = path
    if "parquet" in fmts:
        path = outdir / f"{basename}.parquet"
        gdf.to_parquet(path, index=False)
        paths["profiles_parquet"] = path
    if "csv" in fmts:
        path = outdir / f"{basename}.csv"
        drop_cols = [c for c in [gdf.geometry.name, cfg.d_col, cfg.z_col, cfg.x_col, cfg.y_col] if c in gdf.columns]
        table = pd.DataFrame(gdf.drop(columns=drop_cols, errors="ignore"))
        table.to_csv(path, index=False)
        paths["profiles_csv"] = path

    point_layers = feature_points(gdf, config=cfg, features=features)
    if "gpkg" in fmts:
        path = outdir / f"{basename}_points.gpkg"
        first = True
        for feat, layer in point_layers.items():
            if layer.empty:
                continue
            layer.to_file(path, layer=feat, driver="GPKG")
            first = False
        paths["points_gpkg"] = path
    if "shp" in fmts or "shapefile" in fmts:
        for feat, layer in point_layers.items():
            if layer.empty:
                continue
            path = outdir / f"{basename}_{feat}.shp"
            layer.to_file(path, driver="ESRI Shapefile", encoding="utf-8")
            paths[f"{feat}_shp"] = path
    return paths
