from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from .api import dune_crossing_mask, feature_points, _feature_distance
from .config import DuneDetectionConfig
from .utils import coerce_numeric_1d

from shapely.geometry import LineString

try:
    import contextily as cx
except Exception:
    cx = None


def _pick_profile_ids(gdf: gpd.GeoDataFrame, profile_ids: Sequence[int] | None, n: int, config: DuneDetectionConfig) -> list:
    if profile_ids is not None:
        return list(profile_ids)
    mask = dune_crossing_mask(gdf)
    subset = gdf.loc[mask].copy()
    if subset.empty:
        subset = gdf.copy()
    id_col = config.profile_id_col if config.profile_id_col in subset.columns else None
    if id_col is None:
        return list(subset.index[:n])
    # spread across beaches when possible
    if config.beach_col in subset.columns:
        picked = []
        for _, grp in subset.groupby(config.beach_col, dropna=False):
            if len(picked) >= n:
                break
            picked.append(grp[id_col].iloc[len(grp)//2])
        if picked:
            return picked[:n]
    return list(subset[id_col].iloc[:n])


def plot_profile_detections(
    gdf: gpd.GeoDataFrame,
    *,
    config: DuneDetectionConfig | None = None,
    profile_ids: Sequence[int] | None = None,
    n_profiles: int = 4,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] = (12, 4),
):
    """Plot one or several profiles with detected toe/crest/heel positions."""
    cfg = config or DuneDetectionConfig()
    ids = _pick_profile_ids(gdf, profile_ids, n_profiles, cfg)
    id_col = cfg.profile_id_col if cfg.profile_id_col in gdf.columns else None
    figures = []
    for pid in ids:
        if id_col is None:
            row = gdf.loc[pid]
        else:
            sub = gdf[gdf[id_col] == pid]
            if sub.empty:
                continue
            row = sub.iloc[0]
        d = coerce_numeric_1d(row.get(cfg.d_col, []))
        z = coerce_numeric_1d(row.get(cfg.z_col, row.get(cfg.z_fallback_col, [])))
        n = min(len(d), len(z))
        if n < 2:
            continue
        d = d[:n]
        z = z[:n]
        mask = np.isfinite(d) & np.isfinite(z)
        d, z = d[mask], z[mask]
        if len(d) < 2:
            continue
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(d, z, linewidth=1.5, label='profile')

        land = pd.to_numeric(pd.Series([row.get('d_dune_landward_polygon', np.nan)]), errors='coerce').iloc[0]
        sea = pd.to_numeric(pd.Series([row.get('d_dune_seaward_polygon', np.nan)]), errors='coerce').iloc[0]
        if np.isfinite(land):
            ax.axvline(land, linestyle='--', linewidth=1, label='dune polygon landward')
        if np.isfinite(sea):
            ax.axvline(sea, linestyle='--', linewidth=1, label='dune polygon seaward')

        for feat in ('toe', 'crest', 'heel'):
            dd = _feature_distance(row, feat)
            if np.isfinite(dd):
                zz = float(np.interp(dd, d, z))
                ax.scatter([dd], [zz], s=50, label=feat)

        title = f"Profile {pid}"
        if cfg.beach_col in row and pd.notna(row.get(cfg.beach_col)):
            title += f" — {row.get(cfg.beach_col)}"
        ax.set_title(title)
        ax.set_xlabel('Cross-shore distance, d [m]')
        ax.set_ylabel('Elevation [m]')
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        figures.append(fig)
    return figures

def _resolve_planview_basemap_source():
    if cx is None:
        return None
    try:
        return cx.providers.Esri.WorldImagery
    except Exception:
        return None


def _line_from_points(pts: gpd.GeoDataFrame):
    if pts is None or pts.empty or len(pts) < 2:
        return None
    try:
        coords = [(geom.x, geom.y) for geom in pts.geometry if geom is not None and not geom.is_empty]
        if len(coords) < 2:
            return None
        return LineString(coords)
    except Exception:
        return None

def plot_planview_map(
    gdf: gpd.GeoDataFrame,
    *,
    structures: str | Path | gpd.GeoDataFrame | None = None,
    config: DuneDetectionConfig | None = None,
    beach: str | None = None,
    basemap: bool | None = None,
    max_profiles: int | None = None,
    figsize: tuple[float, float] | None = None,
):
    """
    Plot toe / crest / heel in plan view using the same logic as the original
    workflow plots:
      - only profiles crossing dune polygons
      - extent computed from detected feature points
      - configurable extent buffer
      - Esri.WorldImagery basemap
      - optional structure polygons
      - lines joining the detected points by feature
    """
    cfg = config or DuneDetectionConfig()

    use_basemap = cfg.planview_basemap if basemap is None else bool(basemap)
    fig_size = figsize if figsize is not None else cfg.planview_figsize
    limit_profiles = max_profiles if max_profiles is not None else cfg.planview_max_profiles

    data = gdf.copy()

    if beach is not None and cfg.beach_col in data.columns:
        data = data[data[cfg.beach_col].astype(str) == str(beach)].copy()

    # Keep only profiles that actually cross dune polygons
    mask = dune_crossing_mask(data)
    data = data.loc[mask].copy()

    if data.empty:
        raise ValueError("No dune-polygon profiles available for plan-view plotting.")

    if limit_profiles is not None and len(data) > limit_profiles:
        data = data.iloc[:limit_profiles].copy()

    if data.crs is None:
        raise ValueError("Input GeoDataFrame must have a CRS for plan-view plotting.")

    # Feature points from detected dune parameters
    layers = feature_points(data, config=cfg, features=("toe", "crest", "heel"), output_crs=None)

    # Optional structures layer
    dunes = None
    if isinstance(structures, gpd.GeoDataFrame):
        dunes = structures.copy()
    elif structures is not None:
        path = Path(structures)
        if path.exists():
            dunes = gpd.read_file(path)

    if dunes is not None:
        if dunes.crs is None:
            dunes = dunes.set_crs(data.crs, allow_override=True)
        elif dunes.crs != data.crs:
            dunes = dunes.to_crs(data.crs)

        if cfg.structure_class_col in dunes.columns:
            dunes = dunes[dunes[cfg.structure_class_col].astype(str).isin(cfg.dune_values)].copy()

    crs_plot = cfg.planview_plot_crs if use_basemap else data.crs

    plot_layers = {}
    all_layers = []
    for feat, pts in layers.items():
        if pts is None or pts.empty:
            plot_layers[feat] = pts
            continue
        pts_p = pts.to_crs(crs_plot)
        if "profile_id" in pts_p.columns:
            pts_p = pts_p.sort_values("profile_id")
        plot_layers[feat] = pts_p
        all_layers.append(pts_p)

    if not all_layers:
        raise ValueError("No valid toe/crest/heel points available for plan-view plotting.")

    all_pts = pd.concat(all_layers, ignore_index=True)
    all_pts = gpd.GeoDataFrame(all_pts, geometry="geometry", crs=crs_plot)

    minx, miny, maxx, maxy = all_pts.total_bounds
    dx = max(maxx - minx, 1.0)
    dy = max(maxy - miny, 1.0)
    buf = cfg.planview_extent_buffer_ratio

    plot_dunes = None
    if dunes is not None and not dunes.empty:
        plot_dunes = dunes.to_crs(crs_plot)

    fig, ax = plt.subplots(figsize=fig_size)

    # Draw dunes polygons first
    if plot_dunes is not None and not plot_dunes.empty:
        plot_dunes.plot(ax=ax, alpha=0.25, edgecolor="black", linewidth=0.7)

    styles = {
        "toe": dict(marker="o", markersize=18, label="toe"),
        "crest": dict(marker="^", markersize=18, label="crest"),
        "heel": dict(marker="s", markersize=18, label="heel"),
    }

    # Draw lines + points by feature
    for feat in ("toe", "crest", "heel"):
        pts = plot_layers.get(feat)
        if pts is None or pts.empty:
            continue

        line = _line_from_points(pts)
        if line is not None:
            gpd.GeoSeries([line], crs=crs_plot).plot(ax=ax, linewidth=1.6, alpha=0.85)

        pts.plot(ax=ax, **styles[feat])

    ax.set_xlim(minx - dx * buf, maxx + dx * buf)
    ax.set_ylim(miny - dy * buf, maxy + dy * buf)

    if use_basemap and cx is not None:
        try:
            source = _resolve_planview_basemap_source()
            if source is not None:
                cx.add_basemap(ax, source=source, crs=crs_plot)
        except Exception as exc:
            print(f"Basemap failed: {type(exc).__name__}: {exc}")

    title = "Detected dune parameters in plan view"
    if beach is not None:
        title += f" — {beach}"

    ax.set_title(title)
    ax.set_xlabel(f"X ({crs_plot})")
    ax.set_ylabel(f"Y ({crs_plot})")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    return fig, ax