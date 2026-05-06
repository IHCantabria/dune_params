from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import geopandas as gpd

try:
    from pyproj import CRS
except Exception:  # pragma: no cover
    CRS = None

from .config import DuneDetectionConfig
from .proxy import load_profiles_pickle, load_polygon_layer, normalize_geodataframe_columns
from .utils import coerce_numeric_1d, line_coordinates, distance_from_xy


PROFILE_COLUMN_ALIASES = {
    "z_corregid": "z_corregido",
    "Comunidad_": "Comunidad",
    "Composici": "Composicion",
}


def read_prj_crs(prj_path: str | Path | None):
    """Read CRS from a .prj file when available."""
    if CRS is None or prj_path is None:
        return None
    path = Path(prj_path)
    if not path.exists():
        return None
    for enc in ("utf-8", "latin-1"):
        try:
            return CRS.from_wkt(path.read_text(encoding=enc, errors="ignore"))
        except Exception:
            pass
    return None


def normalize_profile_columns(gdf: gpd.GeoDataFrame | pd.DataFrame) -> gpd.GeoDataFrame:
    """Normalize column names from pickle, GeoParquet, GPKG or Shapefile inputs."""
    out = normalize_geodataframe_columns(gdf).copy()
    if not isinstance(out, gpd.GeoDataFrame):
        if "geometry" not in out.columns:
            raise ValueError("Profile table has no active geometry column.")
        out = gpd.GeoDataFrame(out, geometry="geometry", crs=getattr(gdf, "crs", None))

    for short_name, full_name in PROFILE_COLUMN_ALIASES.items():
        if short_name in out.columns and full_name not in out.columns:
            out[full_name] = out[short_name]
    return out


def _load_profiles_raw(path: str | Path) -> gpd.GeoDataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".shp", ".gpkg", ".geojson", ".json"}:
        return gpd.read_file(path)
    if suffix in {".parquet", ".geoparquet"}:
        return gpd.read_parquet(path)
    if suffix == ".feather":
        return gpd.read_feather(path)
    if suffix in {".pkl", ".pickle"}:
        gdf = load_profiles_pickle(str(path))
        if not isinstance(gdf, gpd.GeoDataFrame):
            if "geometry" not in gdf.columns:
                raise ValueError(f"{path} is not a GeoDataFrame and has no geometry column.")
            gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=getattr(gdf, "crs", None))
        return gdf
    raise ValueError(f"Unsupported profile format: {path.suffix}")


def _ensure_crs(gdf: gpd.GeoDataFrame, prj_path: str | Path | None = None) -> gpd.GeoDataFrame:
    if gdf.crs is not None:
        return gdf
    crs = read_prj_crs(prj_path)
    if crs is not None:
        return gdf.set_crs(crs, allow_override=True)
    return gdf


def _repair_arrays_from_geometry(gdf: gpd.GeoDataFrame, config: DuneDetectionConfig) -> gpd.GeoDataFrame:
    """Repair X/Y/d/z arrays when the source is a 3D profile line.

    Shapefile/DBF fields are limited and often truncate long profile arrays. If
    the active geometry contains many points, this function can reconstruct X, Y
    and d, and z when the geometry is 3D. If the geometry is only a 2D segment,
    the profile elevation still needs to come from a robust table format such as
    pickle or GeoParquet.
    """
    out = gdf.copy()
    x_vals, y_vals, d_vals, z_vals = [], [], [], []
    use_geom_xyd = False
    use_geom_z = False

    for _, row in out.iterrows():
        coords = line_coordinates(row.geometry)
        if coords.shape[0] >= 2:
            x = coords[:, 0]
            y = coords[:, 1]
            d = distance_from_xy(x, y)
            z = coords[:, 2] if coords.shape[1] >= 3 else np.asarray([], dtype=float)
        else:
            x = y = d = z = np.asarray([], dtype=float)

        # Use geometry-derived arrays only when they are more informative than
        # the attribute arrays. This avoids overwriting valid pkl/parquet arrays.
        d_attr = coerce_numeric_1d(row.get(config.d_col, []))
        x_attr = coerce_numeric_1d(row.get(config.x_col, []))
        y_attr = coerce_numeric_1d(row.get(config.y_col, []))
        z_attr = coerce_numeric_1d(row.get(config.z_col, []))
        if len(d) > max(len(d_attr), 2) and len(x) == len(y) == len(d):
            use_geom_xyd = True
            x_vals.append(x.tolist())
            y_vals.append(y.tolist())
            d_vals.append(d.tolist())
        else:
            x_vals.append(row.get(config.x_col, None))
            y_vals.append(row.get(config.y_col, None))
            d_vals.append(row.get(config.d_col, None))
        if len(z) > max(len(z_attr), 2):
            use_geom_z = True
            z_vals.append(z.tolist())
        else:
            z_vals.append(row.get(config.z_col, None))

    if use_geom_xyd:
        out[config.x_col] = x_vals
        out[config.y_col] = y_vals
        out[config.d_col] = d_vals
    if use_geom_z:
        out[config.z_col] = z_vals
    return out


def validate_profile_arrays(gdf: gpd.GeoDataFrame, config: DuneDetectionConfig, *, min_points: int = 10) -> None:
    """Raise a clear error if the profile source cannot support dune detection."""
    if config.z_col not in gdf.columns and config.z_fallback_col in gdf.columns:
        return
    if config.z_col not in gdf.columns:
        raise ValueError(
            f"Elevation column {config.z_col!r} is missing. Use a profile table containing z/z_corregido arrays "
            "or a 3D profile line source."
        )

    # Check a small sample to avoid running the whole detector on truncated DBF arrays.
    sample = gdf.head(min(25, len(gdf)))
    good = 0
    for _, row in sample.iterrows():
        d = coerce_numeric_1d(row.get(config.d_col, []))
        z = coerce_numeric_1d(row.get(config.z_col, []))
        if min(len(d), len(z)) >= min_points:
            good += 1
    if len(sample) and good == 0:
        raise ValueError(
            "The profile arrays could not be read with enough points. This commonly happens when a Shapefile DBF "
            "truncated long d/z arrays. Use the original .pkl/.parquet profile table, or a 3D profile line source."
        )


def load_profiles(
    profiles_path: str | Path,
    *,
    prj_path: str | Path | None = None,
    config: DuneDetectionConfig | None = None,
) -> gpd.GeoDataFrame:
    """Load and normalize a profile dataset.

    Supported profile formats are ``.pkl``, ``.parquet``, ``.gpkg``, ``.geojson``
    and ``.shp``. Shapefiles are supported when the elevation profile is stored in
    a parseable attribute array or in 3D line coordinates; ordinary 2D shapefiles
    with truncated DBF arrays are not sufficient for dune-parameter detection.
    """
    cfg = config or DuneDetectionConfig()
    gdf = normalize_profile_columns(_load_profiles_raw(profiles_path))
    gdf = _ensure_crs(gdf, prj_path)

    if cfg.z_col not in gdf.columns and cfg.z_fallback_col in gdf.columns:
        gdf[cfg.z_col] = gdf[cfg.z_fallback_col]
    gdf = _repair_arrays_from_geometry(gdf, cfg)
    validate_profile_arrays(gdf, cfg)
    return gdf


def load_structures(
    structures_path: str | Path,
    *,
    profiles_crs=None,
    config: DuneDetectionConfig | None = None,
) -> gpd.GeoDataFrame:
    """Load and prepare dune polygons from the coastal-defence/structure layer."""
    from .proxy import prepare_dune_polygons

    cfg = config or DuneDetectionConfig()
    structures = normalize_geodataframe_columns(load_polygon_layer(str(structures_path)))
    class_col = cfg.structure_class_col if cfg.structure_class_col in structures.columns else None
    return prepare_dune_polygons(
        structures,
        profiles_crs=profiles_crs,
        class_col=class_col,
        dune_values=cfg.dune_values,
        assume_all_if_missing=cfg.assume_all_polygons_are_dunes_if_no_class,
        fallback_crs=cfg.structures_fallback_crs,
    )
