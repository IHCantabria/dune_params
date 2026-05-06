from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString


_NUMERIC_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def is_missing(value: Any) -> bool:
    try:
        out = pd.isna(value)
        return isinstance(out, (bool, np.bool_)) and bool(out)
    except Exception:
        return False


def coerce_numeric_1d(value: Any) -> np.ndarray:
    """Convert arrays, lists and array-like strings into a finite 1D float array.

    Shapefile DBF fields often store arrays as strings. If the DBF field was
    truncated, this parser will still return the numeric values that are present;
    higher-level validators decide whether the array is long enough for the
    profile detector.
    """
    if value is None or is_missing(value):
        return np.asarray([], dtype=float)
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, (list, tuple, pd.Series)):
        arr = np.asarray(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return np.asarray([], dtype=float)
        # Preserve scientific notation and numbers inside strings such as
        # "np.float64(1.23)" or "array([1, 2, 3])".
        nums = _NUMERIC_RE.findall(text)
        if not nums:
            return np.asarray([], dtype=float)
        arr = np.asarray(nums, dtype=float)
    else:
        try:
            arr = np.asarray(value)
        except Exception:
            return np.asarray([], dtype=float)
    try:
        arr = np.asarray(arr, dtype=float).ravel()
    except Exception:
        return np.asarray([], dtype=float)
    return arr[np.isfinite(arr)]


def line_coordinates(geom) -> np.ndarray:
    """Return coordinates from a LineString/MultiLineString as an ``(n, k)`` array."""
    if geom is None or getattr(geom, "is_empty", True):
        return np.empty((0, 2), dtype=float)
    if isinstance(geom, LineString):
        return np.asarray(geom.coords, dtype=float)
    if isinstance(geom, MultiLineString):
        parts = [np.asarray(part.coords, dtype=float) for part in geom.geoms if not part.is_empty]
        return np.vstack(parts) if parts else np.empty((0, 2), dtype=float)
    try:
        return np.asarray(geom.coords, dtype=float)
    except Exception:
        return np.empty((0, 2), dtype=float)


def distance_from_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cumulative distance along an XY line."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) != len(y) or len(x) == 0:
        return np.asarray([], dtype=float)
    if len(x) == 1:
        return np.asarray([0.0], dtype=float)
    ds = np.hypot(np.diff(x), np.diff(y))
    return np.concatenate([[0.0], np.cumsum(ds)])


def finite_float(value: Any, default: float = np.nan) -> float:
    try:
        x = float(pd.to_numeric(value, errors="coerce"))
        return x if np.isfinite(x) else default
    except Exception:
        return default


def is_true(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or is_missing(value):
        return False
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y", "si", "sí", "s", "dune", "duna"}
