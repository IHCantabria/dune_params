"""
Example: Convert a GeoDataFrame stored as a pickle file to Parquet format,
ensuring compatibility with Arrow, preserving geometry and pybeach compatibility.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "examples" / "data" / "cantabria"
PKL = DATA_DIR / "profiles_35m_checked.pkl"
PARQUET = DATA_DIR / "profiles_35m_checked.parquet"


KEEP_VARS = [
    "id",
    "Playa",
    "dist_lnero",
    "d",
    "z",
    "z_corregido",
    "X",
    "Y",
    "geometry",
]


def is_missing(value):
    try:
        out = pd.isna(value)
        return isinstance(out, (bool, np.bool_)) and bool(out)
    except Exception:
        return False


def to_arrow_safe(value):
    """numpy/JAX/pandas objects to Python natives"""
    if value is None or is_missing(value):
        return None

    if isinstance(value, (str, bytes)):
        return value.decode() if isinstance(value, bytes) else value

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None

    try:
        arr = np.asarray(value)
        if arr.ndim == 0:
            return to_arrow_safe(arr.item())

        try:
            arr = arr.astype(float).ravel()
            return [float(x) if np.isfinite(x) else None for x in arr]
        except Exception:
            return [str(x) for x in arr.ravel()]
    except Exception:
        return str(value)
    
def get_column_values(df, col: str):
    vals = df[col].to_numpy(dtype=object, copy=True)
    return [to_arrow_safe(v) for v in vals]


print(f"Reading: {PKL}")
gdf = pd.read_pickle(PKL)

if not isinstance(gdf, gpd.GeoDataFrame):
    if "geometry" not in gdf.columns:
        raise ValueError("Pickle does not contain a GeoDataFrame or a geometry column.")
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=getattr(gdf, "crs", None))

geom_col = gdf.geometry.name
keep = [c for c in KEEP_VARS if c in gdf.columns]
if geom_col not in keep:
    keep.append(geom_col)

print(f"Keeping columns: {keep}")

# Build a plain DataFrame column by column. This avoids GeoDataFrame list
# slicing and therefore avoids the ArrowExtensionArray.sum bug.
data = {col: get_column_values(gdf, col) for col in keep}
out_df = pd.DataFrame(data)

# Geometry is handled separately and never converted to object/list.
geom = gpd.GeoSeries(gdf.geometry.to_numpy(copy=True), crs=gdf.crs)
out = gpd.GeoDataFrame(out_df, geometry=geom, crs=gdf.crs)
out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()

print(f"Writing: {PARQUET}")
out.to_parquet(PARQUET, index=False)

print("Done.")
print(f"Rows: {len(out)}")
print(f"CRS: {out.crs}")
print(f"Output: {PARQUET}")
