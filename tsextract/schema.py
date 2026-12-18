"""Output schema (wide ``YYYY-MM_INDEX`` columns) and the OpenEO operator map."""
from __future__ import annotations

import numpy as np
import pandas as pd

S2_INDICES = ("NDVI", "BSI")
S1_INDICES = ("VH", "VV", "RVI")
ALL_INDICES = S2_INDICES + S1_INDICES


def column(month: str, index: str) -> str:
    return f"{month}_{index}"


def to_wide(farm_ids, months, matrices: dict[str, np.ndarray],
            extra: dict | None = None) -> pd.DataFrame:
    """Assemble ``{index: (n_farms, n_months)}`` into one wide DataFrame.

    Columns: ``farm_id``, any ``extra`` columns, then ``YYYY-MM_INDEX`` for every
    index (in ``ALL_INDICES`` order) and month.
    """
    data = {"farm_id": list(farm_ids)}
    for k, v in (extra or {}).items():
        data[k] = v
    for idx in ALL_INDICES:
        if idx not in matrices:
            continue
        mat = matrices[idx]
        for j, m in enumerate(months):
            data[column(m, idx)] = np.round(mat[:, j].astype(np.float64), 4)
    return pd.DataFrame(data)


def ts_columns(df: pd.DataFrame, index: str) -> list[str]:
    return [c for c in df.columns if c.endswith(f"_{index}") and c[:4].isdigit()]


# Pipeline step -> OpenEO process. Keeps the local implementation portable to
# any OpenEO back-end (each row is a drop-in node of an OpenEO process graph).
OPENEO_MAPPING = [
    ("Spatial chunking (k-means on centroids)", "client-side split, one batch job per chunk", "polygons.split_spatially"),
    ("Scene search (S2 L2A / S1 RTC)", "load_collection(spatial_extent, temporal_extent)", "stac.search"),
    ("Windowed read onto UTM grid", "load_collection + resample_spatial(projection, resolution)", "reader.read_on_grid"),
    ("SCL cloud / shadow mask", "mask(SCL in {0,1,3,8,9,10,11})", "indices.scl_valid"),
    ("BOA offset harmonisation", "apply(x - 1000) / linear_scale_range", "indices.to_reflectance"),
    ("NDVI / BSI", "ndvi() / reduce_dimension(bands, custom formula)", "indices.ndvi / indices.bsi"),
    ("Lee speckle filter", "apply_neighborhood(run_udf, size=3x3)", "indices.lee_filter"),
    ("RVI, dB conversion", "reduce_dimension(bands) / apply(10*log10(x))", "indices.rvi / indices.to_db"),
    ("Monthly composite", "aggregate_temporal_period(period='month', reducer=median or mean)", "pipeline._s2_month / _s1_month"),
    ("Per-farm zonal mean", "aggregate_spatial(geometries, reducer=mean)", "zonal.zonal_mean"),
    ("Temporal gap fill + smoothing", "apply_dimension(t, array_interpolate_linear) + run_udf(gaussian)", "cloudfill.fill_gaps"),
    ("Stored scale (x*100+100)", "linear_scale_range(-1, 1, 0, 200)", "indices.to_stored_scale"),
]


def openeo_table_markdown() -> str:
    rows = ["| Step | OpenEO process | Implemented in |", "|---|---|---|"]
    rows += [f"| {a} | `{b}` | `{c}` |" for a, b, c in OPENEO_MAPPING]
    return "\n".join(rows)
