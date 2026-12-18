"""Farm polygon loading, repair, spatial chunking and a synthetic field generator."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
from shapely.affinity import rotate
from shapely.geometry import Polygon, box
from sklearn.cluster import KMeans


def load_farms(path: str, id_col: str | None = None) -> gpd.GeoDataFrame:
    """Read polygons, drop empty geometries, repair invalid ones, ensure a ``farm_id``."""
    gdf = gpd.read_file(path)
    return clean_farms(gdf, id_col)


def clean_farms(gdf: gpd.GeoDataFrame, id_col: str | None = None) -> gpd.GeoDataFrame:
    gdf = gdf.to_crs(4326) if gdf.crs else gdf.set_crs(4326)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    bad = ~gdf.geometry.is_valid
    if bad.any():
        gdf.loc[bad, "geometry"] = gdf.loc[bad, "geometry"].buffer(0)
        gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty]
    gdf = gdf.reset_index(drop=True)
    if id_col and id_col in gdf.columns:
        gdf["farm_id"] = gdf[id_col].astype(str)
    elif "farm_id" not in gdf.columns:
        gdf["farm_id"] = [f"F{i:06d}" for i in range(len(gdf))]
    return gdf


def split_spatially(gdf: gpd.GeoDataFrame, max_farms_per_chunk: int = 2000,
                    max_extent_deg: float = 0.25, seed: int = 42) -> np.ndarray:
    """K-means on centroids so each chunk is compact (small raster window).

    The number of clusters grows until every chunk has <= ``max_farms_per_chunk``
    farms and a bounding box no wider than ``max_extent_deg``.
    OpenEO equivalent: the client-side ``UDF_KMEANS_SPLIT`` before batch jobs.
    """
    b = gdf.geometry.bounds.to_numpy() if len(gdf) else np.empty((0, 4))
    pts = np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])
    n = len(pts)
    if n == 0:
        return np.empty(0, dtype=int)
    k = max(1, int(np.ceil(n / max_farms_per_chunk)))
    while True:
        k = min(k, n)
        labels = np.zeros(n, int) if k == 1 else \
            KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(pts)
        ok = True
        for c in range(k):
            b = gdf.geometry[labels == c].total_bounds
            if (labels == c).sum() > max_farms_per_chunk or \
               max(b[2] - b[0], b[3] - b[1]) > max_extent_deg:
                ok = False
                break
        if ok or k == n:
            return labels
        k += 1


def synthetic_fields(n: int, center=(75.70, 30.45), spread_km: float = 8.0,
                     min_side_m: float = 60.0, max_side_m: float = 220.0,
                     seed: int = 0) -> gpd.GeoDataFrame:
    """Generate ``n`` non-overlapping rectangular 'field' polygons around ``center``.

    Used for benchmarks/demos so no real farm boundaries are needed.
    """
    rng = np.random.default_rng(seed)
    lon0, lat0 = center
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(lat0))
    geoms, placed = [], []
    tries = 0
    while len(geoms) < n and tries < n * 200:
        tries += 1
        cx, cy = rng.uniform(-spread_km / 2, spread_km / 2, 2) * 1000
        w, h = rng.uniform(min_side_m, max_side_m, 2)
        g = rotate(box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                   rng.uniform(-20, 20), origin="center")
        if any(g.buffer(15).intersects(p) for p in placed):
            continue
        placed.append(g)
        xs, ys = g.exterior.coords.xy
        lon = lon0 + np.asarray(xs) / m_per_deg_lon
        lat = lat0 + np.asarray(ys) / m_per_deg_lat
        geoms.append(Polygon(zip(lon, lat)))
    gdf = gpd.GeoDataFrame({"farm_id": [f"F{i:05d}" for i in range(len(geoms))]},
                           geometry=geoms, crs=4326)
    return gdf
