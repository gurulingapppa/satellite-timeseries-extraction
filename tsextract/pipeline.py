"""End-to-end extraction: polygons -> chunks -> monthly scenes -> per-farm series."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
from rasterio.enums import Resampling

from tsextract import indices as ix
from tsextract.cloudfill import fill_gaps
from tsextract.grid import grid_for_bounds
from tsextract.polygons import split_spatially
from tsextract.reader import read_many
from tsextract.schema import S1_INDICES, S2_INDICES, to_wide
from tsextract.stac import group_by_month, month_range, period_bounds, search
from tsextract.zonal import build_pixel_index, zonal_mean

log = logging.getLogger("tsextract")

S2_BANDS = {"B02": Resampling.nearest, "B04": Resampling.nearest,
            "B08": Resampling.nearest, "B11": Resampling.bilinear,
            "SCL": Resampling.nearest}


@dataclass
class ExtractConfig:
    start: str = "2024-01"
    end: str = "2024-12"
    indices: tuple = ("NDVI", "BSI", "VH", "VV", "RVI")
    max_cloud: float = 70.0          # scene-level filter before the pixel SCL mask
    s2_reducer: str = "median"       # monthly composite: median | max | min
    sigma: float = 0.3               # Gaussian smoothing (months) after gap fill
    stored_scale: bool = True        # NDVI/BSI as value*100+100
    lee_size: int = 3
    max_farms_per_chunk: int = 2000
    max_extent_deg: float = 0.25
    workers: int | None = None
    stats: dict = field(default_factory=dict)


def _reduce(stack, how):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return {"median": np.nanmedian, "max": np.nanmax,
                    "min": np.nanmin, "mean": np.nanmean}[how](stack, axis=0)


def _s2_month(items, grid, cfg):
    """Read all S2 scenes of one month -> composite NDVI, BSI rasters (or None)."""
    if not items:
        return None, None
    jobs = [(it.assets[b].href, rs) for it in items for b, rs in S2_BANDS.items()]
    arrs = read_many(jobs, grid, cfg.workers)
    nd, bs = [], []
    for i, it in enumerate(items):
        b02, b04, b08, b11, scl = arrs[i * 5:(i + 1) * 5]
        off = ix.s2_offset(it.properties.get("s2:processing_baseline"))
        blue, red, nir, swir = (ix.to_reflectance(np.nan_to_num(a), off)
                                for a in (b02, b04, b08, b11))
        ok = ix.scl_valid(np.nan_to_num(scl))
        n = ix.ndvi(nir, red)
        b = ix.bsi(blue, red, nir, swir)
        n[~ok] = np.nan
        b[~ok] = np.nan
        nd.append(n)
        bs.append(b)
    cfg.stats["s2_scenes"] = cfg.stats.get("s2_scenes", 0) + len(items)
    return _reduce(np.stack(nd), cfg.s2_reducer), _reduce(np.stack(bs), cfg.s2_reducer)


def _s1_month(items, grid, cfg):
    """Read all S1 RTC scenes of one month -> mean VH dB, VV dB, RVI rasters."""
    if not items:
        return None
    jobs = [(it.assets[p].href, Resampling.bilinear) for it in items
            for p in ("vh", "vv") if p in it.assets]
    if len(jobs) != 2 * len(items):
        items = [it for it in items if "vh" in it.assets and "vv" in it.assets]
        jobs = [(it.assets[p].href, Resampling.bilinear) for it in items for p in ("vh", "vv")]
    arrs = read_many(jobs, grid, cfg.workers)
    vh_db, vv_db, rv = [], [], []
    for i in range(len(items)):
        vh = ix.lee_filter(arrs[2 * i], cfg.lee_size)
        vv = ix.lee_filter(arrs[2 * i + 1], cfg.lee_size)
        vh_db.append(ix.to_db(vh))
        vv_db.append(ix.to_db(vv))
        rv.append(ix.rvi(vv, vh))
    cfg.stats["s1_scenes"] = cfg.stats.get("s1_scenes", 0) + len(items)
    return {"VH": _reduce(np.stack(vh_db), "mean"), "VV": _reduce(np.stack(vv_db), "mean"),
            "RVI": _reduce(np.stack(rv), "mean")}


def _extract_chunk(gdf, months, cfg):
    grid = grid_for_bounds(gdf.total_bounds)
    geoms = gdf.to_crs(grid.crs).geometry
    idx_center = build_pixel_index(geoms, grid.transform, grid.shape, all_touched=False)
    idx_touch = build_pixel_index(geoms, grid.transform, grid.shape, all_touched=True)
    n, nm = len(gdf), len(months)
    want = set(cfg.indices)
    out = {k: np.full((n, nm), np.nan, np.float32) for k in want}
    bbox = gdf.total_bounds
    t_start, t_end = period_bounds(months)

    if want & set(S2_INDICES):
        s2 = group_by_month(search("sentinel-2-l2a", bbox, t_start, t_end,
                                   cfg.max_cloud), months)
        for j, m in enumerate(months):
            nd, bs = _s2_month(s2[m], grid, cfg)
            if nd is None:
                continue
            if "NDVI" in want:
                out["NDVI"][:, j] = zonal_mean(nd, idx_center, robust=True)
            if "BSI" in want:
                out["BSI"][:, j] = zonal_mean(bs, idx_center, robust=True)
            log.info("S2 %s: %d scenes", m, len(s2[m]))

    if want & set(S1_INDICES):
        s1 = group_by_month(search("sentinel-1-rtc", bbox, t_start, t_end), months)
        for j, m in enumerate(months):
            r = _s1_month(s1[m], grid, cfg)
            if r is None:
                continue
            for k in want & set(S1_INDICES):
                out[k][:, j] = zonal_mean(r[k], idx_touch, robust=False)
            log.info("S1 %s: %d scenes", m, len(s1[m]))
    return out, idx_center[3]


def extract(farms: gpd.GeoDataFrame, cfg: ExtractConfig | None = None):
    """Extract monthly series for every farm. Returns a wide DataFrame.

    Timing/scene counts are written into ``cfg.stats``.
    """
    cfg = cfg or ExtractConfig()
    t0 = time.perf_counter()
    months = month_range(cfg.start, cfg.end)
    labels = split_spatially(farms, cfg.max_farms_per_chunk, cfg.max_extent_deg)
    n, nm = len(farms), len(months)
    mats = {k: np.full((n, nm), np.nan, np.float32) for k in cfg.indices}
    npix = np.zeros(n, np.int64)
    cfg.stats.update(chunks=int(labels.max() + 1) if n else 0, farms=n, months=nm)

    for c in range(cfg.stats["chunks"]):
        sel = np.flatnonzero(labels == c)
        log.info("chunk %d/%d: %d farms", c + 1, cfg.stats["chunks"], sel.size)
        res, counts = _extract_chunk(farms.iloc[sel], months, cfg)
        for k, v in res.items():
            mats[k][sel] = v
        npix[sel] = counts

    raw_gaps = {k: float(np.isnan(v).mean()) for k, v in mats.items()}
    for k in mats:
        mats[k] = fill_gaps(mats[k], sigma=cfg.sigma if k in S2_INDICES else 0.0)
        if cfg.stored_scale and k in S2_INDICES:
            mats[k] = ix.to_stored_scale(mats[k])
    cfg.stats.update(raw_gap_fraction=raw_gaps, seconds=time.perf_counter() - t0)
    return to_wide(farms["farm_id"], months, mats, extra={"n_pixels": npix})
