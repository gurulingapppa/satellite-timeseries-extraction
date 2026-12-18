"""Windowed COG reads straight onto a chunk's UTM grid (no Dask, no full scenes).

``WarpedVRT`` makes GDAL fetch only the internal COG tiles that intersect the
chunk window and resample them onto the shared grid. Reads are issued from a
thread pool because they are network bound.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from tsextract.grid import Grid

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    GDAL_HTTP_MULTIPLEX="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MAX_RETRY="5",
    GDAL_HTTP_RETRY_DELAY="2",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff",
    VSI_CACHE="TRUE",
)


def read_on_grid(href: str, grid: Grid, resampling=Resampling.nearest,
                 retries: int = 3) -> np.ndarray:
    """Read band 1 of ``href`` resampled onto ``grid``; nodata -> NaN (float32)."""
    for attempt in range(retries):
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
                nodata = src.nodata
                with WarpedVRT(src, crs=grid.crs, transform=grid.transform,
                               width=grid.width, height=grid.height,
                               resampling=resampling,
                               src_nodata=nodata, nodata=nodata) as vrt:
                    arr = vrt.read(1).astype(np.float32)
            if nodata is not None:
                arr[arr == nodata] = np.nan
            return arr
        except rasterio.errors.RasterioIOError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def read_many(jobs, grid: Grid, workers: int | None = None) -> list[np.ndarray]:
    """Read ``[(href, resampling), ...]`` concurrently, preserving order."""
    workers = workers or min(32, (os.cpu_count() or 4) * 4)
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda j: read_on_grid(j[0], grid, j[1]), jobs))
