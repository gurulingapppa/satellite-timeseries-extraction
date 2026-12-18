"""Per-polygon zonal statistics with a numba kernel.

Polygons are rasterised ONCE per spatial chunk into a flat (row, col) pixel
index; every month / band then reuses it. OpenEO equivalent: aggregate_spatial.
"""
from __future__ import annotations

import numpy as np
from affine import Affine
from numba import njit, prange
from rasterio.features import geometry_mask


def _mask_in_window(geom, transform, shape, all_touched):
    """Rasterise one geometry only inside its own bounding window of the grid."""
    h, w = shape
    minx, miny, maxx, maxy = geom.bounds
    inv = ~transform
    c0, r0 = inv * (minx, maxy)
    c1, r1 = inv * (maxx, miny)
    c0, c1 = sorted((c0, c1))
    r0, r1 = sorted((r0, r1))
    c0, r0 = max(int(np.floor(c0)) - 1, 0), max(int(np.floor(r0)) - 1, 0)
    c1, r1 = min(int(np.ceil(c1)) + 1, w), min(int(np.ceil(r1)) + 1, h)
    if c1 <= c0 or r1 <= r0:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    win_t = transform * Affine.translation(c0, r0)
    m = geometry_mask([geom], transform=win_t, out_shape=(r1 - r0, c1 - c0),
                      invert=True, all_touched=all_touched)
    r, c = np.nonzero(m)
    return (r + r0).astype(np.int32), (c + c0).astype(np.int32)


def build_pixel_index(geoms, transform, shape, all_touched: bool = False):
    """Return (rows, cols, offsets, counts) for each geometry on the given grid.

    Each polygon is rasterised inside its own small window, so the cost is
    O(polygon area) instead of O(grid size) per polygon. Polygons smaller than a
    pixel fall back to ``all_touched`` so they still get a value.
    """
    rows, cols, offsets, counts = [], [], [], []
    off = 0
    for g in geoms:
        r, c = _mask_in_window(g, transform, shape, all_touched)
        if r.size == 0 and not all_touched:
            r, c = _mask_in_window(g, transform, shape, True)
        rows.append(r)
        cols.append(c)
        offsets.append(off)
        counts.append(r.size)
        off += r.size
    cat = lambda xs: np.concatenate(xs) if xs else np.empty(0, np.int32)  # noqa: E731
    return cat(rows), cat(cols), np.asarray(offsets, np.int64), np.asarray(counts, np.int64)


@njit(cache=True)
def _robust_mean(vals):
    """Mean of finite values inside mean +/- 1 std (falls back to the plain mean)."""
    n = 0
    s = 0.0
    for v in vals:
        if np.isfinite(v):
            n += 1
            s += v
    if n == 0:
        return np.nan
    m = s / n
    ss = 0.0
    for v in vals:
        if np.isfinite(v):
            ss += (v - m) * (v - m)
    sd = np.sqrt(ss / n)
    k = 0
    t = 0.0
    for v in vals:
        if np.isfinite(v) and (m - sd) <= v <= (m + sd):
            k += 1
            t += v
    return t / k if k > 0 else m


@njit(cache=True)
def _plain_mean(vals):
    n = 0
    s = 0.0
    for v in vals:
        if np.isfinite(v):
            n += 1
            s += v
    return s / n if n > 0 else np.nan


@njit(parallel=True, cache=True)
def _kernel(stack, rows, cols, offsets, counts, robust):
    nt = stack.shape[0]
    npoly = offsets.shape[0]
    out = np.empty((npoly, nt), dtype=np.float32)
    for p in prange(npoly):
        n = counts[p]
        o = offsets[p]
        buf = np.empty(n, dtype=np.float32)
        for t in range(nt):
            if n == 0:
                out[p, t] = np.nan
                continue
            for i in range(n):
                buf[i] = stack[t, rows[o + i], cols[o + i]]
            out[p, t] = _robust_mean(buf) if robust else _plain_mean(buf)
    return out


def zonal_mean(stack: np.ndarray, index, robust: bool = True) -> np.ndarray:
    """Per-polygon mean of a (time, y, x) or (y, x) stack -> (n_polygons, time)."""
    stack = np.asarray(stack, dtype=np.float32)
    squeeze = stack.ndim == 2
    if squeeze:
        stack = stack[None]
    rows, cols, offsets, counts = index
    out = _kernel(np.ascontiguousarray(stack), rows, cols, offsets, counts, robust)
    return out[:, 0] if squeeze else out
