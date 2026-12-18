"""Spectral / radar index maths on plain numpy arrays.

Everything here is pure numpy so it is unit-testable without any network access.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

# Sentinel-2 Scene Classification (SCL) classes treated as invalid:
# 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud medium/high, 10 cirrus, 11 snow
SCL_INVALID = (0, 1, 3, 8, 9, 10, 11)

# From processing baseline 04.00 (Jan 2022) L2A reflectances carry a +1000 offset.
BOA_OFFSET = 1000.0


def s2_offset(processing_baseline: str | None) -> float:
    """Return the DN offset to subtract for a given ``s2:processing_baseline``."""
    if not processing_baseline:
        return 0.0
    try:
        return BOA_OFFSET if float(processing_baseline) >= 4.0 else 0.0
    except ValueError:
        return 0.0


def to_reflectance(dn: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Convert L2A digital numbers to surface reflectance (0 DN = nodata -> NaN)."""
    dn = dn.astype(np.float32)
    refl = (dn - offset) / 10000.0
    refl[dn == 0] = np.nan
    return refl


def scl_valid(scl: np.ndarray) -> np.ndarray:
    """Boolean mask of clear pixels from an SCL band."""
    return ~np.isin(scl, SCL_INVALID)


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (nir - red) / (nir + red)
    return np.where(np.isfinite(out), out, np.nan).astype(np.float32)


def bsi(blue, red, nir, swir1) -> np.ndarray:
    """Bare Soil Index: ((SWIR1+RED)-(NIR+BLUE)) / ((SWIR1+RED)+(NIR+BLUE))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = ((swir1 + red) - (nir + blue)) / ((swir1 + red) + (nir + blue))
    return np.where(np.isfinite(out), out, np.nan).astype(np.float32)


def to_stored_scale(index: np.ndarray) -> np.ndarray:
    """Map an index in [-1, 1] to the 0-200 'stored' scale (value*100 + 100).

    Downstream age models were trained on this scale (NDVI of a closed canopy
    ~ 165, bare soil ~ 110), so the extractor can emit it directly.
    """
    return index * 100.0 + 100.0


def lee_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Lee speckle filter on one 2-D linear-power SAR image. NaNs are preserved."""
    img = img.astype(np.float32)
    nan = ~np.isfinite(img)
    if nan.all():
        return img
    work = np.where(nan, np.nanmean(img), img)
    mean = uniform_filter(work, size)
    sqr_mean = uniform_filter(work * work, size)
    var = np.maximum(sqr_mean - mean * mean, 0.0)
    overall_var = float(np.var(work[~nan]))
    weights = var / (var + overall_var + 1e-10)
    out = mean + weights * (work - mean)
    out[nan] = np.nan
    return out


def rvi(vv_lin: np.ndarray, vh_lin: np.ndarray) -> np.ndarray:
    """Dual-pol Radar Vegetation Index 4*VH / (VV+VH) on linear backscatter."""
    denom = vv_lin + vh_lin
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(denom > 0, 4.0 * vh_lin / denom, np.nan)
    return out.astype(np.float32)


def to_db(lin: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(lin > 0, 10.0 * np.log10(lin), np.nan)
    return out.astype(np.float32)
