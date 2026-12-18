"""Temporal gap filling: linear interpolation + edge hold + Gaussian smoothing.

Vectorised port of the original per-pixel OpenEO UDF (``UDF_CLOUD_FILL_GAUSSIAN``)
applied to a whole (n_series, n_months) matrix at once.
OpenEO: apply_dimension(dimension="t") -> array_interpolate_linear -> run_udf.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def fill_gaps(series: np.ndarray, sigma: float = 0.3) -> np.ndarray:
    """Fill NaN gaps along the last axis.

    * interior gaps: linear interpolation
    * leading/trailing gaps: hold the nearest valid value
    * optional Gaussian smoothing (``sigma`` in months; 0 disables)
    * rows with no valid value stay all-NaN
    """
    arr = np.atleast_2d(np.asarray(series, dtype=np.float32))
    empty = np.isnan(arr).all(axis=1)
    filled = (
        pd.DataFrame(arr.T)
        .interpolate(method="linear", axis=0, limit_direction="both")
        .to_numpy(dtype=np.float32, copy=True)
        .T
    )
    if sigma and sigma > 0:
        filled = gaussian_filter1d(np.nan_to_num(filled), sigma=sigma, axis=1, mode="nearest")
    filled[empty] = np.nan
    return filled.reshape(np.shape(series)) if np.ndim(series) == 1 else filled
