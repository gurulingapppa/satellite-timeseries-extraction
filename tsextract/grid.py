"""A UTM pixel grid shared by every scene read for one spatial chunk."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from affine import Affine
from pyproj import Transformer


@dataclass(frozen=True)
class Grid:
    crs: str
    transform: Affine
    width: int
    height: int

    @property
    def shape(self):
        return (self.height, self.width)


def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def grid_for_bounds(bounds, res: float = 10.0, pad_m: float = 30.0) -> Grid:
    """Snap a lon/lat bbox to a ``res``-metre UTM grid (padded by ``pad_m``)."""
    minx, miny, maxx, maxy = bounds
    epsg = utm_epsg((minx + maxx) / 2, (miny + maxy) / 2)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = tr.transform([minx, maxx, minx, maxx], [miny, miny, maxy, maxy])
    x0 = np.floor((min(xs) - pad_m) / res) * res
    y1 = np.ceil((max(ys) + pad_m) / res) * res
    x1 = np.ceil((max(xs) + pad_m) / res) * res
    y0 = np.floor((min(ys) - pad_m) / res) * res
    width, height = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    return Grid(f"EPSG:{epsg}", Affine(res, 0, x0, 0, -res, y1), width, height)
