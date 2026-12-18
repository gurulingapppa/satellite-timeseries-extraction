import numpy as np
from affine import Affine
from shapely.geometry import box

from tsextract.zonal import build_pixel_index, zonal_mean

T = Affine(10, 0, 0, 0, -10, 100)  # 10x10 grid of 10 m pixels


def test_pixel_index_counts():
    idx = build_pixel_index([box(0, 50, 50, 100), box(50, 0, 100, 50)], T, (10, 10))
    rows, cols, offsets, counts = idx
    assert counts.tolist() == [25, 25]
    assert offsets.tolist() == [0, 25]
    assert rows[:25].max() <= 4 and cols[25:].min() >= 5


def test_sub_pixel_polygon_falls_back_to_touched():
    idx = build_pixel_index([box(12, 82, 14, 84)], T, (10, 10))
    assert idx[3][0] == 1


def test_plain_and_robust_mean_against_numpy():
    rng = np.random.default_rng(1)
    stack = rng.normal(0.5, 0.05, (3, 10, 10)).astype(np.float32)
    stack[1, 0, 0] = 50.0  # outlier inside polygon 0
    stack[2, 1, 1] = np.nan
    idx = build_pixel_index([box(0, 50, 50, 100), box(50, 0, 100, 50)], T, (10, 10))
    plain = zonal_mean(stack, idx, robust=False)
    assert plain.shape == (2, 3)
    assert np.isclose(plain[0, 0], stack[0, :5, :5].mean(), atol=1e-5)
    assert np.isclose(plain[0, 2], np.nanmean(stack[2, :5, :5]), atol=1e-5)
    robust = zonal_mean(stack, idx, robust=True)
    assert abs(robust[0, 1] - 0.5) < 0.05 < abs(plain[0, 1] - 0.5)


def test_empty_polygon_and_2d_input():
    idx = build_pixel_index([box(500, 500, 600, 600)], T, (10, 10))
    out = zonal_mean(np.ones((10, 10)), idx)
    assert out.shape == (1,) and np.isnan(out[0])


def test_windowed_index_matches_full_grid_mask():
    from rasterio.features import geometry_mask
    from shapely.geometry import Polygon
    g = Polygon([(13, 97), (78, 71), (64, 18), (6, 33)])
    for touched in (False, True):
        r, c, _, n = build_pixel_index([g], T, (10, 10), all_touched=touched)
        full = geometry_mask([g], transform=T, out_shape=(10, 10), invert=True,
                             all_touched=touched)
        assert n[0] == full.sum()
        assert set(zip(r.tolist(), c.tolist())) == set(zip(*np.nonzero(full)))
