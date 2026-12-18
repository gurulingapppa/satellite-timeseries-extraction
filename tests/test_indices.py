import numpy as np

from tsextract import indices as ix


def test_ndvi_bsi_known_values():
    red, nir = np.array([0.1], np.float32), np.array([0.5], np.float32)
    assert np.isclose(ix.ndvi(nir, red)[0], 0.4 / 0.6)
    blue, swir = np.array([0.05]), np.array([0.3])
    expected = ((0.3 + 0.1) - (0.5 + 0.05)) / (0.3 + 0.1 + 0.5 + 0.05)
    assert np.isclose(ix.bsi(blue, red, nir, swir)[0], expected)


def test_ndvi_zero_denominator_is_nan():
    assert np.isnan(ix.ndvi(np.zeros(1), np.zeros(1))[0])


def test_processing_baseline_offset():
    assert ix.s2_offset("05.10") == 1000.0
    assert ix.s2_offset("04.00") == 1000.0
    assert ix.s2_offset("03.01") == 0.0
    assert ix.s2_offset(None) == 0.0
    refl = ix.to_reflectance(np.array([0, 1500, 11000], np.uint16), offset=1000.0)
    assert np.isnan(refl[0]) and np.isclose(refl[1], 0.05) and np.isclose(refl[2], 1.0)


def test_scl_mask():
    scl = np.array([0, 3, 4, 5, 8, 9, 10, 6])
    assert ix.scl_valid(scl).tolist() == [False, False, True, True, False, False, False, True]


def test_stored_scale():
    assert np.allclose(ix.to_stored_scale(np.array([-1.0, 0.0, 0.65])), [0, 100, 165])


def test_rvi_and_db():
    vv, vh = np.array([0.1, 0.0]), np.array([0.025, 0.0])
    r = ix.rvi(vv, vh)
    assert np.isclose(r[0], 4 * 0.025 / 0.125) and np.isnan(r[1])
    d = ix.to_db(np.array([1.0, 0.1, 0.0]))
    assert np.allclose(d[:2], [0.0, -10.0]) and np.isnan(d[2])


def test_lee_filter_smooths_speckle_and_keeps_nan():
    rng = np.random.default_rng(0)
    img = (0.1 * rng.gamma(4.0, 0.25, (64, 64))).astype(np.float32)
    img[0, 0] = np.nan
    out = ix.lee_filter(img, 3)
    assert np.isnan(out[0, 0])
    assert np.nanstd(out) < np.nanstd(img)
    assert abs(np.nanmean(out) - np.nanmean(img)) < 0.01
    flat = np.full((10, 10), 0.2, np.float32)
    assert np.allclose(ix.lee_filter(flat), 0.2)
