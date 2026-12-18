import numpy as np

from tsextract.cloudfill import fill_gaps


def test_interior_gap_is_linear_and_edges_held():
    x = np.array([[np.nan, 1.0, np.nan, 3.0, np.nan]])
    out = fill_gaps(x, sigma=0)
    assert np.allclose(out, [[1, 1, 2, 3, 3]])


def test_all_nan_row_stays_nan_and_other_rows_untouched():
    x = np.array([[np.nan] * 4, [1.0, 2.0, 3.0, 4.0]])
    out = fill_gaps(x, sigma=0)
    assert np.isnan(out[0]).all()
    assert np.allclose(out[1], [1, 2, 3, 4])


def test_smoothing_reduces_spike_and_preserves_constant():
    x = np.array([[0, 0, 10, 0, 0.0], [5, 5, 5, 5, 5.0]])
    out = fill_gaps(x, sigma=1.0)
    assert out[0, 2] < 10 and out[0].sum() > 9.9
    assert np.allclose(out[1], 5)


def test_1d_input_and_output_writable():
    out = fill_gaps(np.array([1.0, np.nan, 3.0]), sigma=0)
    assert out.shape == (3,) and np.allclose(out, [1, 2, 3])
    out[0] = 9  # must not be a read-only view (pandas 3 copy-on-write)
