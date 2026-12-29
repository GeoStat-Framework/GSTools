"""A no_data value of zero must only remove exact zeros."""

import numpy as np

import gstools as gs


def test_vario_estimate_keeps_small_values():
    pos = np.arange(4.0)
    field = np.array([0.0, 1.0, 3.0, 6.0]) * 1e-9
    _, gamma, counts = gs.vario_estimate(
        pos, field, [0.0, 1.5, 2.5], no_data=0.0, return_counts=True
    )
    np.testing.assert_array_equal(counts, [2, 1])
    np.testing.assert_allclose(gamma, [3.25e-18, 1.25e-17])


def test_vario_estimate_axis_keeps_small_values():
    field = np.array([0.0, 1.0, 3.0, 6.0]) * 1e-9
    gamma = gs.vario_estimate_axis(field, no_data=0.0)
    expected = gs.vario_estimate_axis(np.ma.array(field, mask=field == 0))
    np.testing.assert_allclose(gamma, expected)
