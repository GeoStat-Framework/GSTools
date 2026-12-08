"""Shared helpers for the mps tests."""

import contextlib
import warnings

import numpy as np

from gstools.mps.distance import compute_node_weights
from gstools.mps.training_image import TrainingImage
from gstools.tools.geometric import generate_grid


def flat_pos(grid_shape):
    """Flat per-dimension coordinate arrays for a unit-spaced grid."""
    return generate_grid([np.arange(s, dtype=float) for s in grid_shape])


def _distance(
    categorical,
    p,
    vp,
    distance_range,
    sim,
    events,
    weights,
    masked=False,
    penalty=None,
):
    """Exercise the production dispatch with a materialized candidate block."""
    return TrainingImage._dispatch_metric(
        None,
        categorical,
        p,
        vp,
        distance_range,
        sim,
        events,
        weights,
        masked,
        penalty,
    )


def variable_distance(var, sim, events, weights, distance_range):
    events = np.asarray(events)
    return _distance(
        var.categorical,
        var.p_norm,
        var.variation_p_norm,
        distance_range,
        sim,
        events,
        weights,
        np.isnan(events).any(),
        var.penalty_matrix,
    )


def adjust_value(var, center, sim, event):
    return TrainingImage(var).adjust_value(center, sim, event)


def vec_categorical_dist(sim, events, weights, has_nan=False):
    return _distance(True, None, None, None, sim, events, weights, has_nan)


def vec_categorical_penalty_dist(
    sim, events, weights, penalty_matrix, has_nan=False
):
    return _distance(
        True, None, None, None, sim, events, weights, has_nan, penalty_matrix
    )


def vec_l1_dist(sim, events, weights, d_max, has_nan=False):
    return _distance(False, 1, None, d_max, sim, events, weights, has_nan)


def vec_l2_dist(sim, events, weights, d_max, has_nan=False):
    return _distance(False, 2, None, d_max, sim, events, weights, has_nan)


def vec_lp_dist(sim, events, weights, d_max, p_norm, has_nan=False):
    return _distance(False, p_norm, None, d_max, sim, events, weights, has_nan)


def vec_variation_dist(sim, events, weights, d_max, p_norm=2, has_nan=False):
    return _distance(False, None, p_norm, d_max, sim, events, weights, has_nan)


def _var_dist(
    var,
    de_sim,
    row,
    cond_mask=None,
    cond_weight=1.0,
    lag_norms=None,
    d_max=None,
):
    """``variable_distance`` with node weights built the way the scan does."""
    w = compute_node_weights(
        len(de_sim), lag_norms, var.distance_power, cond_mask, cond_weight
    )
    return variable_distance(
        var, de_sim, row, w, var.d_max if d_max is None else d_max
    )


def uni_dist(ti, de_sim, de_ti, **kw):
    """Univariate data-event distance via the vectorized production path."""
    row = np.asarray(de_ti, dtype=float)[np.newaxis, :]
    return float(_var_dist(ti.variable(), de_sim, row, **kw)[0])


def mv_dist(ti, de_sim, de_ti, **kw):
    """Multivariate joint data-event distance via the vectorized path."""
    total = 0.0
    for v in ti.variables:
        row = np.asarray(de_ti[v.name], dtype=float)[np.newaxis, :]
        total += ti.weights[v.name] * float(
            _var_dist(v, de_sim[v.name], row, **kw)[0]
        )
    return total


@contextlib.contextmanager
def ignoring(*categories):
    """Silence library warnings of the given categories inside the block."""
    with warnings.catch_warnings():
        for category in categories:
            warnings.simplefilter("ignore", category)
        yield


def as_dict(ds, out):
    """Map a multivariate result tuple to ``{variable name: field}``."""
    return dict(zip((v.name for v in ds.ti.variables), out))
