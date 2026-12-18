"""Shared helpers for the mps tests."""

import contextlib
import math
import warnings
from unittest import mock

import numpy as np

from gstools.mps import simulate as _simulate
from gstools.tools.geometric import generate_grid

CORE_MIN_PARALLEL_NODES = 512
"""GSTools-Core runs paths with fewer nodes serially (``MIN_PARALLEL_NODES``)."""
PARALLEL_SIDE = math.isqrt(CORE_MIN_PARALLEL_NODES - 1) + 1
"""Side of the smallest square grid that runs in parallel."""


def parallel_pos():
    """Axes of a 2D grid large enough to run in parallel."""
    return [np.arange(PARALLEL_SIDE, dtype=float)] * 2


@contextlib.contextmanager
def native_calls():
    """Record each Core engine call as ``(name, search)``."""
    calls = []

    def spy(name):
        native = getattr(_simulate, name)

        def call(**kwargs):
            calls.append((name, kwargs["search"]))
            return native(**kwargs)

        return call

    with contextlib.ExitStack() as stack:
        for name in ("_mps_simulate_gsc", "_mps_cleanup_pass_gsc"):
            stack.enter_context(mock.patch.object(_simulate, name, spy(name)))
        yield calls


def flat_pos(grid_shape):
    """Flat per-dimension coordinate arrays for a unit-spaced grid."""
    return generate_grid([np.arange(s, dtype=float) for s in grid_shape])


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
