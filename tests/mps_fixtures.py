"""Shared helpers for the mps tests."""

import contextlib
import warnings
from unittest import mock

import numpy as np

from gstools.mps import simulate as _simulate
from gstools.tools.geometric import generate_grid


@contextlib.contextmanager
def native_threads():
    """Record the worker count Core reports for main and cleanup passes."""
    main, cleanup = [], []
    run, clean = _simulate._mps_simulate_gsc, _simulate._mps_cleanup_pass_gsc

    def run_spy(**kwargs):
        result = run(**kwargs)
        main.append(result[3])
        return result

    def clean_spy(**kwargs):
        result = clean(**kwargs)
        cleanup.append(result[2])
        return result

    with mock.patch.object(
        _simulate, "_mps_simulate_gsc", run_spy
    ), mock.patch.object(_simulate, "_mps_cleanup_pass_gsc", clean_spy):
        yield main, cleanup


@contextlib.contextmanager
def native_calls():
    """Record each Core engine call as ``(name, search, diagnostics)``."""
    calls = []

    def spy(name):
        native = getattr(_simulate, name)

        def call(**kwargs):
            result = native(**kwargs)
            calls.append((name, kwargs["search"], result))
            return result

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
