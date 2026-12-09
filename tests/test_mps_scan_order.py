"""Training-image scan order, reproducibility, and thread invariance."""

import numpy as np
import pytest

import gstools as gs


def _ti(shape=(40, 40), seed=0):
    rng = np.random.default_rng(seed)
    return gs.mps.TrainingImage(rng.integers(0, 3, shape), n_neighbors=12)


def _ds(scan_path):
    return gs.mps.DirectSampling(
        gs.mps.MPSModel(_ti(), scan_fraction=0.3, scan_path=scan_path)
    )


# --- validation ---
def test_scan_path_rejects_invalid():
    with pytest.raises(ValueError, match="scan_path"):
        gs.mps.MPSModel(_ti(), scan_path="spiral")


def test_scan_path_default_is_sequential():
    assert gs.mps.MPSModel(_ti()).scan_path == "sequential"


# --- random scan runs and is valid ---
def test_random_scan_runs():
    field = _ds("random")([np.arange(12, dtype=float)] * 2, seed=3)
    assert field.shape == (12, 12)
    assert np.all(np.isin(field, [0.0, 1.0, 2.0]))


# --- random scan is deterministic for a fixed seed ---
def test_random_scan_is_reproducible():
    pos = [np.arange(12, dtype=float)] * 2
    f1 = _ds("random")(pos, seed=7)
    f2 = _ds("random")(pos, seed=7)
    np.testing.assert_array_equal(f1, f2)


# --- random scan differs from sequential (same seed) ---
def test_random_scan_differs_from_sequential():
    pos = [np.arange(12, dtype=float)] * 2
    f_seq = _ds("sequential")(pos, seed=1)
    f_rand = _ds("random")(pos, seed=1)
    assert not np.array_equal(f_seq, f_rand)


@pytest.mark.parametrize("scan_path", ["sequential", "random"])
def test_scan_serial_parallel_identical_above_cutoff(scan_path, monkeypatch):
    from gstools.mps import simulate

    used_threads = []
    monkeypatch.setattr(
        simulate,
        "_MPS_RUST_ENGINE_STATS_HOOK",
        lambda stats: used_threads.append(stats["used_threads"]),
    )
    pos = [np.arange(24, dtype=float)] * 2  # 576 nodes
    ds = _ds(scan_path)
    serial = ds(pos, seed=5, num_threads=1)
    parallel = ds(pos, seed=5, num_threads=4)
    np.testing.assert_array_equal(serial, parallel)
    assert used_threads == [1, 4]
