"""Training-image scan order, reproducibility, and thread invariance."""

import unittest

import numpy as np
from mps_fixtures import native_threads

import gstools as gs


def _ti(shape=(40, 40), seed=0):
    rng = np.random.default_rng(seed)
    return gs.mps.TrainingImage(rng.integers(0, 3, shape), n_neighbors=12)


def _ds(scan_path):
    return gs.mps.DirectSampling(
        gs.mps.MPSModel(_ti(), scan_fraction=0.3, scan_path=scan_path)
    )


class TestScanOrder(unittest.TestCase):
    # --- validation ---
    def test_scan_path_rejects_invalid(self):
        with self.assertRaisesRegex(ValueError, "scan_path"):
            gs.mps.MPSModel(_ti(), scan_path="spiral")

    def test_scan_path_default_is_sequential(self):
        self.assertEqual(gs.mps.MPSModel(_ti()).scan_path, "sequential")

    # --- random scan runs and is valid ---
    def test_random_scan_runs(self):
        field = _ds("random")([np.arange(12, dtype=float)] * 2, seed=3)
        self.assertEqual(field.shape, (12, 12))
        self.assertTrue(np.all(np.isin(field, [0.0, 1.0, 2.0])))

    # --- random scan is deterministic for a fixed seed ---
    def test_random_scan_is_reproducible(self):
        pos = [np.arange(12, dtype=float)] * 2
        f1 = _ds("random")(pos, seed=7)
        f2 = _ds("random")(pos, seed=7)
        np.testing.assert_array_equal(f1, f2)

    # --- random scan differs from sequential (same seed) ---
    def test_random_scan_differs_from_sequential(self):
        pos = [np.arange(12, dtype=float)] * 2
        f_seq = _ds("sequential")(pos, seed=1)
        f_rand = _ds("random")(pos, seed=1)
        self.assertFalse(np.array_equal(f_seq, f_rand))

    def test_scan_serial_parallel_identical_above_cutoff(self):
        for scan_path in ["sequential", "random"]:
            with self.subTest(scan_path=scan_path):
                pos = [np.arange(24, dtype=float)] * 2  # 576 nodes
                ds = _ds(scan_path)
                with native_threads() as (used_threads, _):
                    serial = ds(pos, seed=5, num_threads=1)
                    parallel = ds(pos, seed=5, num_threads=4)
                np.testing.assert_array_equal(serial, parallel)
                self.assertEqual(used_threads, [1, 4])


if __name__ == "__main__":
    unittest.main()
