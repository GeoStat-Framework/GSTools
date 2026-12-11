"""Direct Sampling through the GSTools-Core engine."""

import inspect
import textwrap
import unittest
from unittest import mock

import numpy as np
from mps_fixtures import native_calls

from gstools.mps import DirectSampling, MPSModel, TrainingImage
from gstools.mps import simulate as _simulate
from gstools.mps.training_image import Variable


def _positions(shape):
    return [np.arange(float(n)) for n in shape]


def _training_data(shape=(32, 32)):
    coords = np.indices(shape)
    return ((coords[0] // 4 + coords[1] // 5) % 3).astype(float)


class TestRustBackend(unittest.TestCase):
    def test_complete_engine_is_reproducible_for_each_metric(self):
        for categorical, distance in [
            (True, "l1"),
            (False, "l1"),
            (False, "l2"),
            (False, "l3"),
            (False, "variation"),
            (False, "variation1.5"),
        ]:
            with self.subTest(categorical=categorical, distance=distance):
                data = (
                    _training_data()
                    if categorical
                    else np.sin(np.indices((32, 32))[0] / 5)
                )
                ti = TrainingImage(
                    data,
                    categorical=categorical,
                    distance=distance,
                    n_neighbors=8,
                )
                model = MPSModel(ti, scan_fraction=0.3, threshold=None)

                def run():
                    ds = DirectSampling(model, seed=42)
                    return ds(_positions((10, 10)), num_threads=1, store=False)

                first = run()
                np.testing.assert_array_equal(first, run())
                self.assertTrue(np.isfinite(first).all())

    def test_multivariate_masked_training_image_preserves_partial_conditions(
        self,
    ):
        clean = _training_data()
        masked = clean.copy()
        masked[8:12, 9:14] = np.nan
        with self.assertWarnsRegex(UserWarning, "contains NaN"):
            ti = TrainingImage(
                [
                    Variable("clean", clean, categorical=True, n_neighbors=8),
                    Variable(
                        "masked", masked, categorical=True, n_neighbors=8
                    ),
                ]
            )
        model = MPSModel(ti, scan_fraction=0.3)

        ds = DirectSampling(model, seed=42)
        ds.set_condition(
            [[1.0, 4.0], [2.0, 5.0]],
            {"clean": [1.0, np.nan], "masked": [np.nan, 2.0]},
        )
        clean_field, masked_field = ds(_positions((10, 10)), store=False)
        self.assertTrue(np.isfinite(clean_field).all())
        self.assertTrue(np.isfinite(masked_field).all())
        self.assertEqual(clean_field[1, 2], 1.0)
        self.assertEqual(masked_field[4, 5], 2.0)

    def test_nonstationary_explicit_path_uses_complete_engine(self):
        ti = TrainingImage(_training_data(), categorical=True, n_neighbors=8)
        ds = DirectSampling(
            MPSModel(
                ti, scan_fraction=0.3, rotation=np.pi / 6, scale=[1.0, 0.8]
            ),
            seed=42,
        )
        shape = (9, 9)
        path = np.argwhere(np.ones(shape, dtype=bool))[::-1]
        with native_calls() as calls:
            result = ds(_positions(shape), path=path, store=False)
        # One DirectSampling call is one complete Core pass.
        self.assertEqual(len(calls), 1)
        self.assertTrue(np.isfinite(result).all())

    def test_progress_callback_is_not_in_api(self):
        self.assertNotIn(
            "progress", inspect.signature(DirectSampling.__call__).parameters
        )
        self.assertNotIn(
            "progress", inspect.signature(_simulate.ds_simulate).parameters
        )

    def test_core_reports_used_threads(self):
        ti = TrainingImage(_training_data(), categorical=True)
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.3), seed=42)
        with native_calls() as calls:
            result = ds(_positions((24, 24)), num_threads=4, store=False)
        self.assertTrue(np.isfinite(result).all())
        ((_, search, diagnostics),) = calls
        self.assertEqual(search["num_threads"], 4)
        self.assertTrue(1 <= diagnostics[3] <= 4)

    def test_thread_setting_reaches_core_unchanged(self):
        from gstools import config
        from gstools.mps import PostProcessing

        ti = TrainingImage(_training_data(), categorical=True)
        model = MPSModel(
            ti, scan_fraction=0.3, post_processing=PostProcessing(2)
        )
        ds = DirectSampling(model)
        positions = _positions((12, 12))
        expected = ds(positions, seed=3, num_threads=1, store=False)
        for config_threads, call_threads, native in [
            (None, None, None),
            (3, None, 3),
            (3, 2, 2),
            (None, 0, 0),
        ]:
            with mock.patch.object(
                config, "NUM_THREADS", config_threads
            ), native_calls() as calls:
                field = ds(
                    positions, seed=3, num_threads=call_threads, store=False
                )
            np.testing.assert_array_equal(field, expected)
            # The main pass and every cleanup pass use the same setting.
            names = [name for name, _, _ in calls]
            self.assertEqual(names.count("_mps_cleanup_pass_gsc"), 2)
            self.assertEqual(
                {search["num_threads"] for _, search, _ in calls}, {native}
            )
        with mock.patch.object(config, "NUM_THREADS", 2.5):
            with self.assertRaisesRegex(ValueError, "NUM_THREADS"):
                ds(positions, seed=3, store=False)

    def test_default_threads_follow_rayon_environment(self):
        import os
        import subprocess
        import sys

        script = """
        import numpy as np
        from gstools.mps import DirectSampling, MPSModel, TrainingImage
        from gstools.mps import simulate

        coords = np.indices((32, 32))
        ti = TrainingImage(((coords[0] // 4 + coords[1] // 5) % 3).astype(float),
                           categorical=True)
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.3))
        pos = [np.arange(24.0), np.arange(24.0)]
        native = simulate._mps_simulate_gsc
        seen = []

        def spy(**kwargs):
            result = native(**kwargs)
            seen.append((kwargs["search"]["num_threads"], result[3]))
            return result

        simulate._mps_simulate_gsc = spy
        default = ds(pos, seed=9, store=False)
        assert seen == [(None, 2)], seen
        for threads in (1, 2):
            np.testing.assert_array_equal(default, ds(pos, seed=9, num_threads=threads,
                                                      store=False))
        """
        env = dict(os.environ, RAYON_NUM_THREADS="2")
        subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            check=True,
            env=env,
        )


if __name__ == "__main__":
    unittest.main()
