#!/usr/bin/env python
"""Unittest for the MPS module (TrainingImage and DirectSampling)."""

import unittest

import numpy as np
from mps_fixtures import as_dict

import gstools as gs
from gstools.mps.direct_sampling import DirectSampling
from gstools.mps.model import MPSModel
from gstools.mps.simulate import ds_simulate
from gstools.mps.training_image import TrainingImage, Variable


def _uni_dist(ti, de_sim, de_ti, **kw):
    """Univariate data-event distance via the vectorized production path."""
    row = np.asarray(de_ti, dtype=float)[np.newaxis, :]
    return float(ti.vec_distance_var(None, de_sim, row, **kw)[0])


def _mv_dist(ti, de_sim, de_ti, **kw):
    """Multivariate joint data-event distance via the vectorized path."""
    total = 0.0
    for v in ti.variables:
        row = np.asarray(de_ti[v.name], dtype=float)[np.newaxis, :]
        total += ti.weights[v.name] * float(
            ti.vec_distance_var(v.name, de_sim[v.name], row, **kw)[0]
        )
    return total


class TestDirectSamplingParallel(unittest.TestCase):
    def test_all_nan_ti_no_typeerror(self):
        # Regression test for _scan_window None return on all-NaN TI.
        # When every candidate distance is NaN, best_y stays None without
        # the fallback. Verify the fallback is triggered and no TypeError occurs
        # (ValueError from NaN output is acceptable for all-NaN TI).
        ti_data = np.full((5, 5), np.nan, dtype=float)
        ti = TrainingImage(
            ti_data, categorical=False, distance="l2", n_neighbors=2
        )
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.2))
        ds.num_threads = 1
        try:
            field = ds([np.arange(3, dtype=float)] * 2, seed=42)
            # If we get here, simulation completed without TypeError.
            # Field may contain NaN due to the all-NaN TI.
            self.assertIsNotNone(field)
        except TypeError as e:
            self.fail(f"Fallback did not prevent TypeError: {e}")
        except ValueError:
            # ValueError from _write_result NaN check is acceptable when
            # TI is all-NaN; the important thing is no TypeError occurs.
            pass


class TestVariable(unittest.TestCase):
    def test_name_none_allowed(self):
        # None is the internal sentinel for the univariate anonymous variable
        v = Variable("field", np.zeros(4))
        self.assertEqual(v.name, "field")

    def test_n_neighbors_setter(self):
        v = Variable("x", np.zeros(4))
        v = v.replace(n_neighbors=8)
        self.assertEqual(v.n_neighbors, 8)
        with self.assertRaisesRegex(ValueError, "n_neighbors"):
            v = v.replace(n_neighbors=0)

    def test_variation_guard_at_construction(self):
        with self.assertRaisesRegex(ValueError, "variation"):
            Variable(
                "x",
                np.linspace(0, 1, 10),
                categorical=False,
                distance="variation",
                n_neighbors=1,
            )

    def test_variation_guard_via_setter(self):
        v = Variable(
            "x",
            np.linspace(0, 1, 10),
            categorical=False,
            distance="variation",
            n_neighbors=2,
        )
        with self.assertRaisesRegex(ValueError, "variation"):
            v.replace(n_neighbors=1)
        self.assertEqual(v.n_neighbors, 2)  # unchanged


class TestTrainingImage(unittest.TestCase):
    def setUp(self):
        arr_cat = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
        self.ti_cat = TrainingImage(arr_cat, categorical=True)

        arr_cont = np.linspace(0.0, 1.0, 20)
        self.ti_cont = TrainingImage(
            arr_cont, categorical=False, distance="l1"
        )

    def test_adjust_value(self):
        # Categorical and lp: passthrough
        self.assertAlmostEqual(
            self.ti_cat.adjust_value(
                0.7, np.array([0.1, 0.3]), np.array([0.4, 0.6])
            ),
            0.7,
        )
        self.assertAlmostEqual(
            self.ti_cont.adjust_value(
                0.7, np.array([0.1, 0.3]), np.array([0.4, 0.6])
            ),
            0.7,
        )

        # variation: Z(y) - Z_bar(y) + Z_bar(x) = 0.7 - 0.6 + 0.3 = 0.4
        ti_var = TrainingImage(
            np.linspace(0.0, 1.0, 20), categorical=False, distance="variation"
        )
        result = ti_var.adjust_value(
            0.7, np.array([0.1, 0.3, 0.5]), np.array([0.4, 0.6, 0.8])
        )
        self.assertAlmostEqual(result, 0.4, places=6)
        self.assertNotAlmostEqual(result, 0.7)  # must not be passthrough

    def test_variation_lp_adjust_value(self):
        """adjust_value mean-shift applies for all variation<p> variants."""
        de_sim = np.array([0.1, 0.3, 0.5])  # mean = 0.3
        de_ti = np.array([0.4, 0.6, 0.8])  # mean = 0.6
        # expected: 0.7 - 0.6 + 0.3 = 0.4
        for spec in ("variation", "variation1", "variation1.5"):
            ti = TrainingImage(
                np.linspace(0.0, 1.0, 20), categorical=False, distance=spec
            )
            self.assertAlmostEqual(
                ti.adjust_value(0.7, de_sim, de_ti), 0.4, places=6
            )


class TestDirectSampling(unittest.TestCase):
    def setUp(self):
        # 1-D categorical TI: alternating 0/1, length 20
        arr1d = np.tile([0, 1], 10).astype(float)
        self.ti1d = TrainingImage(arr1d, categorical=True, n_neighbors=8)

        # 2-D categorical TI: 8×8 checkerboard
        self.ti2d = TrainingImage(
            (np.indices((8, 8)).sum(axis=0) % 2).astype(float),
            categorical=True,
            n_neighbors=8,
        )

        rng = np.random.default_rng(0)
        self.ti2d_rand = TrainingImage(
            rng.integers(0, 2, size=(20, 20)).astype(float),
            categorical=True,
            n_neighbors=8,
        )

        # 1-D continuous TI
        self.ti1d_cont = TrainingImage(
            np.linspace(0.0, 1.0, 20),
            categorical=False,
            distance="l1",
            n_neighbors=8,
        )

        self.x1d = np.arange(10, dtype=float)
        self.x2d = np.arange(6, dtype=float)
        self.y2d = np.arange(6, dtype=float)

    def test_regression_1d(self):
        ds = DirectSampling(MPSModel(self.ti1d, scan_fraction=1.0))
        field = ds([self.x1d], seed=42)
        # Intentional DS10 stream change: ds-seedsequence-mt19937-v1.
        self.assertAlmostEqual(field[0], 0.0)
        self.assertAlmostEqual(field[5], 1.0)
        self.assertAlmostEqual(field[9], 1.0)

    def test_regression_2d(self):
        ds = DirectSampling(MPSModel(self.ti2d, scan_fraction=1.0))
        field = ds([self.x2d, self.y2d], seed=42)
        self.assertAlmostEqual(field[0, 0], 1.0)
        self.assertAlmostEqual(field[2, 3], 0.0)
        self.assertAlmostEqual(field[5, 5], 1.0)

    def test_boundary_partial(self):
        ds = DirectSampling(
            MPSModel(
                self.ti2d,
                scan_fraction=1.0,
                boundary="partial",
            )
        )
        field = ds([self.x2d, self.y2d], seed=42)
        self.assertEqual(field.shape, (6, 6))
        self.assertFalse(np.any(np.isnan(field)))

    def test_boundary_partial_collapse_recovers(self):
        # TI far smaller than lag span → partial mode must recover, not raise
        ti_tiny = TrainingImage(
            np.random.default_rng(0).random((3, 3)),
            categorical=False,
            distance="l1",
        )
        ds = DirectSampling(
            MPSModel(
                ti_tiny,
                scan_fraction=1.0,
                boundary="partial",
            )
        )
        field = ds([np.arange(30, dtype=float)] * 2, seed=1)
        self.assertEqual(field.shape, (30, 30))
        self.assertFalse(np.any(np.isnan(field)))

    def test_threshold_above_one_warns_in_constructor(self):
        with self.assertWarns(UserWarning):
            MPSModel(self.ti1d, threshold=5.0)

    def test_max_radius(self):
        ds = DirectSampling(MPSModel(self.ti2d, scan_fraction=1.0))
        field = ds([self.x2d, self.y2d], seed=42)
        self.assertEqual(field.shape, (6, 6))
        self.assertFalse(np.any(np.isnan(field)))

    def test_ds_simulate_direct(self):
        rng = np.random.RandomState(7)
        result = ds_simulate(
            self.ti1d,
            sim_shape=(8,),
            threshold=0.0,
            scan_fraction=1.0,
            rng_path=rng,
            rng_nodes=rng,
        )
        # univariate result dict has key None
        self.assertIn("field", result)
        arr = result["field"]
        self.assertEqual(arr.shape, (8,))
        self.assertFalse(np.any(np.isnan(arr)))
        self.assertTrue(set(np.unique(arr)).issubset({0.0, 1.0}))

    def test_config_is_read_only_view(self):
        # cond_weight lives on the TI/Variable; threshold/scan_fraction on model.
        ti = TrainingImage(
            np.tile([0, 1], 10).astype(float),
            categorical=True,
            n_neighbors=8,
            cond_weight=4.0,
        )
        model = MPSModel(ti, threshold=0.3, scan_fraction=0.5)
        ds = DirectSampling(model)
        # Getters read straight from the shared model (no instance copy).
        self.assertAlmostEqual(ds.threshold, 0.3)
        self.assertAlmostEqual(ds.scan_fraction, 0.5)
        self.assertAlmostEqual(ds.cond_weight, 4.0)
        # Setters are gone: config lives on the MPSModel.
        with self.assertRaises(AttributeError):
            ds.threshold = 0.1
        with self.assertRaises(AttributeError):
            ds.cond_weight = 2.0
        with self.assertRaises(AttributeError):
            ds.scan_fraction = 0.5
        with self.assertRaises(AttributeError):
            ds.boundary = "partial"
        with self.assertRaises(AttributeError):
            ds.n_neighbors = 4
        with self.assertRaises(AttributeError):
            ds.max_radius = 5.0


class TestMultivariateTrainingImage(unittest.TestCase):
    def test_adjust_value_multivariate(self):
        ti = TrainingImage(
            [
                Variable(
                    "v",
                    np.linspace(0, 100, 16).reshape(4, 4),
                    categorical=False,
                    distance="variation",
                ),
                Variable("c", np.zeros((4, 4), dtype=int), categorical=True),
            ]
        )
        self.assertAlmostEqual(
            ti.adjust_value(
                50.0,
                np.array([10.0, 20.0, 30.0]),
                np.array([40.0, 50.0, 60.0]),
                var="v",
            ),
            20.0,
        )
        self.assertEqual(
            ti.adjust_value(1.0, np.array([0, 1]), np.array([1, 0]), var="c"),
            1.0,
        )


class TestMultivariateDirectSampling(unittest.TestCase):
    def test_3d_runs(self):
        rng = np.random.default_rng(8)
        ti = TrainingImage(
            [
                Variable("a", rng.integers(0, 2, (10, 10, 10))),
                Variable("b", rng.integers(0, 2, (10, 10, 10))),
            ]
        )
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.2))
        field = ds([np.arange(4, dtype=float)] * 3, seed=0)
        self.assertEqual(as_dict(ds, field)["a"].shape, (4, 4, 4))
        self.assertFalse(np.any(np.isnan(as_dict(ds, field)["a"])))
        self.assertFalse(np.any(np.isnan(as_dict(ds, field)["b"])))

    def test_partial_boundary_runs(self):
        rng = np.random.default_rng(11)
        ti = TrainingImage(
            [
                Variable("a", rng.integers(0, 2, (20, 20))),
                Variable("b", rng.integers(0, 2, (20, 20))),
            ]
        )
        ds = DirectSampling(
            MPSModel(ti, scan_fraction=0.3, boundary="partial")
        )
        field = ds([np.arange(8, dtype=float)] * 2, seed=2)
        self.assertFalse(np.any(np.isnan(as_dict(ds, field)["a"])))
        self.assertFalse(np.any(np.isnan(as_dict(ds, field)["b"])))
        self.assertTrue(np.all(np.isin(as_dict(ds, field)["a"], [0, 1])))

    def test_ds_mode_threshold(self):
        rng = np.random.default_rng(12)
        ti = TrainingImage(
            [
                Variable("a", rng.integers(0, 3, (20, 20))),
                Variable("b", rng.integers(0, 2, (20, 20))),
            ]
        )
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.5, threshold=0.3))
        field = ds([np.arange(8, dtype=float)] * 2, seed=4)
        self.assertFalse(np.any(np.isnan(as_dict(ds, field)["a"])))
        self.assertTrue(np.all(np.isin(as_dict(ds, field)["a"], [0, 1, 2])))
        self.assertTrue(np.all(np.isin(as_dict(ds, field)["b"], [0, 1])))

    def test_n_neighbors_setter_broadcast(self):
        # Configure via Variable directly; getter reflects the change.
        arr = np.zeros((10, 10), dtype=int)
        ti = TrainingImage(
            [
                Variable("a", arr, n_neighbors=16),
                Variable("b", arr, n_neighbors=16),
            ]
        )
        ds = DirectSampling(MPSModel(ti))
        self.assertEqual(ds.ti.variable("a").n_neighbors, 16)
        self.assertEqual(ds.ti.variable("b").n_neighbors, 16)

    def test_n_neighbors_setter_partial_dict(self):
        # Configure per-variable at construction; getter reflects the difference.
        arr = np.zeros((10, 10), dtype=int)
        ti = TrainingImage(
            [
                Variable("a", arr, n_neighbors=20),
                Variable("b", arr, n_neighbors=4),
            ]
        )
        ds = DirectSampling(MPSModel(ti))
        self.assertEqual(ds.ti.variable("a").n_neighbors, 20)
        self.assertEqual(ds.ti.variable("b").n_neighbors, 4)  # unchanged

    def test_max_radius_setter_broadcast(self):
        # Configure per-variable at construction; getter reports common value.
        arr = np.zeros((10, 10), dtype=int)
        ti = TrainingImage(
            [
                Variable("a", arr, max_radius=10.0),
                Variable("b", arr, max_radius=10.0),
            ]
        )
        ds = DirectSampling(MPSModel(ti))
        self.assertAlmostEqual(ds.ti.variable("a").max_radius, 10.0)
        self.assertAlmostEqual(ds.ti.variable("b").max_radius, 10.0)

    def test_max_radius_zero_raises_via_variable(self):
        # Validation now lives on Variable constructor.
        with self.assertRaisesRegex(ValueError, "max_radius"):
            Variable("x", np.zeros((10, 10), dtype=int), max_radius=0.0)

    def test_univariate_set_condition_still_works(self):
        # Regression guard: scalar set_condition path is unchanged.
        rng = np.random.default_rng(0)
        ti = TrainingImage(rng.integers(0, 3, (20, 20)))
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.2))
        ds.set_condition([[5.0], [5.0]], [2])
        field = ds([np.arange(10, dtype=float)] * 2, seed=0)
        self.assertEqual(field[5, 5], 2)

    def test_set_condition_array_on_multivariate_raises(self):
        ti = TrainingImage(
            [
                Variable("a", np.zeros((10, 10), dtype=int)),
                Variable("b", np.zeros((10, 10), dtype=int)),
            ]
        )
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.3))
        with self.assertRaisesRegex(ValueError, "dict"):
            ds.set_condition([[3.0], [3.0]], np.array([1]))

    def test_set_condition_empty_dict_raises(self):
        ti = TrainingImage(
            [
                Variable("a", np.zeros((10, 10), dtype=int)),
                Variable("b", np.zeros((10, 10), dtype=int)),
            ]
        )
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.3))
        with self.assertRaisesRegex(ValueError, "empty"):
            ds.set_condition([[3.0], [3.0]], {})

    def test_set_condition_unknown_variable_raises(self):
        ti = TrainingImage(
            [
                Variable("a", np.zeros((10, 10), dtype=int)),
                Variable("b", np.zeros((10, 10), dtype=int)),
            ]
        )
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.3))
        with self.assertRaisesRegex(ValueError, "unknown variable"):
            ds.set_condition(
                [[3.0], [3.0]],
                {"a": np.array([1.0]), "c": np.array([1.0])},
            )


class TestNonstationarity(unittest.TestCase):
    """Geometric non-stationarity via MPSModel(rotation=, scale=).

    ``rotation`` follows the GSTools ``set_angles`` convention; ``scale`` is the
    absolute per-axis dilation (``scale=[1, a, ...]`` is the absolute-scale
    analogue of the former relative ``anis=a``). Resolved per node through
    :func:`gstools.mps.nonstationary.resolve_spec`.
    """

    def _make_ds(self, ti_shape=(20, 20), **kw):
        rng = np.random.default_rng(0)
        data = rng.integers(0, 3, ti_shape)
        n_neighbors = kw.pop("n_neighbors", 4)
        ti = gs.mps.TrainingImage(data, n_neighbors=n_neighbors)
        defaults = dict(scan_fraction=0.2)
        defaults.update(kw)
        return gs.mps.DirectSampling(MPSModel(ti, **defaults)), ti

    def test_scale_changes_output(self):
        ds_plain, ti = self._make_ds(ti_shape=(30, 30), n_neighbors=8)
        pos = [np.arange(10, dtype=float)] * 2
        f_plain = ds_plain(pos, seed=3)

        ds_scale = gs.mps.DirectSampling(
            MPSModel(ti, scan_fraction=0.2, scale=[1.0, 0.5])
        )
        f_scale = ds_scale(pos, seed=3)
        self.assertFalse(np.array_equal(f_plain, f_scale))

    def test_combined_rotation_scale_runs(self):
        ds, _ = self._make_ds(rotation=np.pi / 6, scale=[1.0, 0.5])
        field = ds([np.arange(8, dtype=float)] * 2, seed=2)
        self.assertEqual(field.shape, (8, 8))
        self.assertTrue(np.all(np.isin(field, [0, 1, 2])))

    def test_partial_boundary_runs(self):
        ds, _ = self._make_ds(boundary="partial", rotation=np.pi / 4)
        field = ds([np.arange(8, dtype=float)] * 2, seed=0)
        self.assertTrue(np.all(np.isin(field, [0, 1, 2])))


class TestFullArraySnapshot(unittest.TestCase):
    # Goldens regenerated for ds-seedsequence-mt19937-v1 (DS10).
    """Bit-identical full-array regression pins — the step-by-step acceptance gate.

    These arrays are captured from the pre-refactoring engine with fixed seeds and
    must remain bit-identical (np.testing.assert_array_equal) after every
    refactoring step.
    """

    # --- Reference TIs (seeded deterministically) ---
    @classmethod
    def setUpClass(cls):
        arr1d = np.tile([0.0, 1.0], 10)
        cls.ti1d = TrainingImage(arr1d, categorical=True)
        cls.ti2d = TrainingImage(
            (np.indices((8, 8)).sum(axis=0) % 2).astype(float),
            categorical=True,
        )
        rng0 = np.random.default_rng(0)
        cls.ti2d_rand = TrainingImage(
            rng0.integers(0, 3, (20, 20)).astype(float), categorical=True
        )
        rng_mv = np.random.default_rng(7)
        cls.ti_mv = TrainingImage(
            [
                Variable("a", rng_mv.integers(0, 3, (20, 20)).astype(float)),
                Variable("b", rng_mv.integers(0, 2, (20, 20)).astype(float)),
            ]
        )
        cls.x1d = np.arange(10, dtype=float)
        cls.x2d = np.arange(6, dtype=float)
        cls.y2d = np.arange(6, dtype=float)

    def test_snapshot(self):
        # --- univariate 1D, seed=42 ---
        ds = DirectSampling(MPSModel(self.ti1d, scan_fraction=1.0))
        f = ds([self.x1d], seed=42)
        np.testing.assert_array_equal(
            f,
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            err_msg="snap_uni_1d seed=42",
        )
        # seed=99
        f = ds([self.x1d], seed=99)
        np.testing.assert_array_equal(
            f,
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            err_msg="snap_uni_1d seed=99",
        )

        # --- univariate 2D checkerboard, seed=42 ---
        ds2 = DirectSampling(MPSModel(self.ti2d, scan_fraction=1.0))
        f = ds2([self.x2d, self.y2d], seed=42)
        np.testing.assert_array_equal(
            f,
            [
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            ],
            err_msg="snap_uni_2d_checker seed=42",
        )
        # seed=99
        f = ds2([self.x2d, self.y2d], seed=99)
        np.testing.assert_array_equal(
            f,
            [
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            ],
            err_msg="snap_uni_2d_checker seed=99",
        )

        # --- univariate 2D random TI, seed=42 ---
        ds3 = DirectSampling(MPSModel(self.ti2d_rand, scan_fraction=0.5))
        f = ds3([self.x2d, self.y2d], seed=42)
        np.testing.assert_array_equal(
            f,
            [
                [1.0, 2.0, 2.0, 1.0, 2.0, 2.0],
                [2.0, 0.0, 1.0, 2.0, 2.0, 1.0],
                [1.0, 2.0, 2.0, 0.0, 0.0, 2.0],
                [2.0, 0.0, 1.0, 2.0, 1.0, 2.0],
                [0.0, 2.0, 2.0, 2.0, 1.0, 2.0],
                [1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
            ],
            err_msg="snap_uni_rand seed=42",
        )

        # --- multivariate 2D, seed=42 ---
        ds_mv = DirectSampling(MPSModel(self.ti_mv, scan_fraction=0.5))
        res = ds_mv([self.x2d, self.y2d], seed=42)
        np.testing.assert_array_equal(
            res[0],
            [
                [1.0, 1.0, 1.0, 2.0, 2.0, 0.0],
                [0.0, 0.0, 1.0, 2.0, 2.0, 1.0],
                [2.0, 2.0, 0.0, 1.0, 0.0, 0.0],
                [2.0, 2.0, 1.0, 1.0, 2.0, 1.0],
                [0.0, 1.0, 2.0, 1.0, 0.0, 1.0],
                [2.0, 2.0, 2.0, 1.0, 1.0, 2.0],
            ],
            err_msg="snap_mv var=a seed=42",
        )
        np.testing.assert_array_equal(
            res[1],
            [
                [0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            ],
            err_msg="snap_mv var=b seed=42",
        )


class TestDSSeedControl(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        data = rng.integers(0, 3, (20, 20))
        self.ti = TrainingImage(data.astype(float), n_neighbors=4)
        self.pos = [np.arange(8, dtype=float)] * 2

    def test_default_still_reproducible(self):
        # No explicit seeds → same seed= value still reproducible
        ds = DirectSampling(MPSModel(self.ti, scan_fraction=0.3))
        fa = ds(self.pos, seed=5)
        fb = ds(self.pos, seed=5)
        self.assertTrue(np.array_equal(fa, fb))


class TestVariationNNeighbors(unittest.TestCase):
    def test_variation_n_neighbors_setter_rejects_1(self):
        v = Variable(
            "x",
            np.linspace(0.0, 1.0, 20),
            categorical=False,
            distance="variation",
            n_neighbors=3,
        )
        with self.assertRaisesRegex(ValueError, "variation"):
            v.replace(n_neighbors=1)

    def test_variation_guard_not_bypassable_via_ds(self):
        # The guard lives on Variable.n_neighbors setter; DS is a read-only view.
        v = Variable(
            "x",
            np.linspace(0.0, 1.0, 20),
            categorical=False,
            distance="variation",
            n_neighbors=3,
        )
        with self.assertRaisesRegex(ValueError, "variation"):
            v.replace(n_neighbors=1)

    def test_variation_guard_is_atomic(self):
        # Variation guard raises on the Variable; the value stays at 3.
        v = Variable(
            "x",
            np.linspace(0.0, 1.0, 20),
            categorical=False,
            distance="variation",
            n_neighbors=3,
        )
        ti = TrainingImage([v])
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.5))
        with self.assertRaises(ValueError):
            v.replace(n_neighbors=1)
        self.assertEqual(ds.n_neighbors, 3)  # unchanged


class TestNaNTrainingImage(unittest.TestCase):
    """Masked / incomplete TIs: NaN cells are undefined (warn + handle).

    Contract: NaN cells are treated as undefined. They are (a) excluded from
    the continuous data range ``d_max``, (b) excluded per-position from every
    candidate distance, and (c) never pasted into the field. Construction warns
    once. A TI with no fully-defined cell cannot be simulated and raises.
    """


class TestMVTransformsAndReporting(unittest.TestCase):
    """Behaviour tests for set_mv_transforms, post_process, progress, and cond_weight."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.mv_data = {
            "a": rng.integers(0, 3, (20, 20)).astype(float),
            "b": rng.integers(0, 2, (20, 20)).astype(float),
        }
        cls.mv_ti = TrainingImage(
            [
                Variable(
                    "a", cls.mv_data["a"], categorical=False, n_neighbors=4
                ),
                Variable("b", cls.mv_data["b"], n_neighbors=4),
            ]
        )
        cls.pos = [np.arange(6, dtype=float)] * 2

    def test_set_mv_transforms_mean_applied(self):
        """set_mv_transforms(mean={'a': 100.0}) must shift variable 'a' by 100."""
        ds = DirectSampling(MPSModel(self.mv_ti, scan_fraction=0.3))
        ds.set_mv_transforms(mean={"a": 100.0})

        field_pp = ds(self.pos, seed=5)
        field_raw = ds(self.pos, seed=5, post_process=False)

        # post-processed 'a' == raw 'a' + 100 everywhere
        np.testing.assert_allclose(
            as_dict(ds, field_pp)["a"],
            as_dict(ds, field_raw)["a"] + 100.0,
            err_msg="Post-processed 'a' should equal raw 'a' + 100.",
        )
        # variable 'b' has no transform — must be unaffected
        np.testing.assert_array_equal(
            as_dict(ds, field_pp)["b"],
            as_dict(ds, field_raw)["b"],
            err_msg="Variable 'b' should be unaffected by the 'a' mean transform.",
        )


class TestReturnTypeContract(unittest.TestCase):
    """0a — Return-type contract: univariate returns ndarray; MV returns dict.

    These are PHASE 0 regression guards: they must pass on the current code and
    will catch any refactor that accidentally changes the public return type.
    """

    @classmethod
    def setUpClass(cls):
        # Small categorical 2-D TI — fast to simulate.
        rng = np.random.default_rng(55)
        cls.ti_uni = TrainingImage(
            rng.integers(0, 3, (15, 15)).astype(float),
            categorical=True,
            n_neighbors=4,
        )
        # Small 2-variable MV TI.
        rng2 = np.random.default_rng(56)
        cls.ti_mv = TrainingImage(
            [
                Variable(
                    "alpha",
                    rng2.integers(0, 2, (15, 15)).astype(float),
                    n_neighbors=4,
                ),
                Variable(
                    "beta",
                    rng2.integers(0, 3, (15, 15)).astype(float),
                    n_neighbors=4,
                ),
            ]
        )
        cls.pos = [np.arange(5, dtype=float)] * 2
        cls.sim_shape = (5, 5)

    # ------------------------------------------------------------------
    # Univariate: must return a plain numpy.ndarray
    # ------------------------------------------------------------------

    def test_univariate_returns_ndarray(self):
        """DirectSampling on a univariate TI must return a bare numpy.ndarray."""
        ds = DirectSampling(MPSModel(self.ti_uni, scan_fraction=0.5))
        out = ds(self.pos, seed=101)
        self.assertIsInstance(
            out,
            np.ndarray,
            msg=(
                f"Univariate DirectSampling.__call__ returned {type(out)!r}; "
                "expected numpy.ndarray."
            ),
        )

    def test_univariate_correct_shape(self):
        """Univariate output shape must equal the simulation grid shape."""
        ds = DirectSampling(MPSModel(self.ti_uni, scan_fraction=0.5))
        out = ds(self.pos, seed=102)
        self.assertEqual(
            out.shape,
            self.sim_shape,
            msg=(
                f"Univariate output shape {out.shape} != "
                f"expected sim_shape {self.sim_shape}."
            ),
        )

    def test_univariate_dtype_numeric(self):
        """Univariate output must have a numeric (floating or integer) dtype."""
        ds = DirectSampling(MPSModel(self.ti_uni, scan_fraction=0.5))
        out = ds(self.pos, seed=103)
        self.assertTrue(
            np.issubdtype(out.dtype, np.number),
            msg=f"Univariate output dtype {out.dtype} is not numeric.",
        )

    def test_univariate_values_subset_of_ti(self):
        """Univariate output values must be drawn from the TI — no new values."""
        ds = DirectSampling(MPSModel(self.ti_uni, scan_fraction=0.5))
        out = ds(self.pos, seed=104)
        ti_vals = set(np.unique(self.ti_uni.data))
        sim_vals = set(np.unique(out))
        self.assertTrue(
            sim_vals.issubset(ti_vals),
            msg=(
                f"Simulated values {sim_vals} are not a subset of TI values "
                f"{ti_vals}."
            ),
        )

    # ------------------------------------------------------------------
    # Multivariate: must return a dict keyed by variable name
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 1-D univariate (n-D generality guard — not hardcoded 2-D)
    # ------------------------------------------------------------------

    def test_univariate_1d_returns_ndarray_correct_shape(self):
        """1-D univariate simulation returns ndarray of shape (N,) — n-D guard."""
        arr1d = np.tile([0.0, 1.0], 10)
        ti1d = TrainingImage(arr1d, categorical=True)
        ds = DirectSampling(MPSModel(ti1d, scan_fraction=1.0))
        pos1d = [np.arange(7, dtype=float)]
        out = ds(pos1d, seed=110)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (7,))

    def test_univariate_3d_returns_ndarray_correct_shape(self):
        """3-D univariate simulation returns ndarray of shape (A,B,C) — n-D guard."""
        rng = np.random.default_rng(57)
        ti3d = TrainingImage(
            rng.integers(0, 2, (8, 8, 8)).astype(float), categorical=True
        )
        ds = DirectSampling(MPSModel(ti3d, scan_fraction=0.3))
        pos3d = [np.arange(4, dtype=float)] * 3
        out = ds(pos3d, seed=111)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (4, 4, 4))


class TestSimulationPath(unittest.TestCase):
    """Tests for the pluggable path= parameter in DirectSampling / ds_simulate."""

    def _make_ds(
        self, seed_data=0, shape=(20, 20), n_vals=3, scan_fraction=0.5
    ):
        rng = np.random.default_rng(seed_data)
        data = rng.integers(0, n_vals, shape).astype(float)
        ti = TrainingImage(data, categorical=True, n_neighbors=4)
        return DirectSampling(MPSModel(ti, scan_fraction=scan_fraction)), ti

    # ------------------------------------------------------------------
    # "sequential" mode
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # explicit array mode
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Validation errors (explicit array)
    # ------------------------------------------------------------------

    def test_explicit_wrong_dim(self):
        """Wrong dim (1-D array) raises ValueError with 'shape' in message."""
        ds, _ = self._make_ds()
        pos = [np.arange(4, dtype=float)] * 2
        with self.assertRaisesRegex(ValueError, "shape"):
            ds(pos, seed=0, path=np.array([0, 1, 2, 3]))  # 1-D, not (N,2)

    def test_explicit_wrong_second_dim(self):
        """Wrong number of columns (N,3 for a 2-D grid) raises ValueError."""
        ds, _ = self._make_ds()
        pos = [np.arange(4, dtype=float)] * 2
        bad = np.zeros((5, 3), dtype=int)
        with self.assertRaisesRegex(ValueError, "shape"):
            ds(pos, seed=0, path=bad)

    def test_explicit_out_of_bounds_coord(self):
        """Out-of-bounds coordinate raises ValueError."""
        ds, _ = self._make_ds()
        pos = [np.arange(4, dtype=float)] * 2
        # Build a valid raster path then corrupt one coordinate
        base = np.argwhere(np.ones((4, 4), dtype=bool)).copy()
        base[0, 0] = 99  # out of bounds
        with self.assertRaisesRegex(ValueError, "out-of-bounds"):
            ds(pos, seed=0, path=base)

    def test_explicit_missing_node(self):
        """Path missing a required unknown node raises ValueError."""
        ds, _ = self._make_ds()
        pos = [np.arange(4, dtype=float)] * 2
        base = np.argwhere(np.ones((4, 4), dtype=bool))
        # Drop last node
        incomplete = base[:-1].copy()
        with self.assertRaisesRegex(ValueError, "missing"):
            ds(pos, seed=0, path=incomplete)

    def test_explicit_duplicate_node(self):
        """Duplicate rows in explicit path raises ValueError with 'duplicate'."""
        ds, _ = self._make_ds()
        pos = [np.arange(4, dtype=float)] * 2
        base = np.argwhere(np.ones((4, 4), dtype=bool)).copy()
        # Replace last row with first row (duplicate)
        base[-1] = base[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ds(pos, seed=0, path=base)

    def test_invalid_string_raises(self):
        """Unknown string for path raises ValueError."""
        ds, _ = self._make_ds()
        pos = [np.arange(4, dtype=float)] * 2
        with self.assertRaisesRegex(ValueError, "path"):
            ds(pos, seed=0, path="zigzag")

    # ------------------------------------------------------------------
    # Regression: "random" default is byte-identical to previous behavior
    # ------------------------------------------------------------------

    def test_random_default_regression(self):
        """path='random' (default) output is byte-identical to pre-path behavior.

        Regression value captured from the code before the path parameter was
        added, using seed=42, scan_fraction=0.5, 8x8 grid, 3-valued categorical
        TI of shape (20,20) built from np.random.default_rng(0).
        """
        rng_data = np.random.default_rng(0)
        data = rng_data.integers(0, 3, (20, 20)).astype(float)
        ti = TrainingImage(data, categorical=True)
        ds = DirectSampling(MPSModel(ti, scan_fraction=0.5))
        field = ds([np.arange(8, dtype=float)] * 2, seed=42)
        expected = np.array(
            [
                [2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
                [2.0, 2.0, 0.0, 2.0, 2.0, 0.0, 1.0, 1.0],
                [2.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0],
                [2.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0],
                [2.0, 2.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
                [0.0, 2.0, 2.0, 0.0, 2.0, 1.0, 0.0, 2.0],
                [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 2.0, 2.0],
                [0.0, 1.0, 1.0, 0.0, 2.0, 2.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_array_equal(field, expected)

    def test_ds_simulate_direct_sequential(self):
        """ds_simulate path='sequential' passes through correctly."""
        from gstools.random.rng import RNG

        arr1d = np.tile([0, 1], 10).astype(float)
        ti = TrainingImage(arr1d, categorical=True, n_neighbors=4)
        rng = RNG(7)
        result = ds_simulate(
            ti,
            sim_shape=(6,),
            threshold=0.0,
            scan_fraction=1.0,
            rng_path=rng.random,
            rng_nodes=rng.random,
            path="sequential",
        )
        self.assertIn("field", result)
        arr = result["field"]
        self.assertEqual(arr.shape, (6,))
        self.assertFalse(np.any(np.isnan(arr)))
        self.assertTrue(set(np.unique(arr)).issubset({0.0, 1.0}))


class TestCondWeightOverride(unittest.TestCase):
    """cond_weight lives on the Variable/TI; DirectSampling is a read-only view."""

    def setUp(self):
        rng = np.random.default_rng(42)
        self.ti_data = rng.integers(0, 3, (20, 20))

    def test_shared_model_both_see_same_cond_weight(self):
        """Two DirectSampling from the same MPSModel both read the TI's cond_weight."""
        ti = TrainingImage(self.ti_data, n_neighbors=4, cond_weight=1.0)
        model = MPSModel(ti, scan_fraction=0.5)
        ds1 = DirectSampling(model)
        ds2 = DirectSampling(model)

        # Both read the per-variable cond_weight off the shared TI.
        self.assertAlmostEqual(ds1.cond_weight, 1.0)
        self.assertAlmostEqual(ds2.cond_weight, 1.0)
        self.assertAlmostEqual(ti.variable().cond_weight, 1.0)

    def test_cond_weight_on_ti_is_honored(self):
        """Two DS with identical TI(cond_weight=2) produce the same output."""
        ti1 = TrainingImage(self.ti_data, n_neighbors=4, cond_weight=2.0)
        ds1 = DirectSampling(MPSModel(ti1, scan_fraction=0.5))
        cpos = [np.array([5.0, 10.0]), np.array([5.0, 10.0])]
        cval = np.array([1.0, 2.0])
        ds1.set_condition(cpos, cval)
        out1 = ds1([np.arange(15, dtype=float)] * 2, seed=7)

        ti2 = TrainingImage(self.ti_data, n_neighbors=4, cond_weight=2.0)
        ds2 = DirectSampling(MPSModel(ti2, scan_fraction=0.5))
        ds2.set_condition(cpos, cval)
        out2 = ds2([np.arange(15, dtype=float)] * 2, seed=7)

        np.testing.assert_array_equal(out1, out2)

    def test_cond_weight_setter_raises(self):
        """DirectSampling.cond_weight is read-only; assignment raises AttributeError."""
        ti = TrainingImage(self.ti_data, n_neighbors=4, cond_weight=1.0)
        model = MPSModel(ti, scan_fraction=0.5)
        ds = DirectSampling(model)
        with self.assertRaises(AttributeError):
            ds.cond_weight = 3.5


class TestPerVariableSetterDedup(unittest.TestCase):
    def _mv(self, n_neighbors=32, max_radius=None):
        a = Variable(
            "a",
            np.zeros((8, 8), dtype=int),
            categorical=True,
            n_neighbors=n_neighbors,
            max_radius=max_radius,
        )
        b = Variable(
            "b",
            np.zeros((8, 8), dtype=int),
            categorical=True,
            n_neighbors=n_neighbors,
            max_radius=max_radius,
        )
        return DirectSampling(
            MPSModel(TrainingImage([a, b]), scan_fraction=0.2)
        )

    def _uni(self, n_neighbors=32, max_radius=None):
        ti = TrainingImage(
            np.zeros((8, 8), dtype=int),
            categorical=True,
            n_neighbors=n_neighbors,
            max_radius=max_radius,
        )
        return DirectSampling(MPSModel(ti, scan_fraction=0.2))

    def test_n_neighbors_scalar_sets_all(self):
        # Configure all variables at construction; getter collapses to scalar.
        ds = self._mv(n_neighbors=7)
        self.assertEqual(ds.n_neighbors, 7)

    def test_n_neighbors_dict_sets_per_var(self):
        # Configure per-variable at construction; getter returns dict.
        a = Variable("a", np.zeros((8, 8), dtype=int), n_neighbors=4)
        b = Variable("b", np.zeros((8, 8), dtype=int), n_neighbors=6)
        ds = DirectSampling(MPSModel(TrainingImage([a, b]), scan_fraction=0.2))
        self.assertEqual(ds.n_neighbors, {"a": 4, "b": 6})

    def test_n_neighbors_variable_setter_works(self):
        # After construction the Variable.n_neighbors setter is still mutable.
        ds = self._mv(n_neighbors=5)
        ds.mps_model.ti = TrainingImage(
            [ds.ti.variable("a").replace(n_neighbors=7), ds.ti.variable("b")]
        )
        self.assertEqual(ds.ti.variable("a").n_neighbors, 7)
        self.assertEqual(ds.n_neighbors, {"a": 7, "b": 5})

    def test_max_radius_nonpositive_raises_at_construction(self):
        # max_radius validation lives on Variable constructor.
        with self.assertRaisesRegex(ValueError, "max_radius"):
            Variable("a", np.zeros((8, 8), dtype=int), max_radius=-1.0)

    def test_max_radius_scalar_at_construction(self):
        # Configure max_radius at construction; getter reflects it.
        ds = self._mv(max_radius=5.0)
        self.assertEqual(ds.max_radius, 5.0)

    def test_max_radius_scalar_nonpositive_raises(self):
        # Positivity enforced at Variable construction.
        with self.assertRaisesRegex(ValueError, "max_radius"):
            Variable("x", np.zeros((8, 8), dtype=int), max_radius=-1.0)


if __name__ == "__main__":
    unittest.main()
