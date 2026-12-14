"""Input validation of the MPS classes and their shared validators."""

import unittest

import numpy as np

import gstools as gs
from gstools.mps import (
    DirectSampling,
    MPSModel,
    PostProcessing,
    TrainingImage,
    Variable,
)
from gstools.mps._validation import _validate_real_data, exact_count
from gstools.mps.simulate import ds_simulate
from gstools.mps.training_image import _data_range, _validate_n_neighbors


class TestExactCount(unittest.TestCase):
    def test_integral_values_accepted(self):
        for v, want in [(3, 3), (3.0, 3), (np.int64(5), 5)]:
            self.assertEqual(exact_count(v, minimum=0, context="n"), want)

    def test_fractional_rejected(self):
        for v in (0.9, 1.9, 2.5):
            with self.assertRaisesRegex(ValueError, "must be an integer"):
                exact_count(v, minimum=0, context="n")

    def test_nonfinite_and_text_rejected(self):
        for v in (np.nan, np.inf, "3"):
            with self.assertRaises(ValueError):
                exact_count(v, minimum=0, context="n")

    def test_booleans_rejected(self):
        for value in (True, np.bool_(False)):
            with self.assertRaisesRegex(ValueError, "bool"):
                exact_count(value, minimum=0, context="n")

    def test_minimum_enforced(self):
        with self.assertRaisesRegex(ValueError, ">= 1"):
            exact_count(0, minimum=1, context="n")


class TestFloat64Integers(unittest.TestCase):
    def test_lossy_value_rejected(self):
        with self.assertRaisesRegex(ValueError, "not exactly representable"):
            _validate_real_data(np.array([2**60 + 3]), True, "x")

    def test_exact_power_of_two_accepted(self):
        _validate_real_data(np.array([2**60, -(2**53)]), True, "x")

    def test_python_int_lists_checked_exactly(self):
        for values in ([2**63 + 1, 1], [-1, 2**63 + 1], [[2**60 + 3]]):
            with self.assertRaisesRegex(ValueError, "not exactly"):
                _validate_real_data(values, True, "x")
        _validate_real_data([2**60, 3], True, "x")

    def test_float_input_untouched(self):
        _validate_real_data(np.array([2.0**60 + 3]), True, "x")


class TestHelperValidation(unittest.TestCase):
    def test_count_conversion_is_exact(self):
        for value in [
            1,
            np.int64(3),
            np.uint64(2**63),
            2**53 + 1,
            2**80,
            3.0,
        ]:
            with self.subTest(value=value):
                self.assertEqual(
                    _validate_n_neighbors(value, None), int(value)
                )
                self.assertEqual(PostProcessing(value).passes, int(value))

    def test_bool_counts_rejected(self):
        for value in [True, np.bool_(True)]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "bool"):
                    _validate_n_neighbors(value, None)
                with self.assertRaisesRegex(ValueError, "bool"):
                    PostProcessing(value)

    def test_count_conversion_rejects_loss_or_invalid(self):
        for value in [1.9, 0.9, -0.5, -1, np.nan, np.inf, -np.inf, "3"]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _validate_n_neighbors(value, None)
                with self.assertRaises(ValueError):
                    PostProcessing(value)

    def test_count_zero_policy(self):
        with self.assertRaises(ValueError):
            PostProcessing(0)
        with self.assertRaises(ValueError):
            _validate_n_neighbors(0, None)

    def test_lossy_integer_data_rejected(self):
        for data, categorical in [
            (np.array([2**60, 2**60 + 3], np.int64), False),
            (np.array([2**60, 2**60 + 3], np.int64), True),
            (np.array([np.iinfo(np.int64).max]), False),
            (np.array([np.iinfo(np.uint64).max], np.uint64), True),
        ]:
            with self.subTest(data=data, categorical=categorical):
                with self.assertRaisesRegex(
                    ValueError, "recode" if categorical else "center/rescale"
                ):
                    TrainingImage(data, categorical=categorical)

    def test_exact_large_integers_supported(self):
        for data in [
            np.array([-(2**63), 0], np.int64),
            np.array([0, 2**63], np.uint64),
            np.array([2**60, 2**60 + 256], np.int64),
            np.array([-128, 127], np.int8),
        ]:
            with self.subTest(data=data):
                ti = TrainingImage(data, categorical=False)
                self.assertEqual(
                    ti.variable().d_max,
                    float(int(data.max()) - int(data.min())),
                )

    def test_integer_range_subtracts_before_conversion(self):
        self.assertEqual(_data_range(np.array([2**60, 2**60 + 3])), 3.0)

    def test_radius_requires_none_or_finite_positive(self):
        for radius in [np.nan, np.inf, -np.inf, 0, -1]:
            with self.subTest(radius=radius):
                with self.assertRaisesRegex(ValueError, "max_radius"):
                    TrainingImage(np.array([0, 1]), max_radius=radius)

    def test_threshold_mode_and_zone_namespace(self):
        for threshold in [0, 0.0, -0.0, None]:
            with self.subTest(threshold=threshold):
                import gstools as gs

                ti = TrainingImage(np.array([0.0, 1.0]))
                if threshold is None:
                    self.assertIsNone(
                        MPSModel(ti, threshold=threshold).threshold
                    )
                else:
                    with self.assertRaisesRegex(ValueError, "threshold"):
                        MPSModel(ti, threshold=threshold)
                self.assertIsInstance(
                    gs.mps.Zone(ti, where=np.ones(2, bool)), gs.mps.Zone
                )

    def test_extended_precision_data_cannot_be_silently_rounded(self):
        if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
            self.skipTest(
                "this platform has no precision beyond float64 in longdouble"
            )
        exact = np.array([0, 1, 2], dtype=np.longdouble)
        np.testing.assert_array_equal(
            TrainingImage(exact, categorical=False).data, exact
        )
        extra_bit = np.nextafter(np.longdouble(1), np.longdouble(2))
        self.assertNotEqual(extra_bit, np.longdouble(np.float64(extra_bit)))
        with self.assertRaisesRegex(
            ValueError, "exactly representable in float64"
        ):
            TrainingImage(
                np.array([0, extra_bit], dtype=np.longdouble),
                categorical=False,
            )

    def test_real_data_required_before_float64_conversion(self):
        for values in [
            np.array([2**60 + 1, 2**60 + 3], dtype=object),
            np.array([1 + 2j, 1 + 3j]),
        ]:
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "real numeric"):
                    TrainingImage(values)
                image = TrainingImage(np.array([0, 1]))
                ds = DirectSampling(MPSModel(image))
                with self.assertRaisesRegex(ValueError, "real numeric"):
                    ds.set_condition([[0, 1]], values)


class TestInputValidation(unittest.TestCase):
    # Infinite training-image values are rejected; NaN marks missing data.
    def test_inf_training_image_data_rejected_variable(self):
        with self.assertRaisesRegex(ValueError, "inf"):
            Variable("c", np.full((3, 3), np.inf), categorical=False)

    def test_inf_training_image_data_rejected_bare_array(self):
        with self.assertRaisesRegex(ValueError, "inf"):
            gs.mps.TrainingImage(np.full((3, 3), np.inf), categorical=False)

    def test_negative_inf_training_image_data_rejected(self):
        data = np.zeros((3, 3))
        data[0, 0] = -np.inf
        with self.assertRaisesRegex(ValueError, "inf"):
            Variable("c", data, categorical=False)

    def test_nan_training_image_data_still_allowed(self):
        data = np.zeros((3, 3))
        data[0, 0] = np.nan
        with self.assertWarnsRegex(UserWarning, "NaN"):
            var = Variable("c", data, categorical=False)
        self.assertTrue(var.has_nan)

    # --- Variable weights must be finite and non-negative ---
    def test_variable_weight_rejects_nonfinite_or_negative(self):
        for bad in [-1.0, -0.001, np.inf, np.nan]:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "weight"):
                    Variable("a", np.zeros((2, 2)), weight=bad)

    def test_negative_multivariate_weight_rejected_via_variable(self):
        with self.assertRaisesRegex(ValueError, "weight"):
            gs.mps.TrainingImage(
                [
                    Variable("a", np.zeros((2, 2)), weight=2.0),
                    Variable("b", np.zeros((2, 2)), weight=-1.0),
                ]
            )

    def test_zero_weight_variable_is_allowed(self):
        var = Variable("a", np.zeros((2, 2)), weight=0.0)
        self.assertEqual(var.weight, 0.0)

    # --- Lp / variation exponent must be finite and > 0 (rejects 'linf'/'lnan') ---
    def test_lp_exponent_rejects_nonfinite_or_nonpositive(self):
        for dist in ["linf", "lnan", "l0", "l-1"]:
            with self.subTest(dist=dist):
                with self.assertRaises(ValueError):
                    Variable(
                        "c", np.zeros((3, 3)), categorical=False, distance=dist
                    )

    def test_variation_exponent_rejects_nonfinite_or_nonpositive(self):
        for dist in ["variationinf", "variationnan", "variation0"]:
            with self.subTest(dist=dist):
                with self.assertRaises(ValueError):
                    Variable(
                        "c", np.zeros((3, 3)), categorical=False, distance=dist
                    )

    # --- P2: conditioning positions must be finite (set_condition) ---
    def test_set_condition_rejects_nonfinite_position(self):
        for bad in [np.inf, -np.inf, np.nan]:
            with self.subTest(bad=bad):
                ds = gs.mps.DirectSampling(
                    gs.mps.MPSModel(gs.mps.TrainingImage(np.zeros((9, 9))))
                )
                with self.assertRaisesRegex(ValueError, "finite"):
                    ds.set_condition([[bad], [0.0]], [0.0])

    # --- P2: out-of-grid conditioning warns when snapped to an edge node ---
    def test_out_of_grid_conditioning_warns_when_snapped(self):
        ds = gs.mps.DirectSampling(
            gs.mps.MPSModel(gs.mps.TrainingImage(np.zeros((9, 9))))
        )
        ds.set_condition([[100.0], [0.0]], [0.0])
        with self.assertWarnsRegex(UserWarning, "outside"):
            ds([range(3)] * 2, seed=1)

    # --- Conditioning collision on an occupied grid node warns ---
    def test_conditioning_collision_warns(self):
        ds = gs.mps.DirectSampling(
            gs.mps.MPSModel(gs.mps.TrainingImage(np.zeros((9, 9))))
        )
        # Both points snap to grid node (0, 0) on the [0, 1, 2] axes.
        ds.set_condition([[0.0, 0.1], [0.0, 0.0]], [0.0, 0.0])
        with self.assertWarnsRegex(UserWarning, "collided"):
            ds([range(3)] * 2, seed=1)

    def test_ds_simulate_rejects_condition_index_overflow(self):
        rng = np.random.RandomState(0)
        index = int(np.iinfo(np.uintp).max)
        for key in (index, np.uintp(index)):
            with self.subTest(key=key), self.assertRaises(OverflowError):
                ds_simulate(
                    TrainingImage(np.zeros(9)),
                    (4,),
                    threshold=None,
                    scan_fraction=1.0,
                    rng_path=rng,
                    rng_nodes=rng,
                    conditions={(key,): {"field": 9.0}},
                )

    def test_ds_simulate_rejects_fractional_condition_index(self):
        rng = np.random.RandomState(0).random_sample
        with self.assertRaisesRegex(ValueError, "must be integers"):
            ds_simulate(
                TrainingImage(np.zeros(9)),
                (4,),
                threshold=None,
                scan_fraction=1.0,
                rng_path=rng,
                rng_nodes=rng,
                conditions={(1.9,): {"field": 1.0}},
            )

    def test_ds_simulate_checks_condition_values(self):
        rng = np.random.RandomState(0).random_sample
        array_form = (
            (np.array([1, 2]),),
            {"field": np.array([1.0, np.inf])},
        )
        cases = [
            ("dict", {(1,): {"field": np.inf}}, "infinity"),
            ("array", array_form, "infinity"),
            ("large int", {(1,): {"field": 2**60 + 1}}, "representable"),
        ]
        for label, conditions, message in cases:
            with self.subTest(form=label):
                with self.assertRaisesRegex(ValueError, message):
                    ds_simulate(
                        TrainingImage(np.zeros(9)),
                        (4,),
                        threshold=None,
                        scan_fraction=1.0,
                        rng_path=rng,
                        rng_nodes=rng,
                        conditions=conditions,
                    )


class TestThresholdContract(unittest.TestCase):
    def test_default_and_explicit_none_match_fields_and_streams(self):
        for scan in ["sequential", "random"]:
            with self.subTest(scan=scan):
                for cleanup in [0, 1]:
                    with self.subTest(cleanup=cleanup):
                        results, streams = [], []
                        ti = TrainingImage(
                            np.indices((10, 11)).sum(axis=0) % 3, n_neighbors=3
                        )
                        for settings in (
                            {},
                            {"threshold": None},
                        ):
                            ds = DirectSampling(
                                MPSModel(
                                    ti,
                                    scan_path=scan,
                                    scan_fraction=0.2,
                                    post_processing=PostProcessing(cleanup)
                                    if cleanup
                                    else None,
                                    **settings,
                                ),
                                seed=7,
                            )
                            # Hard value outside TI makes nonzero mismatches possible.
                            ds.set_condition([[1], [1]], [4.0])
                            results.append(
                                ds(
                                    [np.arange(24)] * 2,
                                    num_threads=4,
                                    post_process=False,
                                    store=False,
                                )
                            )
                            streams.append(ds.rng.random.uniform(size=32))
                        for result, stream in zip(results[1:], streams[1:]):
                            np.testing.assert_array_equal(result, results[0])
                            np.testing.assert_array_equal(stream, streams[0])
                        self.assertEqual(results[0][1, 1], 4.0)


if __name__ == "__main__":
    unittest.main()
