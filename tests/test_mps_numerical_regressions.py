"""Regression witnesses for Direct Sampling numerical edge cases."""

import unittest

import numpy as np

from gstools.mps import (
    DirectSampling,
    MPSModel,
    PostProcessing,
    TrainingImage,
    Variable,
    Zone,
)

# --- continuous range must not overflow its input dtype ---------------


# --- invalid native input raises instead of aborting ------------------
def native_one_cell(path_coordinate=0, fallback=0.0):
    return dict(
        training=dict(
            rows=np.array([[0.0, 1.0]]),
            shape=np.array([2], np.int64),
            ranges=np.array([1.0]),
            zones=None,
        ),
        grid=dict(
            shape=np.array([1], np.int64),
            fields=np.array([[np.nan]]),
            conditioned=np.array([[0]], np.uint8),
            active_mask=None,
        ),
        path=dict(
            coords=np.array([[path_coordinate]], np.int64),
            lag_matrices=None,
            u_start=np.array([0.0]),
            u_fallback=np.array([[fallback]]),
            domain=np.zeros(1, np.int64),
        ),
        offsets=np.array([[-1], [1]], np.int64),
        variables=dict(
            configs=[
                dict(
                    n_neighbors=2,
                    max_radius=None,
                    weight=1.0,
                    metric={"kind": "categorical"},
                    distance_power=0.0,
                    cond_weight=1.0,
                )
            ],
            penalty=np.empty(0),
        ),
        search=dict(
            threshold=0.0,
            scan_fraction=1.0,
            random_scan=False,
            partial_boundary=False,
            num_threads=1,
        ),
    )


class TestNumericalRegressions(unittest.TestCase):
    def test_range_too_large_for_float64_errors(self):
        with self.assertRaisesRegex(ValueError, "not finite"):
            TrainingImage(
                np.array([-1e308, 1e308]), categorical=False, distance="l1"
            ).variable().d_max

    # --- zero-weight variables must not alter geometry or poison scores ---
    def test_zero_weight_does_not_change_match(self):
        ti = TrainingImage(
            [
                Variable(
                    "a",
                    np.array([1.0, 0.0, 1.0, 0.0]),
                    weight=1.0,
                    n_neighbors=1,
                ),
                Variable(
                    "b",
                    np.array([1.0, np.nan, np.nan, np.nan]),
                    weight=0.0,
                    n_neighbors=1,
                ),
            ]
        )
        for post_processing in (0, 1):
            ds = DirectSampling(
                MPSModel(
                    ti,
                    threshold=None,
                    scan_fraction=1.0,
                    post_processing=PostProcessing(post_processing)
                    if post_processing
                    else None,
                )
            )
            ds.set_condition(
                [[0.0, 1.0]], {"a": [np.nan, 1.0], "b": [1.0, 0.0]}
            )
            field = ds(
                [np.arange(2.0)],
                seed=5,
                node_seed=1,
                path="sequential",
                num_threads=1,
            )
            # The exact A match pastes 0 at node 0; the all-undefined zero-weight B
            # must not turn the score into NaN (0*inf) and flip it to 1.
            self.assertEqual(field[0].tolist(), [0.0, 1.0])
            self.assertEqual(field[1].tolist(), [1.0, 0.0])

    # --- variation paste shifts over the common finite support ------------
    def test_variation_common_support_paste(self):
        for post_processing in [0, 1]:
            with self.subTest(post_processing=post_processing):
                ti = TrainingImage(
                    np.array([10.0, 1.0, np.nan]),
                    categorical=False,
                    distance="variation",
                    n_neighbors=2,
                )
                ds = DirectSampling(
                    MPSModel(
                        ti,
                        threshold=None,
                        scan_fraction=1.0,
                        post_processing=PostProcessing(post_processing)
                        if post_processing
                        else None,
                    )
                )
                ds.set_condition([[1.0, 2.0]], np.array([100.0, 200.0]))
                field = ds(
                    [np.arange(3.0)],
                    seed=5,
                    node_seed=1,
                    path="sequential",
                    num_threads=1,
                )
                # 10 - 1 + 100 = 109 over the single common-support neighbour, not the
                # 159 that the full-SG-mean shift produced.
                self.assertEqual(field.tolist(), [109.0, 100.0, 200.0])

    def test_out_of_bounds_path_raises(self):
        import gstools_core as core

        with self.assertRaises(ValueError):
            core.mps_simulate(**native_one_cell(path_coordinate=5))

    def test_fallback_uniform_one_raises(self):
        import gstools_core as core

        with self.assertRaises(ValueError):
            core.mps_simulate(**native_one_cell(fallback=1.0))

    # --- envelope covers all effective radii, bounded per axis ------------
    def test_unlimited_radius_matches_full_grid_finite(self):
        fields = {}
        for radius in (None, 8):
            ti = TrainingImage(
                [
                    Variable(
                        "a",
                        np.zeros(10, dtype=int),
                        max_radius=1,
                        n_neighbors=1,
                    ),
                    Variable(
                        "b",
                        np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 1]),
                        max_radius=radius,
                        n_neighbors=1,
                    ),
                ]
            )
            ds = DirectSampling(MPSModel(ti, scan_fraction=1.0))
            ds.set_condition(
                [np.arange(9.0)],
                {"a": np.zeros(9), "b": np.r_[np.full(8, np.nan), 1.0]},
            )
            fields[radius] = ds(
                [np.arange(9.0)],
                path="sequential",
                node_seed=1,
                post_process=False,
            )[1]
        np.testing.assert_array_equal(fields[None], fields[8])

    def test_thin_grid_does_not_overallocate(self):
        ti = TrainingImage((np.arange(8) % 2).reshape(2, 2, 2), n_neighbors=1)
        field = DirectSampling(MPSModel(ti), seed=3)(
            [np.arange(1000.0), np.arange(2.0), np.arange(2.0)],
            path="sequential",
            post_process=False,
            store=False,
        )
        self.assertEqual(field.shape, (1000, 2, 2))
        self.assertTrue(np.isfinite(field).all())

    # --- identity transform must equal no transform -----------------------
    def test_identity_scale_equals_no_transform(self):
        data = np.array([[0, 1], [1, 0], [0, 1], [0, 1], [0, 1]])
        base = np.argwhere(np.ones((5, 5), dtype=bool))
        path = np.vstack([[2, 2], base[np.any(base != [2, 2], axis=1)]])
        fields = {}
        for scale in (None, 1.0):
            ti = TrainingImage(data, n_neighbors=3)
            ds = DirectSampling(MPSModel(ti, scan_fraction=1.0, scale=scale))
            ds.set_condition(
                [[1.0, 1.0, 4.0], [1.0, 3.0, 2.0]], [1.0, 0.0, 1.0]
            )
            fields[scale] = ds(
                [np.arange(5.0), np.arange(5.0)],
                path=path,
                node_seed=0,
                num_threads=1,
                post_process=False,
            )
        np.testing.assert_array_equal(fields[None], fields[1.0])

    # --- conditioning updates are transactional ---------------------------
    def test_failed_update_preserves_prior_state(self):
        ti = TrainingImage(
            [
                Variable(
                    "a", np.array([[0.0, 1.0], [1.0, 0.0]]), n_neighbors=2
                ),
                Variable(
                    "b", np.array([[1.0, 0.0], [0.0, 1.0]]), n_neighbors=2
                ),
            ]
        )
        ds = DirectSampling(MPSModel(ti), seed=7)
        ds.set_condition([[0.0], [0.0]], {"a": [1.0], "b": [0.0]})
        with self.assertRaises(ValueError):
            ds.set_condition([[1.0], [1.0]], {"a": ["invalid"], "b": [0.0]})
        np.testing.assert_array_equal(ds._cond_pos, [[0.0], [0.0]])
        self.assertEqual(ds._cond_val["a"].tolist(), [1.0])

    def test_2d_value_array_rejected(self):
        ti = TrainingImage(
            [
                Variable(
                    "a", np.array([[0.0, 1.0], [1.0, 0.0]]), n_neighbors=2
                ),
                Variable(
                    "b", np.array([[1.0, 0.0], [0.0, 1.0]]), n_neighbors=2
                ),
            ]
        )
        ds = DirectSampling(MPSModel(ti), seed=7)
        with self.assertRaisesRegex(ValueError, "1-D"):
            ds.set_condition(
                [[0.0, 1.0], [0.0, 1.0]],
                {"a": [[0.0, 1.0], [1.0, 0.0]], "b": [0.0, 1.0]},
            )

    def test_univariate_nonfinite_position_rollback(self):
        ds = DirectSampling(
            MPSModel(TrainingImage(np.array([[0, 1], [1, 0]]), n_neighbors=2)),
            seed=7,
        )
        ds.set_condition([[0.0], [0.0]], [0.0])
        with self.assertRaises(ValueError):
            ds.set_condition([[np.nan], [1.0]], [1.0])
        self.assertTrue(np.isfinite(ds._cond_pos).all())

    # --- penalty category screening on conditioning -----------------------
    def test_invalid_hard_category_rejected(self):
        ti = TrainingImage(
            Variable(
                "field",
                np.array([[0, 1], [1, 0]]),
                n_neighbors=2,
                penalty_matrix=[[0.0, 1.0], [1.0, 0.0]],
            )
        )
        ds = DirectSampling(MPSModel(ti), seed=7)
        with self.assertRaises(ValueError):
            ds.set_condition(
                [[0.0], [0.0]], [2.0]
            )  # code 2 absent from the 2x2 matrix

    # --- cleanup mask must match the grid exactly -------------------------
    def test_wrong_shaped_cleanup_mask_rejected(self):
        for mask in [
            np.array([True, False]),
            np.array([[True], [False]]),
            np.array(True),
        ]:
            with self.subTest(mask=mask):
                ti = TrainingImage(np.array([[0, 1], [1, 0]]), n_neighbors=2)
                with self.assertRaisesRegex(
                    ValueError, "post_processing_mask shape"
                ):
                    DirectSampling(
                        MPSModel(
                            ti, post_processing=PostProcessing(1, mask=mask)
                        ),
                        seed=1,
                    )([np.arange(2.0), np.arange(2.0)], store=False)

    # --- named univariate TI conveniences work ----------------------------
    def test_named_univariate_accessors(self):
        ti = TrainingImage(
            Variable("facies", np.array([[0, 1], [1, 0]]), n_neighbors=2)
        )
        self.assertIsNotNone(ti.data)
        self.assertTrue(ti.categorical)
        self.assertIsInstance(ti.distance_type, str)
        self.assertIsInstance(repr(ti), str)

    # --- threshold None / None seeds / cleanup setters --------------------
    def test_post_processing_setters(self):
        m = MPSModel(TrainingImage(np.array([[0, 1], [1, 0]]), n_neighbors=2))
        m.post_processing = PostProcessing(2, factor=2.0, path="same")
        self.assertEqual(
            (
                m.post_processing.passes,
                m.post_processing.factor,
                m.post_processing.path,
            ),
            (2, 2.0, "same"),
        )

    # --- zones setter enforces the cleanup-penalty invariant --------------
    def test_zone_setter_validates_cleanup_penalty(self):
        primary = TrainingImage(
            Variable("facies", np.array([[0, 1], [1, 0]]), n_neighbors=2)
        )
        override = primary.variable().replace(
            penalty_matrix=[[0.0, 1.0], [1.0, 0.0]]
        )
        zone = Zone(
            TrainingImage(
                Variable("facies", np.array([[0, 2], [2, 0]]), n_neighbors=2)
            ),
            np.ones((2, 2), bool),
        )
        model = MPSModel(
            primary,
            post_processing=PostProcessing(
                1,
                overrides={
                    override.name: {"penalty_matrix": override.penalty_matrix}
                },
            ),
        )
        with self.assertRaises(ValueError):
            model.zones = [
                zone
            ]  # code 2 invalid under the cleanup override's 2x2 matrix

    # --- normalization + fractional counts + nonfinite axes ---------------
    def test_large_weights_normalize_to_half(self):
        w = TrainingImage(
            [
                Variable("a", np.array([0, 1]), weight=1e308),
                Variable("b", np.array([1, 0]), weight=1e308),
            ]
        ).weights
        self.assertEqual(w, {"a": 0.5, "b": 0.5})

    def test_nonfinite_grid_axis_rejected(self):
        for axis in [[0.0, np.nan, 2.0], [0.0, 1.0, np.inf]]:
            with self.subTest(axis=axis):
                ds = DirectSampling(
                    MPSModel(
                        TrainingImage(
                            np.array([[0, 1], [1, 0]]), n_neighbors=2
                        )
                    ),
                    seed=1,
                )
                with self.assertRaisesRegex(ValueError, "finite"):
                    ds([axis, np.arange(3.0)], store=False)

    # --- per-zone missingness flags ---------------------------------------
    def test_whole_grid_zone_matches_standalone_masked_ti(self):
        data = np.ascontiguousarray(
            [[0, np.nan, 0, 1, 1], [10, 20, 30, 40, 50]], float
        )
        finite = data.copy()
        finite[0, 1] = 0.0

        def ti_from(v):
            return TrainingImage(
                [
                    Variable("a", v[0], weight=1.0, n_neighbors=1),
                    Variable("b", v[1], weight=0.0, n_neighbors=1),
                ]
            )

        results = []
        for primary, zones in [
            (ti_from(data), []),
            (ti_from(finite), [Zone(ti_from(data), np.ones(2, bool))]),
        ]:
            ds = DirectSampling(
                MPSModel(
                    primary, zones=zones, threshold=None, scan_fraction=1.0
                )
            )
            ds.set_condition(
                [[0.0, 1.0]], {"a": [0.0, 0.0], "b": [10.0, np.nan]}
            )
            results.append(
                ds(
                    [np.arange(2.0)],
                    path="sequential",
                    node_seed=1,
                    post_process=False,
                    store=False,
                )[1].tolist()
            )
        # The zone now scans with its own (masked) flags, so a whole-grid identical
        # masked zone matches the standalone masked TI (both [10, 20]).
        self.assertTrue(results[0] == results[1] == [10.0, 20.0])

    # --- native random scan prefix is unbiased ----------------------------
    def test_random_scan_reaches_all_categories(self):
        ti = TrainingImage(
            [
                Variable("guide", np.zeros(4), weight=1.0, n_neighbors=1),
                Variable("value", np.arange(4.0), weight=0.0, n_neighbors=1),
            ]
        )
        seen = set()
        for seed in range(64):
            ds = DirectSampling(
                MPSModel(
                    ti, scan_fraction=1.0, threshold=None, scan_path="random"
                )
            )
            ds.set_condition([[0.0]], {"guide": [0.0]})
            field = ds(
                (np.arange(1.0),),
                path="sequential",
                node_seed=seed,
                post_process=False,
                store=False,
            )
            seen.add(int(field[1][0]))
        # The biased LCG could only return 1 or 2 mod 4 first; every category is now
        # reachable on a budget-1 exact-match scan.
        self.assertEqual(seen, {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
