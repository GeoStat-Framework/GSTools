"""Cleanup configuration, numerical behavior, and parallel execution."""

import unittest

import numpy as np
from mps_fixtures import native_threads

import gstools as gs
from gstools.mps import PostProcessing, Variable
from gstools.mps.simulate import ds_simulate
from gstools.mps.training_image import _post_pass_n_neighbors
from gstools.random.rng import RNG


def _ti(**kw):
    return gs.mps.TrainingImage(np.zeros((20, 20)), n_neighbors=16, **kw)


# --- Independent cleanup oracle and conditioning invariants ---------------
#
# The oracle below composes single-node resimulations through the *same* Rust
# scan engine: with every other cell conditioned, a one-node main pass gathers
# exactly the cleanup pass's fully-informed neighbourhood and scans it
# identically. In DSBC mode (threshold=0) with a full window scan the anchor is
# the global-distance minimum, so the per-node scan-start randomness drops out
# and the result is deterministic. Running those single-node draws serially in
# raster order, writing each back before the next (Gauss-Seidel), must
# reproduce the Rust cleanup pass. This checks cleanup ordering and write-back;
# the scan kernel has separate numerical reference tests.


_ORACLE_KW = dict(threshold=None, scan_fraction=1.0, boundary="partial")


def _cont_ti():
    rng = np.random.default_rng(12345)
    return gs.mps.TrainingImage(
        rng.random((12, 12)), categorical=False, distance="l2", n_neighbors=8
    )


def _resim_one_node(ti, sim_shape, field, node):
    """Resimulate a single node with every other cell conditioned (DSBC)."""
    conditions = {
        idx: {"field": float(field[idx])}
        for idx in np.ndindex(*sim_shape)
        if idx != node
    }
    rng = RNG(0).random
    result = ds_simulate(
        ti,
        sim_shape,
        rng_path=rng,
        rng_nodes=rng,
        conditions=conditions,
        path=np.array([list(node)], dtype=int),
        scan_path="sequential",
        **_ORACLE_KW,
    )
    return result["field"][node]


def _oracle_one_pass(ti, sim_shape, field0):
    field = np.array(field0, dtype=float)
    for node in np.ndindex(*sim_shape):  # raster order = sequential path
        field[node] = _resim_one_node(ti, sim_shape, field, node)
    return field


def _big_ti():
    rng = np.random.default_rng(2024)
    # Categorical TI; sim grid below is 24x24 = 576 nodes (> the 512 cutoff).
    return gs.mps.TrainingImage(
        (rng.random((30, 30)) < 0.45).astype(float), n_neighbors=16
    )


_BIG_POS = (np.arange(24.0), np.arange(24.0))


class TestCleanupPasses(unittest.TestCase):
    # --- Explicitly configured variable settings ---
    def test_variable_records_explicit_fields(self):
        v = Variable("c", np.zeros((4, 4)), distance_power=0.5)
        self.assertEqual(v._explicit, frozenset({"distance_power"}))
        plain = Variable("c", np.zeros((4, 4)))
        self.assertEqual(plain._explicit, frozenset())
        # replace() carries the full search config as explicit (it passes them all)
        repl = plain.replace(n_neighbors=5)
        self.assertIn("n_neighbors", repl._explicit)

    # --- effort check: variation cleanup must keep >= 2 neighbours ---
    def test_post_pass_effort_rejects_variation_below_two_neighbours(self):
        ti = gs.mps.TrainingImage(
            np.zeros((20, 20)),
            categorical=False,
            distance="variation",
            n_neighbors=2,
        )
        # factor 2 -> round(2/2) = 1 post-pass neighbour -> invalid for variation
        with self.assertRaisesRegex(ValueError, "variation"):
            gs.mps.MPSModel(ti, post_processing=PostProcessing(1, factor=2.0))

    # --- helpers ---
    def test_resolve_post_ti_applies_only_explicit_overrides(self):
        ti = _ti()  # n_neighbors=16, l1 by default
        post = PostProcessing(1, overrides={"field": {"n_neighbors": 4}})
        model = gs.mps.MPSModel(ti, post_processing=post)
        self.assertEqual(model._resolved.post_ti.variable().n_neighbors, 4)

    def test_post_pass_n_neighbors_rounds_and_floors(self):
        ti = _ti()  # n_neighbors=16
        nk = _post_pass_n_neighbors(ti, 4.0)  # 16/4 = 4
        self.assertEqual(nk["field"], 4)
        nk1 = _post_pass_n_neighbors(ti, 100.0)  # floored at 1
        self.assertEqual(nk1["field"], 1)

    # --- defaults ---
    def test_post_processing_defaults(self):
        model = gs.mps.MPSModel(_ti())
        self.assertIsNone(model.post_processing)

    def test_post_processing_serial_matches_oracle(self):
        rng = np.random.default_rng(999)
        ti = gs.mps.TrainingImage(
            rng.random((7, 7)), categorical=False, distance="l2", n_neighbors=6
        )
        pos = (np.arange(10.0), np.arange(10.0))
        f0 = gs.mps.DirectSampling(gs.mps.MPSModel(ti, **_ORACLE_KW))(
            pos, seed=4, path="random"
        )
        f1 = gs.mps.DirectSampling(
            gs.mps.MPSModel(
                ti,
                post_processing=PostProcessing(1, path="sequential"),
                **_ORACLE_KW,
            )
        )(pos, seed=4, path="random")
        oracle = _oracle_one_pass(ti, (10, 10), f0)
        np.testing.assert_allclose(f1, oracle)
        # The pass actually moved the field (not a vacuous fixed-point match).
        self.assertFalse(np.array_equal(f0, f1))

    def test_post_processing_zero_is_bit_identical(self):
        ti = _cont_ti()
        pos = (np.arange(8.0), np.arange(8.0))
        base = gs.mps.DirectSampling(gs.mps.MPSModel(ti, scan_fraction=0.4))(
            pos, seed=11
        )
        pp0 = gs.mps.DirectSampling(
            gs.mps.MPSModel(ti, scan_fraction=0.4, post_processing=None)
        )(pos, seed=11)
        np.testing.assert_array_equal(base, pp0)

    def test_post_processing_is_reproducible(self):
        ti = _cont_ti()
        pos = (np.arange(8.0), np.arange(8.0))

        def run():
            return gs.mps.DirectSampling(
                gs.mps.MPSModel(
                    ti, scan_fraction=0.4, post_processing=PostProcessing(3)
                )
            )(pos, seed=9)

        np.testing.assert_array_equal(run(), run())

    def test_post_processing_preserves_hard_data(self):
        ti = gs.mps.TrainingImage(
            np.tile([0.0, 1.0], (24, 12)), n_neighbors=12
        )
        pos = (np.arange(10.0), np.arange(10.0))
        ds = gs.mps.DirectSampling(
            gs.mps.MPSModel(
                ti,
                scan_fraction=0.5,
                threshold=None,
                post_processing=PostProcessing(3),
            )
        )
        # Condition three grid nodes to fixed categories.
        cond_pos = [[0.0, 3.0, 9.0], [0.0, 7.0, 2.0]]
        cond_val = np.array([1.0, 0.0, 1.0])
        ds.set_condition(cond_pos, cond_val)
        field = ds(pos, seed=5)
        self.assertEqual(field[0, 0], 1.0)
        self.assertEqual(field[3, 7], 0.0)
        self.assertEqual(field[9, 2], 1.0)

    def test_post_processing_mask_freezes_non_selected_cells(self):
        ti = _cont_ti()
        pos = (np.arange(8.0), np.arange(8.0))
        f0 = gs.mps.DirectSampling(
            gs.mps.MPSModel(ti, scan_fraction=0.4, post_processing=None)
        )(pos, seed=2)
        mask = np.zeros((8, 8), dtype=bool)
        mask[2:6, 2:6] = True  # only the interior block may be cleaned
        fm = gs.mps.DirectSampling(
            gs.mps.MPSModel(
                ti,
                scan_fraction=0.4,
                post_processing=PostProcessing(2, mask=mask),
            )
        )(pos, seed=2)
        # Cells outside the mask are never re-simulated -> identical to no cleanup.
        np.testing.assert_array_equal(fm[~mask], f0[~mask])
        # Cells inside the mask were refined (the pass did something).
        self.assertFalse(np.array_equal(fm[mask], f0[mask]))

    def test_post_processing_metric_override_both_directions(self):
        for direction in ["l1_to_variation", "variation_to_l1"]:
            with self.subTest(direction=direction):
                rng = np.random.default_rng(7)
                base_distance = (
                    "l1" if direction == "l1_to_variation" else "variation"
                )
                over_distance = (
                    "variation" if direction == "l1_to_variation" else "l1"
                )
                ti = gs.mps.TrainingImage(
                    rng.random((20, 20)),
                    categorical=False,
                    distance=base_distance,
                    n_neighbors=12,
                )
                pos = (np.arange(10.0), np.arange(10.0))
                kw = dict(scan_fraction=0.4, threshold=0.1)
                base = gs.mps.DirectSampling(
                    gs.mps.MPSModel(
                        ti, post_processing=PostProcessing(1), **kw
                    )
                )(pos, seed=3)
                changed = gs.mps.DirectSampling(
                    gs.mps.MPSModel(
                        ti,
                        post_processing=PostProcessing(
                            1, overrides={"field": {"distance": over_distance}}
                        ),
                        **kw,
                    )
                )(pos, seed=3)
                # The override flips the cleanup distance (and its paste rule: variation's
                # mean-shift on/off), so the cleaned field must differ.
                self.assertFalse(np.allclose(base, changed))

    def test_cleanup_serial_equals_parallel(self):
        ti = _big_ti()
        kw = dict(
            scan_fraction=0.4,
            threshold=0.05,
            post_processing=PostProcessing(2),
        )
        with native_threads() as (_, cleanup):
            f1 = gs.mps.DirectSampling(gs.mps.MPSModel(ti, **kw))(
                _BIG_POS, seed=7, num_threads=1
            )
            f4 = gs.mps.DirectSampling(gs.mps.MPSModel(ti, **kw))(
                _BIG_POS, seed=7, num_threads=4
            )
        np.testing.assert_array_equal(f1, f4)
        # The 576-node run with num_threads=4 must have actually gone parallel
        # (otherwise serial==parallel would be a vacuous assertion); the
        # num_threads=1 passes stay at 1.
        self.assertEqual(cleanup, [1, 1, 4, 4])

    def test_cleanup_parallel_is_reproducible(self):
        ti = _big_ti()
        kw = dict(
            scan_fraction=0.4,
            threshold=0.05,
            post_processing=PostProcessing(2),
        )

        def run():
            return gs.mps.DirectSampling(gs.mps.MPSModel(ti, **kw))(
                _BIG_POS, seed=13, num_threads=4
            )

        np.testing.assert_array_equal(run(), run())

    def test_cleanup_serial_equals_parallel_random_post_path(self):
        ti = _big_ti()
        kw = dict(
            scan_fraction=0.4,
            threshold=0.05,
            post_processing=PostProcessing(2, path="random"),
        )
        f1 = gs.mps.DirectSampling(gs.mps.MPSModel(ti, **kw))(
            _BIG_POS, seed=21, num_threads=1
        )
        f8 = gs.mps.DirectSampling(gs.mps.MPSModel(ti, **kw))(
            _BIG_POS, seed=21, num_threads=8
        )
        np.testing.assert_array_equal(f1, f8)

    def test_cleanup_serial_equals_parallel_with_zones(self):
        primary = _big_ti()
        rng = np.random.default_rng(99)
        zone_ti = gs.mps.TrainingImage(
            (rng.random((30, 30)) < 0.7).astype(float), n_neighbors=16
        )
        region = np.zeros((24, 24), dtype=bool)
        region[:12] = True  # top half scans the zone TI
        zone = gs.mps.Zone(zone_ti, region)
        kw = dict(
            scan_fraction=0.4,
            threshold=0.05,
            post_processing=PostProcessing(1),
            zones=[zone],
        )
        with native_threads() as (_, cleanup):
            f1 = gs.mps.DirectSampling(gs.mps.MPSModel(primary, **kw))(
                _BIG_POS, seed=5, num_threads=1
            )
            f4 = gs.mps.DirectSampling(gs.mps.MPSModel(primary, **kw))(
                _BIG_POS, seed=5, num_threads=4
            )
        np.testing.assert_array_equal(f1, f4)
        self.assertEqual(cleanup, [1, 4])

    def test_cleanup_configuration_keeps_sparse_search_overrides(self):
        image = gs.mps.TrainingImage(
            Variable("a", [0, 1], n_neighbors=8, max_radius=2)
        )
        overrides = {"a": {"n_neighbors": 4}}
        post = gs.mps.PostProcessing(
            1, factor=2, path="same", overrides=overrides
        )
        overrides["a"]["n_neighbors"] = 2
        model = gs.mps.MPSModel(image, post_processing=post)
        resolved = model._resolved.post_ti.variable()
        self.assertIs(model.post_processing, post)
        self.assertEqual(post.passes, 1)
        self.assertEqual(post.factor, 2)
        self.assertEqual(post.path, "same")
        self.assertEqual(resolved.n_neighbors, 4)
        self.assertEqual(resolved.max_radius, 2)
        with self.assertRaisesRegex(ValueError, "not found"):
            model.post_processing = gs.mps.PostProcessing(
                2, overrides={"missing": {}}
            )
        self.assertIs(model.post_processing, post)

    def test_low_level_cleanup_override_keeps_primary_data(self):
        ti = _ti()
        rng = RNG(0).random
        other = Variable("field", np.ones(ti.shape))
        with self.assertRaisesRegex(ValueError, "keep the primary"):
            ds_simulate(
                ti,
                ti.shape,
                threshold=None,
                scan_fraction=1.0,
                rng_path=rng,
                rng_nodes=rng,
                post_processing=1,
                post_processing_variables=[other],
            )


if __name__ == "__main__":
    unittest.main()
