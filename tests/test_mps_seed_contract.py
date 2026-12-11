"""DS SeedSequence lifecycle and mutable-conditioning regressions."""

import contextlib
import unittest
from unittest import mock

import numpy as np
from mps_fixtures import native_threads

from gstools.mps import (
    DirectSampling,
    MPSModel,
    PostProcessing,
    TrainingImage,
    Variable,
    Zone,
)
from gstools.random.rng import RNG
from gstools.random.tools import MasterRNG


def _model(**kwargs):
    ti = TrainingImage(np.indices((8, 8)).sum(axis=0) % 3, n_neighbors=4)
    return MPSModel(ti, **kwargs)


@contextlib.contextmanager
def capture_controls():
    """Observe actual acquired streams, without relying on field differences."""
    captured = []

    def simulate(model, sim_shape, rng_path, rng_nodes, **kwargs):
        rng_path, rng_nodes = kwargs["control_streams"]()
        captured.append(
            (
                rng_path.uniform(size=32),
                rng_nodes.uniform(size=32),
            )
        )
        return {var.name: np.zeros(sim_shape) for var in model.ti.variables}

    with mock.patch("gstools.mps.direct_sampling._simulate_model", simulate):
        yield captured


def _assert_same_continuation(ds, control, **kwargs):
    pos = [np.arange(5.0)] * 2
    np.testing.assert_array_equal(
        ds(pos, store=False, **kwargs), control(pos, store=False, **kwargs)
    )
    np.testing.assert_array_equal(
        ds.rng.random.uniform(size=32), control.rng.random.uniform(size=32)
    )


class TestSeedContract(unittest.TestCase):
    def test_rng_legacy_default_unchanged(self):
        """Independent legacy construction, including reseeding and child order."""
        for seed in [0, 329, 505, 19031977]:
            legacy = np.random.RandomState(seed)
            rng = RNG(seed)
            explicit = RNG(seed, seed_sequence=False)
            for _ in range(4):
                child = legacy.randint(1, 2**16)
                expected = np.random.RandomState(child).normal(size=16)
                np.testing.assert_array_equal(
                    rng.random.normal(size=16), expected
                )
                np.testing.assert_array_equal(
                    explicit.random.normal(size=16), expected
                )
            rng.seed = seed
            np.testing.assert_array_equal(
                rng.random.uniform(size=16), RNG(seed).random.uniform(size=16)
            )

    def test_rng_seed_sequence_matches_reference_construction(self):
        for seed in [0, 329, 505, 2**63 + 1, 2**128 + 7]:
            with self.subTest(seed=seed):
                master = np.random.SeedSequence(seed)
                rng = RNG(seed, seed_sequence=True)
                for _ in range(4):
                    expected = np.random.RandomState(
                        np.random.MT19937(master.spawn(1)[0])
                    )
                    np.testing.assert_array_equal(
                        rng.random.uniform(size=32), expected.uniform(size=32)
                    )
                rng.seed = seed
                np.testing.assert_array_equal(
                    rng.random.uniform(size=32),
                    RNG(seed, seed_sequence=True).random.uniform(size=32),
                )

    def test_seed_diversity_regression_and_prefix_fingerprints(self):
        self.assertTrue(MasterRNG(329)() == MasterRNG(505)() == 7050)
        seeds = list(range(256)) + [329, 505, 2**63 + 1, 2**128 + 7]
        fingerprints = [
            RNG(seed, seed_sequence=True).random.bytes(64) for seed in seeds
        ]
        # A bounded regression against the old mapping, not proof of independence.
        self.assertEqual(len(set(fingerprints)), len(seeds))

    def test_explicit_controls_independent_of_master(self):
        for control in ["path_seed", "node_seed"]:
            with self.subTest(control=control), capture_controls() as captured:
                ds = DirectSampling(_model(), seed=1)
                for seed in [1, 200, 2**64 + 1]:
                    ds([np.arange(4)] * 2, seed=seed, **{control: 329})
                fixed_role = 0 if control == "path_seed" else 1
                for controls in captured[1:]:
                    np.testing.assert_array_equal(
                        controls[fixed_role], captured[0][fixed_role]
                    )
                self.assertFalse(
                    np.array_equal(
                        captured[0][1 - fixed_role],
                        captured[1][1 - fixed_role],
                    )
                )

    def test_explicit_role_controls_and_equal_seed_contract(self):
        with capture_controls() as captured:
            ds = DirectSampling(_model(), seed=1)
            for path_seed, node_seed in [(7, 9), (7, 11), (13, 11), (7, 7)]:
                ds(
                    [np.arange(4)] * 2,
                    path_seed=path_seed,
                    node_seed=node_seed,
                )
            np.testing.assert_array_equal(captured[0][0], captured[1][0])
            np.testing.assert_array_equal(captured[1][1], captured[2][1])
            np.testing.assert_array_equal(captured[3][0], captured[3][1])
            self.assertEqual(ds.rng._master_rng._ss.n_children_spawned, 0)

    def test_master_continuation_reseeding_and_none_reset(self):
        with capture_controls() as captured:
            ds = DirectSampling(_model(), seed=329)
            ds([np.arange(4)] * 2)
            first_master = ds.rng._master_rng
            ds(seed=np.nan)
            self.assertIs(ds.rng._master_rng, first_master)
            expected = RNG(329, seed_sequence=True)
            for controls in captured:
                for role in controls:
                    np.testing.assert_array_equal(
                        role, expected.random.uniform(size=32)
                    )
            ds(seed=329)
            for actual, first in zip(captured[-1], captured[0]):
                np.testing.assert_array_equal(actual, first)
            previous = ds.rng._master_rng
            ds(seed=None)
            self.assertIsNot(ds.rng._master_rng, previous)
            self.assertIsNone(ds.rng.seed)
            self.assertEqual(ds.rng._master_rng._ss.n_children_spawned, 2)

    def test_unset_role_seeds_derive_two_master_children(self):
        for unset in [None, np.nan]:
            with self.subTest(unset=unset), capture_controls():
                ds = DirectSampling(_model(), seed=1)
                ds([np.arange(4)] * 2, path_seed=unset, node_seed=unset)
                self.assertEqual(ds.rng._master_rng._ss.n_children_spawned, 2)

    def test_seeded_raw_fields_reproduce_with_cleanup_and_threads(self):
        for scan_path, cleanup, path in [
            ("random", False, "random"),
            ("random", True, "sequential"),
            ("random", True, "explicit"),
            ("sequential", True, "random"),
            ("sequential", False, "sequential"),
            ("sequential", False, "explicit"),
        ]:
            with self.subTest(scan_path=scan_path, cleanup=cleanup, path=path):
                model = _model(
                    scan_path=scan_path,
                    post_processing=PostProcessing(1, path="random")
                    if cleanup
                    else None,
                )
                where = np.zeros((24, 24), dtype=bool)
                where[12:] = True
                model.zones = [Zone(model.ti, where=where)]
                ds = DirectSampling(model, seed=7)
                ds.set_condition([[0], [0]], [1])
                order = path
                if path == "explicit":
                    order = np.indices((24, 24)).reshape(2, -1).T
                outputs = [
                    ds(
                        [np.arange(24)] * 2,
                        seed=13,
                        path_seed=29,
                        node_seed=505,
                        path=order,
                        num_threads=threads,
                        post_process=False,
                        store=False,
                    )
                    for threads in [1, 4]
                ]
                np.testing.assert_array_equal(*outputs)
                self.assertEqual(outputs[0][0, 0], 1)

    def test_omitted_cleanup_matches_explicit_none_and_draw_state(self):
        one = DirectSampling(_model(), seed=7)
        two = DirectSampling(_model(post_processing=None), seed=7)
        np.testing.assert_array_equal(
            one([np.arange(8)] * 2, post_process=False),
            two([np.arange(8)] * 2, post_process=False),
        )
        np.testing.assert_array_equal(
            one.rng.random.uniform(size=32), two.rng.random.uniform(size=32)
        )

    def test_mutated_cleanup_penalty_rechecked_before_rng(self):
        for code in [-1, 0.5, 2]:
            with self.subTest(code=code):
                ti = TrainingImage(
                    np.indices((4, 4)).sum(axis=0) % 2, n_neighbors=2
                )
                model = MPSModel(ti)
                ds = DirectSampling(model, seed=7)
                ds.set_condition([[0], [0]], [code])
                model.post_processing = PostProcessing(
                    1,
                    overrides={"field": {"penalty_matrix": [[0, 1], [1, 0]]}},
                )
                state = ds.rng._master_rng
                original = ds._cond_val.copy()
                with self.assertRaisesRegex(ValueError, "conditioning code"):
                    ds([np.arange(4)] * 2)
                self.assertIs(ds.rng._master_rng, state)
                self.assertEqual(state._ss.n_children_spawned, 0)
                np.testing.assert_array_equal(ds._cond_val, original)
                model.post_processing = None
                field = ds(post_process=False)
                self.assertEqual(field[0, 0], code)

    def test_mutated_cleanup_penalty_multivariate_missingness(self):
        data = np.indices((4, 4)).sum(axis=0) % 2
        ti = TrainingImage([Variable("a", data), Variable("b", data)])
        model = MPSModel(ti)
        ds = DirectSampling(model, seed=7)
        ds.set_condition(
            [[0, 1], [0, 1]], {"a": [2, np.nan], "b": [np.nan, 1]}
        )
        model.post_processing = PostProcessing(
            1, overrides={"a": {"penalty_matrix": [[0, 1], [1, 0]]}}
        )
        with self.assertRaisesRegex(ValueError, "conditioning code"):
            ds([np.arange(4)] * 2)
        self.assertEqual(ds.rng._master_rng._ss.n_children_spawned, 0)
        ds.set_condition(
            [[0, 1], [0, 1]], {"a": [1, np.nan], "b": [np.nan, 1]}
        )
        result = ds(post_process=False)
        self.assertEqual(result[0][0, 0], 1)
        self.assertEqual(result[1][1, 1], 1)

    def test_parallel_seed_contract_zones_mask_partial_conditioning(self):
        data = np.indices((30, 30)).sum(axis=0) % 2
        ti = TrainingImage(
            [
                Variable("facies", data, n_neighbors=4),
                Variable(
                    "value",
                    data * 2.0,
                    categorical=False,
                    n_neighbors=6,
                    max_radius=3.0,
                ),
            ]
        )
        mask = np.ones((26, 26), dtype=bool)
        mask[0] = False
        zone = np.indices((26, 26))[0] > 12
        model = MPSModel(
            ti,
            zones=[Zone(ti, zone)],
            post_processing=PostProcessing(1, mask=mask, path="random"),
        )
        ds = DirectSampling(model)
        ds.set_condition(
            [[0, 1, 2], [0, 1, 2]],
            {"facies": [1, np.nan, 0], "value": [np.nan, 2, 0]},
        )
        with native_threads() as (main, cleanup):
            outputs = [
                ds(
                    [np.arange(26)] * 2,
                    seed=7,
                    path_seed=19,
                    node_seed=505,
                    num_threads=threads,
                    post_process=False,
                    store=False,
                )
                for threads in [1, 4]
            ]
        for first, second in zip(*outputs):
            np.testing.assert_array_equal(first, second)
        self.assertEqual(outputs[0][0][0, 0], 1)
        self.assertEqual(outputs[0][1][1, 1], 2)
        self.assertEqual(tuple(field[2, 2] for field in outputs[0]), (0, 0))
        self.assertTrue(np.isin(outputs[0][0], [0, 1]).all())
        self.assertTrue(np.isin(outputs[0][1], [0, 2]).all())
        self.assertEqual(main, [1, 4])
        self.assertEqual(cleanup, [1, 4])

    def test_infinite_condition_rejected_transactionally(self):
        for multivariate in [False, True]:
            with self.subTest(multivariate=multivariate):
                ti = (
                    TrainingImage(
                        [
                            Variable("a", np.zeros((3, 3))),
                            Variable("b", np.ones((3, 3))),
                        ]
                    )
                    if multivariate
                    else TrainingImage(np.zeros((3, 3)))
                )
                ds = DirectSampling(MPSModel(ti), seed=7)
                valid = {"a": [1], "b": [np.nan]} if multivariate else [1]
                ds.set_condition([[0], [0]], valid)
                previous = ds._cond_val
                invalid = (
                    {"a": [np.inf], "b": [np.nan]}
                    if multivariate
                    else [np.inf]
                )
                with self.assertRaisesRegex(ValueError, "infinity"):
                    ds.set_condition([[1], [1]], invalid)
                self.assertIs(ds._cond_val, previous)

    def test_lossy_integer_condition_rejected(self):
        for categorical in [False, True]:
            with self.subTest(categorical=categorical):
                ti = TrainingImage(np.zeros((3, 3)), categorical=categorical)
                ds = DirectSampling(MPSModel(ti))
                with self.assertRaisesRegex(
                    ValueError, "not exactly representable"
                ):
                    ds.set_condition(
                        [[0], [0]], np.array([2**60 + 3], dtype=np.int64)
                    )

    def test_index_space_warning(self):
        for axes, message in [
            ([np.array([0, 1, 3]), np.arange(3)], "not uniformly spaced"),
            ([np.arange(3), np.arange(3) * 2], "unequal spacing"),
        ]:
            with self.subTest(axes=axes, message=message):
                with self.assertWarnsRegex(UserWarning, message):
                    DirectSampling(_model(), seed=7)(axes, store=False)

    def test_seed_controls_validate_before_acquiring_rng(self):
        for value in [-1, 1.25, np.inf, "7", [7], 1 + 0j]:
            with self.subTest(value=value):
                model = _model()
                with self.assertRaisesRegex((TypeError, ValueError), "seed"):
                    DirectSampling(model, seed=value)
                ds = DirectSampling(model, seed=7)
                control = DirectSampling(model, seed=7)
                pos = [np.arange(4)] * 2
                for role in ("seed", "path_seed", "node_seed"):
                    with self.assertRaisesRegex((TypeError, ValueError), role):
                        ds(pos, **{"seed": 99, role: value}, store=False)
                np.testing.assert_array_equal(
                    ds(pos, store=False), control(pos, store=False)
                )

    def test_clearing_conditioning_restores_unconditional_realization(self):
        ds = DirectSampling(_model(), seed=127)
        control = DirectSampling(_model(), seed=127)
        with self.assertWarnsRegex(UserWarning, "cannot be reproduced"):
            ds.set_condition([[0], [0]], [9])
        ds.set_condition(None, None)
        _assert_same_continuation(ds, control, post_process=False)

    def test_incompatible_ti_dimension_fails_without_consuming_randomness(
        self,
    ):
        model = _model()
        ti = model.ti
        ds = DirectSampling(model, seed=127)
        control = DirectSampling(_model(), seed=127)
        model.ti = TrainingImage(np.zeros((3, 3, 3)))
        with self.assertRaisesRegex(ValueError, "replacement TI dimension"):
            ds([np.arange(5.0)] * 2, seed=999, store=False)
        model.ti = ti
        _assert_same_continuation(ds, control)

    def test_integral_float_paths_match_integer_paths(self):
        for cleanup in [False, True]:
            with self.subTest(cleanup=cleanup):
                path = np.argwhere(np.ones((5, 5), dtype=bool))
                results = []
                for order in (path, path.astype(float)):
                    model = _model(
                        post_processing=PostProcessing(1, path=order)
                        if cleanup
                        else None
                    )
                    ds = DirectSampling(model, seed=127)
                    results.append(
                        ds(
                            [np.arange(5.0)] * 2,
                            path="random" if cleanup else order,
                            store=False,
                        )
                    )
                np.testing.assert_array_equal(*results)

    def test_fractional_paths_fail_without_consuming_randomness(self):
        for cleanup in [False, True]:
            with self.subTest(cleanup=cleanup):
                path = np.argwhere(np.ones((5, 5), dtype=bool))
                invalid = path.astype(float)
                invalid[0, 0] = 0.25
                model = _model(
                    post_processing=PostProcessing(1, path=invalid)
                    if cleanup
                    else None
                )
                control_model = _model(
                    post_processing=PostProcessing(1, path=path)
                    if cleanup
                    else None
                )
                ds = DirectSampling(model, seed=127)
                control = DirectSampling(control_model, seed=127)
                with self.assertRaisesRegex(ValueError, "integer coordinates"):
                    ds(
                        [np.arange(5.0)] * 2,
                        path="random" if cleanup else invalid,
                        seed=999,
                        store=False,
                    )
                if cleanup:
                    model.post_processing = PostProcessing(1, path=path)
                _assert_same_continuation(
                    ds, control, path="random" if cleanup else path
                )


if __name__ == "__main__":
    unittest.main()
