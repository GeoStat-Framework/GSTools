"""True active-domain contracts: inactive nodes are neither targets nor data."""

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
from gstools.mps import simulate as engine


def ti():
    y, x = np.indices((16, 16))
    return TrainingImage(
        ((x // 3 + y // 4) % 3).astype(float),
        categorical=True,
        n_neighbors=8,
        max_radius=4,
    )


def simulate(
    mask, threads=1, cleanup=0, path="random", rotation=None, zones=None
):
    ds = DirectSampling(
        MPSModel(
            ti(),
            threshold=0.05,
            scan_fraction=0.3,
            active_mask=mask,
            post_processing=PostProcessing(cleanup) if cleanup else None,
            rotation=rotation,
            zones=zones,
        ),
        seed=182,
    )
    return ds(
        [np.arange(float(n)) for n in mask.shape],
        num_threads=threads,
        path=path,
        store=False,
    )


class TestActiveMask(unittest.TestCase):
    def test_irregular_mask_serial_parallel_and_cleanup(self):
        for cleanup in [0, 1, 2]:
            with self.subTest(cleanup=cleanup):
                mask = np.ones((30, 30), bool)
                mask[8:17, 9:18] = False
                mask[:4, :] = False
                a = simulate(mask, 1, cleanup)
                b = simulate(mask, 4, cleanup)
                np.testing.assert_array_equal(a, b)
                self.assertTrue(np.isnan(a[~mask]).all())
                self.assertTrue(np.isin(a[mask], [0, 1, 2]).all())

    def test_all_true_mask_is_exactly_legacy(self):
        for cleanup in [0, 1]:
            with self.subTest(cleanup=cleanup):
                mask = np.ones((26, 26), bool)
                a = simulate(mask, 4, cleanup)
                ds = DirectSampling(
                    MPSModel(
                        ti(),
                        threshold=0.05,
                        scan_fraction=0.3,
                        post_processing=PostProcessing(cleanup)
                        if cleanup
                        else None,
                    ),
                    seed=182,
                )
                b = ds(
                    [np.arange(26.0), np.arange(26.0)],
                    num_threads=4,
                    store=False,
                )
                np.testing.assert_array_equal(a, b)

    def test_masked_rectangle_equals_cropped_reference(self):
        mask = np.zeros((12, 14), bool)
        mask[2:10, 3:11] = True
        padded = simulate(mask, path="sequential")
        cropped = simulate(np.ones((8, 8), bool), path="sequential")
        np.testing.assert_array_equal(padded[2:10, 3:11], cropped)

    def test_empty_mask_is_all_nan_with_cleanup(self):
        self.assertTrue(np.isnan(simulate(np.zeros((8, 8), bool), 4, 2)).all())

    def test_condition_outside_mask_fails_before_rng_acquisition(self):
        mask = np.ones((10, 10), bool)
        mask[1, 1] = False
        ds = DirectSampling(MPSModel(ti(), active_mask=mask), seed=10)
        ds.set_condition([[1.0], [1.0]], [2.0])
        with self.assertRaisesRegex(ValueError, "outside active_mask"):
            ds([np.arange(10.0), np.arange(10.0)], store=False)
        ds.set_condition([[2.0], [2.0]], [1.0])
        a = ds([np.arange(10.0), np.arange(10.0)], store=False)
        other = DirectSampling(MPSModel(ti(), active_mask=mask), seed=10)
        other.set_condition([[2.0], [2.0]], [1.0])
        np.testing.assert_array_equal(
            a, other([np.arange(10.0), np.arange(10.0)], store=False)
        )
        self.assertEqual(a[2, 2], 1)

    def test_invalid_masks_and_mutation_are_checked(self):
        with self.assertRaisesRegex(TypeError, "boolean"):
            MPSModel(ti(), active_mask=np.ones((10, 10), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "shape"):
            ds = DirectSampling(
                MPSModel(ti(), active_mask=np.ones((2, 2), bool))
            )
            ds([np.arange(10.0), np.arange(10.0)])
        source = np.ones((10, 10), bool)
        model = MPSModel(ti(), active_mask=source)
        source[:] = False
        self.assertTrue(model.active_mask.all())  # caller array is snapshotted
        model.active_mask = np.zeros((10, 10), bool)
        self.assertFalse(model.active_mask.any())

    def test_multivariate_partial_conditions_zones_and_rotation(self):
        base = ti().data
        image = TrainingImage(
            [
                Variable("a", base, categorical=True, n_neighbors=6),
                Variable("b", 2 * base, categorical=False, n_neighbors=4),
            ]
        )
        mask = np.ones((24, 24), bool)
        mask[8:12, 8:12] = False
        zone_mask = np.zeros((24, 24), bool)
        zone_mask[:, 12:] = True
        model = MPSModel(
            image,
            active_mask=mask,
            rotation=0.15,
            zones=[Zone(image, zone_mask)],
            post_processing=PostProcessing(1),
            scan_fraction=0.2,
        )
        ds = DirectSampling(model, seed=5)
        ds.set_condition([[2.0], [3.0]], {"a": [2.0], "b": [np.nan]})
        with native_threads() as (main, cleanup):
            a = ds(
                [np.arange(24.0), np.arange(24.0)],
                num_threads=1,
                seed=5,
                store=False,
            )
            b = ds(
                [np.arange(24.0), np.arange(24.0)],
                num_threads=4,
                seed=5,
                store=False,
            )
        for first, second in zip(a, b):
            np.testing.assert_array_equal(first, second)
            self.assertTrue(np.isnan(first[~mask]).all())
        self.assertEqual(a[0][2, 3], 2)
        self.assertTrue(main == cleanup == [1, 4])

    def test_explicit_path_cannot_omit_active_nodes_and_drops_inactive_extras(
        self,
    ):
        mask = np.zeros((5, 5), bool)
        mask[1:4, 1:4] = True
        whole = np.indices(mask.shape).reshape(2, -1).T
        a = simulate(mask, path=whole)
        np.testing.assert_array_equal(
            a, simulate(mask, path=whole[mask.ravel()])
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            simulate(mask, path=whole[mask.ravel()][:-1])

    def test_native_mask_validation_without_interpreter_abort(self):
        native = engine._mps_simulate_gsc
        for mask in (
            np.array([2], np.uint8),
            np.array([], np.uint8),
            np.array([0], np.uint8),
        ):

            def invalid_native(*args, **kwargs):
                kwargs["grid"] = dict(kwargs["grid"], active_mask=mask)
                return native(*args, **kwargs)

            with mock.patch.object(
                engine, "_mps_simulate_gsc", invalid_native
            ), self.assertRaisesRegex(ValueError, "active|inactive"):
                DirectSampling(MPSModel(ti()), seed=1)(
                    [np.arange(1.0), np.arange(1.0)], store=False
                )

    def test_3d_mask_and_disconnected_islands(self):
        coords = np.indices((6, 6, 6))
        image = TrainingImage(
            (coords.sum(axis=0) % 2).astype(float),
            categorical=True,
            n_neighbors=6,
            max_radius=2,
        )
        mask = np.zeros((12, 12, 12), bool)
        mask[:5, :5, :5] = True
        mask[7:, 7:, 7:] = True
        model = MPSModel(
            image,
            active_mask=mask,
            post_processing=PostProcessing(1),
            scan_fraction=0.2,
        )
        ds = DirectSampling(model, seed=31)
        a = ds([np.arange(12.0)] * 3, num_threads=1, seed=31, store=False)
        b = ds([np.arange(12.0)] * 3, num_threads=4, seed=31, store=False)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(
            np.isnan(a[~mask]).all() and np.isfinite(a[mask]).all()
        )

    def test_continuous_masked_cleanup_uses_parallel_workers(self):
        for distance in ["l1", "l2", "l3.5", "variation", "variation1.5"]:
            with self.subTest(distance=distance):
                rng = np.random.default_rng(100)
                mask = np.ones((26, 26), dtype=bool)
                mask[0, :] = mask[:, 0] = False
                image = TrainingImage(
                    rng.random((18, 18)),
                    categorical=False,
                    distance=distance,
                    n_neighbors=8,
                    max_radius=4,
                )
                ds = DirectSampling(
                    MPSModel(
                        image,
                        scan_fraction=0.35,
                        post_processing=PostProcessing(1),
                        active_mask=mask,
                    )
                )
                ds.set_condition([[1], [1]], [0.7])
                with native_threads() as (main, cleanup):
                    serial, parallel = [
                        ds(
                            [np.arange(26)] * 2,
                            seed=12,
                            num_threads=t,
                            store=False,
                        )
                        for t in (1, 4)
                    ]
                self.assertTrue(main == cleanup == [1, 4])
                np.testing.assert_array_equal(serial, parallel)
                self.assertTrue(np.isnan(serial[~mask]).all())
                self.assertEqual(serial[1, 1], 0.7)

    def test_all_missing_conditions_outside_mask_are_ignored(self):
        image = TrainingImage(
            [
                Variable("a", ti().data),
                Variable("b", ti().data),
            ]
        )
        mask = np.ones((3, 3), dtype=bool)
        mask[0, 0] = False
        ds = DirectSampling(MPSModel(image, active_mask=mask))
        ds.set_condition(
            [[0, 1], [0, 1]], {"a": [np.nan, 9.0], "b": [np.nan, np.nan]}
        )
        result = ds([np.arange(3)] * 2, seed=12, store=False)
        self.assertTrue(all(np.isnan(field[0, 0]) for field in result))
        self.assertEqual(result[0][1, 1], 9.0)
        self.assertTrue(np.isfinite(result[1][1, 1]))
        ds.set_condition([[0], [0]], {"a": [np.nan], "b": [9.0]})
        with self.assertRaisesRegex(ValueError, "outside active_mask"):
            ds([np.arange(3)] * 2, seed=12, store=False)


if __name__ == "__main__":
    unittest.main()
