"""Zone construction, validation and zoned simulation."""

import unittest

import numpy as np
from mps_fixtures import ignoring

import gstools as gs
from gstools.mps import Zone
from gstools.mps.model import MPSModel
from gstools.mps.nonstationary import build_zone_selector, resolve_where
from gstools.mps.simulate import _DirectSamplingEngine
from gstools.mps.training_image import Variable
from gstools.random.rng import RNG


class TestZoneConstruction(unittest.TestCase):
    def _ti(self):
        return gs.mps.TrainingImage(
            np.random.default_rng(0).integers(0, 2, (10, 10))
        )

    def test_zone_holds_ti_and_where(self):
        ti = self._ti()
        mask = np.zeros((5, 5), dtype=bool)
        z = gs.mps.Zone(ti, where=mask)
        self.assertIs(z.ti, ti)
        np.testing.assert_array_equal(z.where, mask)

    def test_where_array_is_a_private_copy(self):
        mask = np.zeros((5, 5), dtype=bool)
        z = gs.mps.Zone(self._ti(), where=mask)
        mask[0, 0] = True
        self.assertFalse(z.where[0, 0])

    def test_non_ti_raises(self):
        with self.assertRaises(TypeError):
            gs.mps.Zone(np.zeros((5, 5)), where=np.ones((5, 5), dtype=bool))

    def test_non_boolean_where_raises(self):
        # No silent != 0 coercion of a non-boolean mask.
        with self.assertRaisesRegex(ValueError, "bool"):
            gs.mps.Zone(self._ti(), where=np.ones((5, 5), dtype=int))

    def test_callable_where_accepted(self):
        z = gs.mps.Zone(self._ti(), where=lambda x, y: x > 2)
        self.assertTrue(callable(z.where))


class TestZonatedSimulation(unittest.TestCase):
    """Zonated DS: per-zone TI substitution (M10 para [40])."""

    def _two_zone_setup(self, sg=10):
        rng = np.random.default_rng(0)
        ti_a = gs.mps.TrainingImage(
            rng.integers(0, 3, (15, 15)), n_neighbors=4
        )
        ti_b = gs.mps.TrainingImage(
            rng.integers(10, 13, (15, 15)), n_neighbors=4
        )
        gx, _ = np.meshgrid(np.arange(sg), np.arange(sg), indexing="ij")
        zone = gs.mps.Zone(ti_b, where=(gx >= sg // 2))
        model = MPSModel(ti_a, scan_fraction=0.5, zones=[zone])
        pos = [np.arange(sg, dtype=float)] * 2
        return model, pos, sg

    def test_per_zone_subset_property(self):
        # Disjoint TI value sets -> values in zone z must be a subset of TI_z
        # values. Also covers the fallback path: fallback draws must come from
        # the selected zone TI, or rare fallbacks would leak primary values.
        model, pos, sg = self._two_zone_setup()
        field = gs.mps.DirectSampling(model)(pos, seed=0)
        self.assertTrue(np.all(np.isin(field[: sg // 2], [0, 1, 2])))
        self.assertTrue(np.all(np.isin(field[sg // 2 :], [10, 11, 12])))

    def test_zone_thread_count_determinism(self):
        # Zones + rotation, varying num_threads, must produce identical output.
        rng = np.random.default_rng(1)
        ti_a = gs.mps.TrainingImage(
            rng.integers(0, 3, (15, 15)), n_neighbors=4
        )
        ti_b = gs.mps.TrainingImage(
            rng.integers(10, 13, (15, 15)), n_neighbors=4
        )
        gx, _ = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
        model = MPSModel(
            ti_a,
            scan_fraction=0.5,
            rotation=np.pi / 6,
            zones=[gs.mps.Zone(ti_b, where=(gx >= 12))],
        )
        pos = [np.arange(24, dtype=float)] * 2  # 576 nodes > 512 cutoff
        with ignoring(RuntimeWarning):  # lag collapse under the rotation
            f1 = gs.mps.DirectSampling(model)(pos, seed=5, num_threads=1)
            f4 = gs.mps.DirectSampling(model)(pos, seed=5, num_threads=4)
        np.testing.assert_array_equal(f1, f4)

    def test_overlapping_zones_raise_at_call(self):
        # Overlap must be detected at resolve time, inside __call__.
        rng = np.random.default_rng(0)
        ti = gs.mps.TrainingImage(rng.integers(0, 2, (10, 10)))
        m1 = np.zeros((6, 6), dtype=bool)
        m1[:3] = True
        m2 = np.zeros((6, 6), dtype=bool)
        m2[2:] = True
        model = MPSModel(
            ti, zones=[gs.mps.Zone(ti, where=m1), gs.mps.Zone(ti, where=m2)]
        )
        ds = gs.mps.DirectSampling(model)
        with self.assertRaisesRegex(ValueError, "overlap"):
            ds([np.arange(6, dtype=float)] * 2, seed=0)

    def test_per_zone_d_max(self):
        # Distances in each zone are normalized by that zone TI's d_max.
        rng = np.random.default_rng(0)
        ti_narrow = gs.mps.TrainingImage(
            rng.random((10, 10)), categorical=False
        )
        ti_wide = gs.mps.TrainingImage(
            rng.random((10, 10)) * 100.0, categorical=False
        )
        sel = np.zeros((6, 6), dtype=np.intp)
        sel[3:] = 1
        engine = _DirectSamplingEngine(
            MPSModel(
                ti_narrow,
                threshold=0.1,
                zones=[gs.mps.Zone(ti_wide, sel == 1)],
            ),
            (6, 6),
            RNG(0).random,
            RNG(1).random,
            zone_selector=sel,
        )
        ranges = engine._zone_inputs["ranges"]
        self.assertEqual(ranges.shape, (1, 1))
        self.assertAlmostEqual(ranges[0, 0], ti_wide.variable().d_max)
        self.assertGreater(ranges[0, 0], 10 * ti_narrow.variable().d_max)

    def test_window_zone_d_max_from_slice(self):
        # Sub-region zone: d_max comes from the slice, not the parent TI.
        data = np.zeros((10, 10))
        data[0, 0] = 100.0
        data[5:, 5:] = np.arange(25).reshape(5, 5)
        ti = gs.mps.TrainingImage(data, categorical=False)
        sel = np.zeros((4, 4), dtype=np.intp)
        sel[2:] = 1
        engine = _DirectSamplingEngine(
            MPSModel(
                ti,
                threshold=0.1,
                zones=[gs.mps.Zone(ti.window(np.s_[5:10, 5:10]), sel == 1)],
            ),
            (4, 4),
            RNG(0).random,
            RNG(1).random,
            zone_selector=sel,
        )
        self.assertEqual(engine._zone_inputs["ranges"][0, 0], 24.0)

    def test_composite_zone_ti_joint_copy(self):
        # Composite multivariate zone TI with a swapped A-channel.
        # A-values in the zone ⊆ composite A values; B-values ⊆ composite B
        # values; every zone (a, b) pair exists co-located in the composite
        # (the whole TI-cell vector is copied — joint-scan invariant).
        rng = np.random.default_rng(3)
        prim_a = rng.integers(0, 3, (15, 15))
        prim_b = rng.integers(0, 2, (15, 15))
        comp_a = rng.integers(5, 8, (15, 15))
        comp_b = rng.integers(2, 4, (15, 15))
        primary = gs.mps.TrainingImage(
            [
                Variable("a", prim_a, n_neighbors=4),
                Variable("b", prim_b, n_neighbors=4),
            ]
        )
        composite = gs.mps.TrainingImage(
            [
                Variable("a", comp_a, n_neighbors=4),
                Variable("b", comp_b, n_neighbors=4),
            ]
        )
        gx, _ = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        model = MPSModel(
            primary,
            scan_fraction=0.5,
            zones=[gs.mps.Zone(composite, where=(gx >= 4))],
        )
        out = gs.mps.DirectSampling(model)(
            [np.arange(8, dtype=float)] * 2, seed=0
        )
        za, zb = out[0][4:], out[1][4:]
        self.assertTrue(np.all(np.isin(za, [5, 6, 7])))
        self.assertTrue(np.all(np.isin(zb, [2, 3])))
        zone_pairs = set(zip(za.ravel().tolist(), zb.ravel().tolist()))
        ti_pairs = set(zip(comp_a.ravel().tolist(), comp_b.ravel().tolist()))
        self.assertTrue(zone_pairs <= ti_pairs)
        self.assertTrue(np.all(np.isin(out[0][:4], [0, 1, 2])))

    def test_zone_with_conditioning(self):
        # Conditioning honored exactly inside a zone.
        model, pos, sg = self._two_zone_setup()
        ds = gs.mps.DirectSampling(model)
        ds.set_condition([[7.0], [7.0]], [11])
        field = ds(pos, seed=0)
        self.assertEqual(int(field[7, 7]), 11)

    def test_no_zones_unchanged(self):
        # zones=[] must be bit-identical to the pre-zonation engine.
        rng = np.random.default_rng(0)
        ti = gs.mps.TrainingImage(rng.integers(0, 3, (15, 15)), n_neighbors=4)
        pos = [np.arange(8, dtype=float)] * 2
        f_plain = gs.mps.DirectSampling(MPSModel(ti, scan_fraction=0.5))(
            pos, seed=2
        )
        f_empty = gs.mps.DirectSampling(
            MPSModel(ti, scan_fraction=0.5, zones=[])
        )(pos, seed=2)
        np.testing.assert_array_equal(f_plain, f_empty)


def _primary():
    return gs.mps.TrainingImage(np.zeros((20, 20)), n_neighbors=8)


class TestZones(unittest.TestCase):
    # --- Zone construction / validation ---
    def test_zone_rejects_non_boolean_where_array(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            Zone(_primary(), where=np.zeros((20, 20), dtype=int))

    def test_zone_accepts_bool_array_and_callable(self):
        z1 = Zone(_primary(), where=np.ones((20, 20), dtype=bool))
        z2 = Zone(_primary(), where=lambda x, y: x >= 10)
        self.assertEqual(z1.ti.shape, (20, 20))
        self.assertTrue(callable(z2.where))

    # --- resolve_where ---
    def test_resolve_where_callable_and_array(self):
        gx, gy = np.meshgrid(np.arange(3.0), np.arange(3.0), indexing="ij")
        pos = (gx.ravel(), gy.ravel())
        mask = resolve_where(lambda x, y: x >= 1, (3, 3), pos)
        self.assertEqual(mask.shape, (3, 3))
        self.assertTrue(mask[0].sum() == 0 and mask[1].all())
        with self.assertRaisesRegex(ValueError, "boolean"):
            resolve_where(lambda x, y: x, (3, 3), pos)  # float, not bool

    # --- build_zone_selector: labels + overlap rejection ---
    def test_build_zone_selector_labels_and_overlap(self):
        gx, gy = np.meshgrid(np.arange(3.0), np.arange(3.0), indexing="ij")
        pos = (gx.ravel(), gy.ravel())
        za = Zone(
            gs.mps.TrainingImage(np.ones((3, 3))), where=lambda x, y: x < 1
        )
        zb = Zone(
            gs.mps.TrainingImage(np.ones((3, 3)) * 2),
            where=lambda x, y: x >= 2,
        )
        sel = build_zone_selector([za, zb], (3, 3), pos)
        np.testing.assert_array_equal(
            sel, np.array([[1, 1, 1], [0, 0, 0], [2, 2, 2]])
        )
        # overlapping regions must raise
        z_all = Zone(
            gs.mps.TrainingImage(np.ones((3, 3))), where=lambda x, y: x >= 0
        )
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_zone_selector([za, z_all], (3, 3), pos)

    # --- MPSModel._validate_zones ---
    def test_mpsmodel_rejects_zone_kind_mismatch(self):
        primary = gs.mps.TrainingImage(np.zeros((20, 20)), categorical=True)
        bad = gs.mps.TrainingImage(np.zeros((20, 20)), categorical=False)
        with self.assertRaisesRegex(ValueError, "categorical/continuous"):
            gs.mps.MPSModel(
                primary, zones=[Zone(bad, where=lambda x, y: x < 5)]
            )

    def test_mpsmodel_rejects_zone_dim_mismatch(self):
        primary = gs.mps.TrainingImage(np.zeros((20, 20)))
        bad = gs.mps.TrainingImage(np.zeros((20, 20, 20)))
        with self.assertRaisesRegex(ValueError, "dim"):
            gs.mps.MPSModel(
                primary, zones=[Zone(bad, where=np.ones((20, 20), bool))]
            )

    def test_mpsmodel_zones_default_empty_and_roundtrip(self):
        primary = _primary()
        self.assertEqual(gs.mps.MPSModel(primary).zones, [])
        z = Zone(_primary(), where=lambda x, y: x < 5)
        model = gs.mps.MPSModel(primary, zones=[z])
        self.assertEqual(model.zones, [z])

    # --- native zoned simulation ---
    def test_zoned_simulation_selects_zone_ti_per_region(self):
        primary = gs.mps.TrainingImage(np.zeros((20, 20)), n_neighbors=8)
        zone_ti = gs.mps.TrainingImage(np.ones((20, 20)), n_neighbors=8)
        z = Zone(zone_ti, where=lambda x, y: x >= 5)
        ds = gs.mps.DirectSampling(gs.mps.MPSModel(primary, zones=[z]))
        field = ds([np.arange(8, dtype=float)] * 2, seed=1)
        self.assertTrue(np.all(field[:5] == 0.0))
        self.assertTrue(np.all(field[5:] == 1.0))

    def test_zoned_simulation_differently_shaped_zone_ti_runs(self):
        primary = gs.mps.TrainingImage(np.zeros((20, 20)), n_neighbors=6)
        zone_ti = gs.mps.TrainingImage(np.ones((12, 9)), n_neighbors=6)
        z = Zone(zone_ti, where=lambda x, y: y >= 4)
        ds = gs.mps.DirectSampling(gs.mps.MPSModel(primary, zones=[z]))
        field = ds([np.arange(8, dtype=float)] * 2, seed=2)
        self.assertTrue(np.all(field[:, :4] == 0.0))
        self.assertTrue(np.all(field[:, 4:] == 1.0))

    def test_no_zone_machinery_is_bit_identical_to_plain(self):
        rng = np.random.default_rng(0)
        data = rng.integers(0, 3, (20, 20))
        pos = [np.arange(10, dtype=float)] * 2
        f_plain = gs.mps.DirectSampling(
            gs.mps.MPSModel(
                gs.mps.TrainingImage(data, n_neighbors=8), scan_fraction=0.3
            )
        )(pos, seed=4)
        f_empty = gs.mps.DirectSampling(
            gs.mps.MPSModel(
                gs.mps.TrainingImage(data, n_neighbors=8),
                scan_fraction=0.3,
                zones=[],
            )
        )(pos, seed=4)
        np.testing.assert_array_equal(f_plain, f_empty)

    def test_zoned_simulation_serial_parallel_identical_above_cutoff(self):
        primary = gs.mps.TrainingImage(np.zeros((30, 30)), n_neighbors=8)
        zone_ti = gs.mps.TrainingImage(np.ones((30, 30)), n_neighbors=8)
        pos = [np.arange(24, dtype=float)] * 2  # 576 nodes > 512 cutoff
        f1 = gs.mps.DirectSampling(
            gs.mps.MPSModel(
                primary, zones=[Zone(zone_ti, where=lambda x, y: x >= 12)]
            )
        )(pos, seed=5, num_threads=1)
        f4 = gs.mps.DirectSampling(
            gs.mps.MPSModel(
                primary, zones=[Zone(zone_ti, where=lambda x, y: x >= 12)]
            )
        )(pos, seed=5, num_threads=4)
        np.testing.assert_array_equal(f1, f4)

    def test_zoned_simulation_reports_overlap_at_call_time(self):
        primary = _primary()
        z1 = Zone(_primary(), where=lambda x, y: x >= 3)
        z2 = Zone(_primary(), where=lambda x, y: x >= 5)  # overlaps z1
        ds = gs.mps.DirectSampling(gs.mps.MPSModel(primary, zones=[z1, z2]))
        with self.assertRaisesRegex(ValueError, "overlap"):
            ds([np.arange(8, dtype=float)] * 2, seed=1)

    def test_zone_callable_grid_shape_matches_materialized_mask(self):
        ti = _primary()
        zti = gs.mps.TrainingImage(np.ones((8, 8)), n_neighbors=3)
        mask = np.indices((5, 5))[0] >= 2
        pos = [np.arange(5.0)] * 2
        fields = []
        for where in (mask, lambda x, y: mask, lambda x, y: mask.ravel()):
            model = gs.mps.MPSModel(ti, zones=[Zone(zti, where)])
            fields.append(
                gs.mps.DirectSampling(model, seed=127)(pos, store=False)
            )
        for field in fields[1:]:
            np.testing.assert_array_equal(field, fields[0])
        np.testing.assert_array_equal(fields[0], mask.astype(float))

    def test_bad_zone_callable_shape_fails_without_consuming_randomness(self):
        ti = _primary()
        zone = Zone(ti, lambda x, y: np.ones((2, 2, 2), dtype=bool))
        model = gs.mps.MPSModel(ti, zones=[zone])
        ds = gs.mps.DirectSampling(model, seed=127)
        control = gs.mps.DirectSampling(gs.mps.MPSModel(ti), seed=127)
        pos = [np.arange(5.0)] * 2
        with self.assertRaisesRegex(
            ValueError, "where callable must return shape"
        ):
            ds(pos, seed=999, store=False)
        model.zones = []
        np.testing.assert_array_equal(
            ds(pos, store=False), control(pos, store=False)
        )
        np.testing.assert_array_equal(
            ds.rng.random.uniform(size=32), control.rng.random.uniform(size=32)
        )


if __name__ == "__main__":
    unittest.main()
