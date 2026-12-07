"""
This is the unittest of local (moving-neighborhood) kriging, i.e. the
kriging classes with a given local_radius. It mirrors test_krige.py.
"""

import unittest
from unittest import mock

import numpy as np

import gstools as gs
import gstools.krige.base as krige_base


def trend(*xyz):
    return xyz[0]


class TestLocalKrige(unittest.TestCase):
    def setUp(self):
        # GSTools-Core's local kriging currently only supports these
        # covariance models (see krige.local._cov_model_to_json / the
        # Rust CovModelSpec)
        self.cov_models = [gs.Gaussian, gs.Exponential]
        self.dims = range(1, 4)
        self.data = np.array(
            [
                [0.3, 1.2, 0.5, 0.47],
                [1.9, 0.6, 1.0, 0.56],
                [1.1, 3.2, 1.5, 0.74],
                [3.3, 4.4, 2.0, 1.47],
                [4.7, 3.8, 2.5, 1.74],
            ]
        )
        # x, y, z components for the condition position
        self.cond_pos = (self.data[:, 0], self.data[:, 1], self.data[:, 2])
        # condition values
        self.cond_val = self.data[:, 3]
        self.cond_err = np.array([0.01, 0.0, 0.1, 0.05, 0])
        # the arithmetic mean of the conditions
        self.mean = np.mean(self.cond_val)
        # a moderate grid: unlike global kriging, local kriging solves one
        # small system per target point
        self.x = np.linspace(0, 5, 11)
        self.y = np.linspace(0, 6, 13)
        self.z = np.linspace(0, 7, 15)
        self.pos = (self.x, self.y, self.z)
        self.grids = [self.x]
        self.grids.append(np.meshgrid(self.x, self.y, indexing="ij"))
        self.grids.append(np.meshgrid(self.x, self.y, self.z, indexing="ij"))
        self.grid_shape = [11, 13, 15]
        # a radius spanning the whole domain: every conditioning point is
        # then a "neighbor" of every target point, so local kriging
        # should reproduce the corresponding global kriging result (up
        # to solver round-off, since the local solver does a direct solve
        # instead of using a pseudo-inverse)
        self.big_radius = 1e3

    def _check(self, local_krige, global_krige, dim):
        """Shared checks for local kriging against global kriging."""
        # structured and unstructured evaluation have to agree
        field_1, __ = local_krige.unstructured(self.grids[dim - 1])
        field_1 = field_1.reshape(self.grid_shape[:dim])
        field_2, __ = local_krige.structured(self.pos[:dim])
        self.assertAlmostEqual(
            np.max(np.abs(field_1 - field_2)), 0.0, places=2
        )
        # with a radius spanning the whole domain, local kriging has to
        # match global kriging
        field_g, __ = global_krige.unstructured(self.grids[dim - 1])
        field_g = field_g.reshape(self.grid_shape[:dim])
        np.testing.assert_allclose(field_1, field_g, atol=1e-6)
        # both reproduce the conditioning values themselves
        field_cond, __ = local_krige.unstructured(self.cond_pos[:dim])
        for i, val in enumerate(self.cond_val):
            self.assertAlmostEqual(field_cond[i], val, places=2)

    def test_simple(self):
        for Model in self.cov_models:
            for dim in self.dims:
                model = Model(
                    dim=dim,
                    var=2,
                    len_scale=2,
                    anis=[0.9, 0.8],
                    angles=[2, 1, 0.5],
                )
                simple = gs.krige.Simple(
                    model, self.cond_pos[:dim], self.cond_val, self.mean
                )
                local_simple = gs.krige.Simple(
                    model,
                    self.cond_pos[:dim],
                    self.cond_val,
                    self.mean,
                    local_radius=self.big_radius,
                )
                self._check(local_simple, simple, dim)

    def test_ordinary(self):
        for trend_func in [None, trend]:
            for Model in self.cov_models:
                for dim in self.dims:
                    model = Model(
                        dim=dim,
                        var=5,
                        len_scale=10,
                        anis=[0.9, 0.8],
                        angles=[2, 1, 0.5],
                    )
                    ordinary = gs.krige.Ordinary(
                        model,
                        self.cond_pos[:dim],
                        self.cond_val,
                        trend=trend_func,
                    )
                    local_ordinary = gs.krige.Ordinary(
                        model,
                        self.cond_pos[:dim],
                        self.cond_val,
                        trend=trend_func,
                        local_radius=self.big_radius,
                    )
                    self._check(local_ordinary, ordinary, dim)

    def test_universal(self):
        # "quadratic" -> too few conditioning points
        for drift in ["linear", 0, 1, trend]:
            for Model in self.cov_models:
                for dim in self.dims:
                    model = Model(
                        dim=dim,
                        var=2,
                        len_scale=10,
                        anis=[0.9, 0.8],
                        angles=[2, 1, 0.5],
                    )
                    universal = gs.krige.Universal(
                        model, self.cond_pos[:dim], self.cond_val, drift
                    )
                    local_universal = gs.krige.Universal(
                        model,
                        self.cond_pos[:dim],
                        self.cond_val,
                        drift,
                        local_radius=self.big_radius,
                    )
                    self._check(local_universal, universal, dim)

    def test_detrended(self):
        for Model in self.cov_models:
            for dim in self.dims:
                model = Model(
                    dim=dim,
                    var=2,
                    len_scale=10,
                    anis=[0.5, 0.2],
                    angles=[0.4, 0.2, 0.1],
                )
                detrended = gs.krige.Detrended(
                    model, self.cond_pos[:dim], self.cond_val, trend
                )
                local_detrended = gs.krige.Detrended(
                    model,
                    self.cond_pos[:dim],
                    self.cond_val,
                    trend,
                    local_radius=self.big_radius,
                )
                self._check(local_detrended, detrended, dim)

    def test_extdrift(self):
        rng = np.random.RandomState(42)
        for dim in self.dims:
            cond_drift = rng.normal(size=len(self.cond_val))
            target_drift = rng.normal(size=int(np.prod(self.grid_shape[:dim])))
            for Model in self.cov_models:
                model = Model(
                    dim=dim,
                    var=2,
                    len_scale=10,
                    anis=[0.5, 0.2],
                    angles=[0.4, 0.2, 0.1],
                )
                extdrift = gs.krige.ExtDrift(
                    model, self.cond_pos[:dim], self.cond_val, cond_drift
                )
                local_extdrift = gs.krige.ExtDrift(
                    model,
                    self.cond_pos[:dim],
                    self.cond_val,
                    cond_drift,
                    local_radius=self.big_radius,
                )
                field_1, __ = local_extdrift.unstructured(
                    self.grids[dim - 1], ext_drift=target_drift
                )
                field_1 = field_1.reshape(self.grid_shape[:dim])
                field_2, __ = local_extdrift.structured(
                    self.pos[:dim], ext_drift=target_drift
                )
                self.assertAlmostEqual(
                    np.max(np.abs(field_1 - field_2)), 0.0, places=2
                )
                field_g, __ = extdrift.unstructured(
                    self.grids[dim - 1], ext_drift=target_drift
                )
                field_g = field_g.reshape(self.grid_shape[:dim])
                np.testing.assert_allclose(field_1, field_g, atol=1e-6)
                field_cond, __ = local_extdrift.unstructured(
                    self.cond_pos[:dim], ext_drift=cond_drift
                )
                for i, val in enumerate(self.cond_val):
                    self.assertAlmostEqual(field_cond[i], val, places=2)

    def test_error(self):
        for Model in self.cov_models:
            for dim in self.dims:
                model = Model(
                    dim=dim,
                    var=5,
                    len_scale=10,
                    nugget=0.1,
                    anis=[0.9, 0.8],
                    angles=[2, 1, 0.5],
                )
                ordinary = gs.krige.Ordinary(
                    model,
                    self.cond_pos[:dim],
                    self.cond_val,
                    exact=False,
                    cond_err=self.cond_err,
                    local_radius=self.big_radius,
                )
                __, err = ordinary(self.cond_pos[:dim])
                # when the given measurement error is 0, the kriging-var
                # should equal the nugget of the model
                self.assertAlmostEqual(err[1], model.nugget, places=2)
                self.assertAlmostEqual(err[4], model.nugget, places=2)

    def test_raise(self):
        # no cond_pos/cond_val given
        with self.assertRaises(ValueError):
            gs.krige.Krige(gs.Stable(), None, None, local_radius=1.0)
        # local_radius has to be positive and finite
        for radius in [0, -1.0, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                gs.krige.Krige(
                    gs.Gaussian(dim=3),
                    self.cond_pos,
                    self.cond_val,
                    local_radius=radius,
                )
        # local_radius is keyword only
        with self.assertRaises(TypeError):
            gs.krige.Detrended(
                *(gs.Gaussian(dim=3), self.cond_pos, self.cond_val, trend),
                *(False, "nugget", True, "pinv", False, 1.0),
            )
        # unsupported covariance model
        krige = gs.krige.Ordinary(
            gs.Stable(dim=3), self.cond_pos, self.cond_val, local_radius=1.0
        )
        self.assertRaises(NotImplementedError, krige, self.cond_pos)

    def test_no_neighbors_gives_nan(self):
        # a target point far outside of local_radius has no neighbors at
        # all: NaN (not an error), counted in the stats as "n_skipped"
        model = gs.Gaussian(dim=2, var=1, len_scale=1)
        local = gs.krige.Ordinary(
            model, self.cond_pos[:2], self.cond_val, local_radius=1e-3
        )
        field, var, stats = local(
            (
                [100.0, self.cond_pos[0][0]],
                [100.0, self.cond_pos[1][0]],
            ),
            return_stats=True,
        )
        self.assertTrue(np.isnan(field[0]) and np.isnan(var[0]))
        self.assertTrue(np.isfinite(field[1]) and np.isfinite(var[1]))
        self.assertEqual(stats["n_skipped"], 1)

    def test_smaller_radius_gives_similar_result(self):
        # a denser, random conditioning setup: with a small radius only a
        # few neighbors enter each local system, so the result differs
        # from the global one -- but that difference should shrink
        # monotonically as the radius grows, and vanish once the radius
        # spans the whole domain
        rng = np.random.RandomState(2)
        cond_pos = (rng.uniform(0, 20, 60), rng.uniform(0, 20, 60))
        cond_val = rng.normal(size=60) + 0.05 * cond_pos[0]
        target_pos = (rng.uniform(2, 18, 25), rng.uniform(2, 18, 25))

        model = gs.Gaussian(dim=2, var=1.5, len_scale=4, nugget=0.05)
        ordinary = gs.krige.Ordinary(model, cond_pos, cond_val)
        field_g, __ = ordinary.unstructured(target_pos)

        prev_diff = np.inf
        for radius in [5.0, 8.0, 12.0, self.big_radius]:
            local = gs.krige.Ordinary(
                model, cond_pos, cond_val, local_radius=radius
            )
            field_l, __ = local.unstructured(target_pos)
            diff = np.max(np.abs(field_l - field_g))
            corr = np.corrcoef(field_l, field_g)[0, 1]
            # results should get closer to the global one (or at least
            # not get worse) as the radius grows
            self.assertLessEqual(diff, prev_diff + 1e-8)
            self.assertGreater(corr, 0.9)
            prev_diff = diff
        # with a radius spanning the whole domain, it should match closely
        self.assertAlmostEqual(prev_diff, 0.0, places=4)

    def test_non_finite_cond_pos_raises(self):
        model = gs.Gaussian(dim=2, var=1, len_scale=1)
        cond_pos = (self.cond_pos[0].copy(), self.cond_pos[1])
        cond_pos[0][2] = np.nan
        with self.assertRaises(ValueError):
            gs.krige.Ordinary(model, cond_pos, self.cond_val, local_radius=1.0)

    def _ordinary(self, **kwargs):
        model = gs.Exponential(dim=2, var=2, len_scale=3, nugget=0.1)
        return gs.krige.Ordinary(
            model, self.cond_pos[:2], self.cond_val, **kwargs
        )

    def test_mode_specific_args(self):
        local = self._ordinary(local_radius=3.0)
        self.assertRaises(ValueError, local, self.cond_pos[:2], chunk_size=2)
        self.assertRaises(
            NotImplementedError, local, self.cond_pos[:2], only_mean=True
        )
        self.assertRaises(NotImplementedError, local.get_mean)
        glob = self._ordinary()
        self.assertRaises(ValueError, glob, self.cond_pos[:2], min_neighbors=2)
        self.assertRaises(ValueError, glob, self.cond_pos[:2], num_threads=1)
        self.assertRaises(
            ValueError, glob, self.cond_pos[:2], return_stats=True
        )
        # nothing was changed by the failed calls
        self.assertIsNone(local.pos)
        self.assertIsNone(glob.pos)
        self.assertIsNotNone(glob.get_mean())

    def test_default_is_global(self):
        krige = self._ordinary()
        self.assertFalse(krige.is_local)
        self.assertFalse(krige.is_multi)
        self.assertIsNone(krige.local_radius)
        self.assertEqual(krige._krige_mat.shape, (6, 6))
        krige(self.cond_pos[:2])
        self.assertNotIn("local_radius", repr(krige))
        self.assertIn("local_radius=3.0", repr(self._ordinary(local_radius=3)))

    def test_switch_mode(self):
        pos = (self.x, self.y[:11])
        ref_g, ref_l = self._ordinary(), self._ordinary(local_radius=3.0)
        krige = self._ordinary()
        for __ in range(2):
            # local -> no global matrix is kept
            krige.local_radius = 3.0
            self.assertIsNone(krige._krige_mat)
            np.testing.assert_array_equal(krige(pos), ref_l(pos))
            self.assertEqual(
                krige(pos, return_stats=True)[2],
                ref_l(pos, return_stats=True)[2],
            )
            # global -> matrix is created again
            krige.local_radius = None
            np.testing.assert_array_equal(krige._krige_mat, ref_g._krige_mat)
            np.testing.assert_allclose(krige(pos), ref_g(pos), rtol=1e-12)
        # conditions set in local mode are used after switching to global
        krige.local_radius = 3.0
        krige.set_condition(self.cond_pos[:2], self.cond_val + 1.0)
        krige.local_radius = None
        np.testing.assert_allclose(krige(pos)[0], ref_g(pos)[0] + 1.0)
        # an invalid radius doesn't change anything
        with self.assertRaises(ValueError):
            krige.local_radius = -1.0
        self.assertFalse(krige.is_local)
        self.assertIsNotNone(krige._krige_mat)

    def test_unsupported_subclass(self):
        # subclasses have to opt in to local kriging, the flag isn't inherited
        class Plain(gs.krige.Ordinary):
            pass

        class Explicit(gs.krige.Ordinary):
            _supports_local = True

        class Child(Explicit):
            pass

        class Custom(gs.krige.Ordinary):
            _supports_local = True

            def _get_dists(self, *args, **kwargs):
                return super()._get_dists(*args, **kwargs)

        model = gs.Exponential(dim=2)
        args = (model, self.cond_pos[:2], self.cond_val)
        for cls in [Plain, Child]:
            self.assertRaises(
                NotImplementedError, cls, *args, local_radius=1.0
            )
            krige = cls(*args)
            self.assertFalse(krige.is_local)
            with self.assertRaises(NotImplementedError):
                krige.local_radius = 1.0
        for cls in [Explicit, Custom]:
            self.assertTrue(cls(*args, local_radius=1.0).is_local)
        # built-in classes
        self.assertTrue(gs.Krige._supports_local)
        for name in [
            "Simple",
            "Ordinary",
            "Universal",
            "ExtDrift",
            "Detrended",
        ]:
            self.assertTrue(getattr(gs.krige, name)._supports_local)
        for cls in [
            gs.CollocatedCokriging,
            gs.SimpleCollocated,
            gs.IntrinsicCollocated,
        ]:
            self.assertFalse(cls._supports_local)

    def test_return_stats(self):
        pos = (self.x, self.y[:11])
        local = self._ordinary(local_radius=3.0)
        field, var = local(pos)
        # stats are appended to the usual results
        field_s, var_s, stats = local(pos, return_stats=True)
        np.testing.assert_array_equal(field_s, field)
        np.testing.assert_array_equal(var_s, var)
        self.assertIsInstance(stats, dict)
        self.assertGreater(stats["n_solves"], 0)
        field_s, stats_nv = local(pos, return_var=False, return_stats=True)
        np.testing.assert_array_equal(field_s, field)
        self.assertEqual(stats_nv, stats)
        # no stats attribute: a field can be stored under that name
        local(pos, return_var=False, store="stats")
        np.testing.assert_array_equal(local.stats, field)
        # CondSRF ignores return_stats
        srf = gs.CondSRF(self._ordinary(local_radius=3.0))
        self.assertEqual(
            srf(pos, seed=1, return_stats=True).shape, field.shape
        )

    def test_rescale(self):
        # a custom rescale factor of the model has to be respected
        pos = (self.x, self.y[:11])
        for Model in [gs.Gaussian, gs.Exponential, gs.Matern, gs.Spherical]:
            for rescale in [None, 0.4, 3.0]:
                for exact in [False, True]:
                    model = Model(
                        dim=2,
                        var=2,
                        len_scale=3,
                        nugget=0.1,
                        anis=0.7,
                        angles=0.4,
                        rescale=rescale,
                    )
                    args = (model, self.cond_pos[:2], self.cond_val)
                    glob = gs.krige.Ordinary(*args, exact=exact)
                    local = gs.krige.Ordinary(
                        *args, exact=exact, local_radius=self.big_radius
                    )
                    with self.subTest(
                        model=model.name, rescale=rescale, exact=exact
                    ):
                        np.testing.assert_allclose(
                            local(pos), glob(pos), atol=1e-8
                        )

    def test_cond_srf(self):
        srf = gs.CondSRF(self._ordinary(local_radius=self.big_radius))
        ref = gs.CondSRF(self._ordinary())
        pos = (self.x, self.y[:11])
        np.testing.assert_allclose(
            srf(pos, seed=3), ref(pos, seed=3), atol=1e-6
        )


class TestLocalKrigeMulti(unittest.TestCase):
    """Multiple fields at once: 2D cond_val with shape (T, cond_no)."""

    def setUp(self):
        rng = np.random.RandomState(5)
        self.n, self.t = 40, 6
        self.cond_pos = tuple(rng.uniform(0, 10, (2, self.n)))
        self.cond_val = rng.normal(size=(self.t, self.n)) + 2.0
        self.cond_val[rng.uniform(size=self.cond_val.shape) < 0.2] = np.nan
        self.cond_drift = rng.normal(size=self.n)
        self.grid = (np.linspace(1, 9, 6), np.linspace(1, 9, 5))
        self.grid_drift = rng.normal(size=(6, 5))
        self.points = tuple(rng.uniform(1, 9, (2, 15)))
        # every target has neighbors in every field, so the 1D reference
        # has no NaN
        self.radius = 6.0
        self.model = gs.Exponential(dim=2, var=1.5, len_scale=3, nugget=0.1)

    def _krige(self, cls, cond_val, **kwargs):
        # 1D cond_val drops points with NaN values, the external drift at
        # the conditions has to match the kept points
        drift = self.cond_drift
        if np.ndim(cond_val) == 1:
            drift = drift[np.isfinite(cond_val)]
        args = {
            gs.krige.Universal: ("linear",),
            gs.krige.ExtDrift: (drift,),
            gs.krige.Detrended: (trend,),
        }.get(cls, ())
        kwargs.setdefault("local_radius", self.radius)
        return cls(self.model, self.cond_pos, cond_val, *args, **kwargs)

    def _assert_matches_single(self, cls, **kwargs):
        multi = self._krige(cls, self.cond_val, **kwargs)
        self.assertTrue(multi.is_multi)
        self.assertEqual(multi.cond_no, self.n)
        call_kw = (
            {"ext_drift": self.grid_drift} if cls is gs.krige.ExtDrift else {}
        )
        field, var = multi.structured(self.grid, **call_kw)
        self.assertEqual(field.shape, (self.t, 6, 5))
        self.assertEqual(var.shape, (self.t, 6, 5))
        self.assertEqual(multi.field.shape, (self.t, 6, 5))
        for t in range(self.t):
            single = self._krige(cls, self.cond_val[t], **kwargs)
            self.assertFalse(single.is_multi)
            field_1, var_1 = single.structured(self.grid, **call_kw)
            np.testing.assert_allclose(field[t], field_1, atol=1e-10)
            np.testing.assert_allclose(var[t], var_1, atol=1e-10)

    def test_matches_single_field_calls(self):
        for cls in (
            gs.krige.Ordinary,
            gs.krige.Universal,
            gs.krige.ExtDrift,
            gs.krige.Detrended,
        ):
            with self.subTest(cls=cls.__name__):
                self._assert_matches_single(cls)
        with self.subTest(cls="Simple"):
            self._assert_matches_single(gs.krige.Simple, mean=2.0)
        with self.subTest(normalizer="LogNormal"):
            self.cond_val = np.exp(self.cond_val)  # LogNormal needs values > 0
            self._assert_matches_single(
                gs.krige.Ordinary, normalizer=gs.normalizer.LogNormal()
            )

    def test_variance_is_optional(self):
        # without the variance, the backend doesn't compute it at all and
        # the field stays the same (to the bit)
        results = []
        calc = krige_base._calc_field_krige_local

        def spy(*args, **kwargs):
            results.append(calc(*args, **kwargs))
            return results[-1]

        kw = {"ext_drift": self.grid_drift}
        for cond_val in (self.cond_val, self.cond_val[0]):
            krige = self._krige(gs.krige.ExtDrift, cond_val)
            field, var = krige.structured(self.grid, **kw)
            with mock.patch.object(krige_base, "_calc_field_krige_local", spy):
                field_nv = krige.structured(self.grid, return_var=False, **kw)
            self.assertIsNone(results[-1][1])
            np.testing.assert_array_equal(field_nv, field)
            self.assertEqual(field_nv.shape, var.shape)

    def test_unstructured_and_single_row(self):
        multi = self._krige(gs.krige.Ordinary, self.cond_val)
        field = multi.unstructured(self.points, return_var=False)
        self.assertEqual(field.shape, (self.t, 15))
        # T = 1 is still the multi path and equals the 1D call
        one = self._krige(gs.krige.Ordinary, self.cond_val[2:3])
        single = self._krige(gs.krige.Ordinary, self.cond_val[2])
        field_one = one.unstructured(self.points, return_var=False)
        field_single = single.unstructured(self.points, return_var=False)
        self.assertEqual(field_one.shape, (1, 15))
        np.testing.assert_allclose(field_one[0], field_single, atol=1e-10)
        np.testing.assert_allclose(field[2], field_single, atol=1e-10)

    def test_missing_neighbors(self):
        multi = self._krige(gs.krige.Ordinary, self.cond_val)
        targets = (
            np.append(self.points[0], 100.0),
            np.append(self.points[1], 100.0),
        )
        field, stats = multi.unstructured(
            targets, return_var=False, return_stats=True
        )
        # brute force count of available neighbors
        dist = np.hypot(
            targets[0][:, None] - self.cond_pos[0],
            targets[1][:, None] - self.cond_pos[1],
        )
        avail = np.isfinite(self.cond_val)
        expected = ((dist <= self.radius)[None] & avail[:, None]).sum(axis=2)
        # NaN exactly where no neighbor has a value
        np.testing.assert_array_equal(np.isnan(field), expected == 0)
        self.assertEqual(stats["n_skipped"], (expected == 0).sum())
        # the far away target: NaN instead of an error
        self.assertTrue(np.all(np.isnan(field[:, -1])))
        self.assertTrue(np.all(np.isfinite(field[:, :-1])))
        # min_neighbors: too few -> NaN
        min_nb = int(np.median(expected))
        field = multi.unstructured(
            targets, return_var=False, min_neighbors=min_nb
        )
        np.testing.assert_array_equal(np.isnan(field), expected < min_nb)

    def test_weights_are_reused(self):
        # weights are cached per target and neighbor pattern: never more
        # solves than kriged values, and the counters add up
        multi = self._krige(gs.krige.ExtDrift, self.cond_val)
        st = multi.structured(
            self.grid, ext_drift=self.grid_drift, return_stats=True
        )[2]
        values = self.t * 6 * 5
        self.assertEqual(
            st["n_solves"]
            + st["n_hits_last"]
            + st["n_hits_hash"]
            + st["n_skipped"],
            values,
        )
        self.assertLessEqual(st["n_solves"], values)
        # there is no cache option anymore
        self.assertRaises(TypeError, multi.structured, self.grid, cache="hash")

    def test_set_condition_switches_between_1d_and_2d(self):
        krige = self._krige(gs.krige.Ordinary, self.cond_val)
        krige.set_condition(self.cond_pos, self.cond_val[0])
        self.assertFalse(krige.is_multi)
        self.assertEqual(krige.unstructured(self.points)[0].shape, (15,))
        krige.set_condition(self.cond_pos, self.cond_val)
        self.assertTrue(krige.is_multi)
        self.assertEqual(
            krige.unstructured(self.points)[0].shape, (self.t, 15)
        )

    def test_raise(self):
        cls = gs.krige.Ordinary
        # wrong orientation (cond_no, T) and too many dimensions
        self.assertRaises(ValueError, self._krige, cls, self.cond_val.T)
        self.assertRaises(ValueError, self._krige, cls, self.cond_val[None])
        # multiple fields need a local_radius
        with self.assertRaisesRegex(ValueError, "local_radius"):
            self._krige(cls, self.cond_val, local_radius=None)
        krige = self._krige(cls, self.cond_val)
        with self.assertRaisesRegex(ValueError, "local_radius"):
            krige.local_radius = None
        self.assertTrue(krige.is_local)
        # non-finite positions
        cond_pos = (self.cond_pos[0].copy(), self.cond_pos[1])
        cond_pos[0][0] = np.inf
        with self.assertRaises(ValueError):
            cls(self.model, cond_pos, self.cond_val, local_radius=self.radius)
        # fitting is not available for multiple fields
        self.assertRaises(
            NotImplementedError,
            self._krige,
            cls,
            self.cond_val,
            fit_variogram=True,
        )
        self.assertRaises(
            NotImplementedError,
            self._krige,
            cls,
            self.cond_val,
            fit_normalizer=True,
        )
        # CondSRF needs a single field
        srf = gs.CondSRF(self._krige(cls, self.cond_val))
        self.assertRaises(ValueError, srf, self.points)


if __name__ == "__main__":
    unittest.main()
