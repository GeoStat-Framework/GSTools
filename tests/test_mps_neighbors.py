"""Tests for gstools.mps.neighbors."""

import unittest

import numpy as np

from gstools.mps.neighbors import (
    _lag_transform_matrices,
    _precompute_offsets,
)
from gstools.tools.geometric import matrix_derotate, no_of_angles


class TestPrecomputeOffsets(unittest.TestCase):
    """Shape and limits of the precomputed neighbour offsets."""

    def test_offsets_shape(self):
        off = _precompute_offsets((5, 5))
        # shape: (N, 2) for 2-D, no zero row
        self.assertEqual(off.ndim, 2)
        self.assertEqual(off.shape[1], 2)
        self.assertFalse(np.any(np.all(off == 0, axis=1)))
        # sorted by Euclidean norm
        norms = np.linalg.norm(off, axis=1)
        self.assertTrue(np.all(norms[:-1] <= norms[1:]))

    def test_offsets_1d(self):
        off = _precompute_offsets((10,))
        self.assertEqual(off.shape[1], 1)
        self.assertFalse(np.any(off == 0))

    def test_offsets_max_offset(self):
        off = _precompute_offsets((5, 5), max_offset=1)
        self.assertLessEqual(np.abs(off).max(), 1)
        # 2-D, max_offset=1: 3^2 - 1 = 8 neighbours
        self.assertEqual(off.shape, (8, 2))


class TestOffsetGridSizeLimit(unittest.TestCase):
    def test_large_3d_grid_raises_valueerror(self):
        # 200^3 with default max_offset=200 → (401)^3 > 5M → guard fires
        with self.assertRaises(ValueError) as ctx:
            _precompute_offsets((200, 200, 200))
        msg = str(ctx.exception)
        self.assertIn("max_radius", msg)
        self.assertIn("max_radius", msg)

    def test_large_3d_grid_with_max_radius_ok(self):
        # explicit small max_offset bypasses the guard
        off = _precompute_offsets((200, 200, 200), max_offset=10)
        self.assertEqual(off.shape[1], 3)

    def test_small_grid_ok(self):
        # small 2-D grid stays under threshold
        off = _precompute_offsets((20, 20))
        self.assertFalse(np.any(np.all(off == 0, axis=1)))


class TestLagTransformMatrices(unittest.TestCase):
    def test_matches_per_node_matrix_derotate(self):
        # Maps with and without the component axis, as ds_simulate accepts.
        rng = np.random.default_rng(0)
        for dim in (1, 2, 3, 4):
            shape = (4,) * dim
            n_angles = max(no_of_angles(dim), 1)
            coords = np.argwhere(np.ones(shape, dtype=bool))
            rotations = (
                None,
                rng.uniform(-3, 3, shape),
                rng.uniform(-3, 3, shape + (n_angles,)),
            )
            scales = (
                None,
                rng.uniform(0.5, 2, shape),
                rng.uniform(0.5, 2, shape + (dim,)),
            )
            for r_id, rotation in enumerate(rotations):
                for s_id, scale in enumerate(scales):
                    with self.subTest(dim=dim, rotation=r_id, scale=s_id):
                        result = _lag_transform_matrices(
                            dim, rotation, scale, coords
                        )
                        for node, matrix in zip(coords, result):
                            idx = tuple(node)
                            angles = 0.0 if rotation is None else rotation[idx]
                            factor = 1.0 if scale is None else scale[idx]
                            inv = 1.0 / np.asarray(factor, dtype=np.double)
                            if inv.ndim:
                                inv = inv[:, None]
                            expected = inv * matrix_derotate(dim, angles)
                            np.testing.assert_array_equal(matrix, expected)


if __name__ == "__main__":
    unittest.main()
