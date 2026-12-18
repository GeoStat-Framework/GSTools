"""Geometry precomputation for the Rust Direct Sampling engine.

Python prepares deterministic neighbour offsets and optional per-node lag
transform matrices. Neighbour selection and TI search windows run in Rust.
"""

import numpy as np

from gstools.tools.geometric import no_of_angles, rotation_planes


def _precompute_offsets(shape, max_offset=None):
    """Neighbour offsets from the origin, sorted by Euclidean distance.

    Among equidistant offsets the order is a **canonical lexicographic**
    tie-break (by squared distance, then by each coordinate). This is
    platform- and NumPy-version-independent — unlike the default ``argsort``
    (unstable quicksort), whose tie order is implementation-defined — so that
    ``n_neighbors`` cutting mid-shell yields the same neighbour subset, and the
    simulation is reproducible across machines.

    Parameters
    ----------
    shape : tuple
        Simulation grid shape.
    max_offset : int, optional
        Maximum offset in any dimension (a radius cap). ``None`` → unlimited,
        i.e. each axis spans the full grid extent.

    Returns
    -------
    numpy.ndarray, shape (N, dim)

    Notes
    -----
    The envelope is built **per axis**, capped at ``shape[d] - 1`` on axis ``d``.
    An offset larger than ``shape[d] - 1`` can never land inside
    the grid from any node, so excluding it never changes which neighbours the
    engine finds, but it keeps a long thin grid such as ``(1000, 2, 2)`` from
    attempting the ``max(shape)``-wide cube that would allocate hundreds of GB.
    """
    dim = len(shape)
    # Per-axis cap: the grid extent, optionally tightened by the radius cap.
    axis_caps = [
        (s - 1) if max_offset is None else min(int(max_offset), s - 1)
        for s in shape
    ]
    estimated_elements = 1
    for cap in axis_caps:
        estimated_elements *= 2 * cap + 1
    if estimated_elements > 5_000_000:
        raise ValueError(
            f"_precompute_offsets would allocate ~{estimated_elements * dim * 8 // 1_000_000} MB "
            f"(axis_caps={axis_caps}, dim={dim}). Set max_radius to bound the "
            "neighbourhood search radius."
        )
    grid = np.array(
        np.meshgrid(
            *[np.arange(-cap, cap + 1) for cap in axis_caps], indexing="ij"
        )
    )
    offsets = grid.reshape(dim, -1).T
    offsets = offsets[np.any(offsets != 0, axis=1)]
    dist_sq = np.sum(offsets**2, axis=1)
    # lexsort: last key is primary. Primary = squared distance; ties broken by
    # coordinate 0, then 1, ... for a deterministic, portable ordering.
    keys = [offsets[:, d] for d in range(dim - 1, -1, -1)] + [dist_sq]
    idx = np.lexsort(keys)
    return offsets[idx]


def _lag_transform_matrices(dim, rotation_map, scale_map, coords):
    """SG-to-TI lag transform of each node in ``coords``.

    Parameters
    ----------
    dim : int
        Spatial dimensionality of the simulation grid.
    rotation_map : numpy.ndarray or None
        Canonical rotation map, shape ``grid_shape + (no_of_angles(dim),)``.
        ``None`` means no rotation.
    scale_map : numpy.ndarray or None
        Canonical scale map, shape ``grid_shape + (dim,)``. ``None`` means no
        dilation.
    coords : numpy.ndarray, shape (N, dim)
        Integer grid coordinates of the nodes.

    Returns
    -------
    numpy.ndarray, shape (N, dim, dim)
        ``diag(1 / s(x)) @ matrix_derotate(dim, angles(x))`` for every node:
        simulated structures are rotated and scaled relative to the TI, so
        lags are mapped back with the inverse. Lags are row vectors, so the
        engine applies ``lags_ti = lags_sg @ M.T``.
    """
    coords = np.asarray(coords)
    count = len(coords)
    index = tuple(coords.T)
    n_angles = no_of_angles(dim)
    angles = np.zeros((count, n_angles))
    if rotation_map is not None:
        # A map without the angle axis gives one angle per node; as in
        # set_angles, missing angles are zero and extra ones are dropped.
        given = np.asarray(rotation_map[index], dtype=np.double)
        given = given.reshape(count, -1)[:, :n_angles]
        angles[:, : given.shape[1]] = given
    scale = np.ones((count, dim))
    if scale_map is not None:
        # A single scale per node dilates every axis.
        given = np.asarray(scale_map[index], dtype=np.double)
        scale[:] = given.reshape(count, -1)
    identity = np.broadcast_to(np.eye(dim), (count, dim, dim))
    # Same Givens product as matrix_derotate, applied to all nodes at once.
    result = identity.copy()
    for i, (first, second) in enumerate(rotation_planes(dim)):
        angle = (-1) ** i * -angles[:, i]
        cos, sin = np.cos(angle), np.sin(angle)
        givens = identity.copy()
        givens[:, first, first] = cos
        givens[:, second, second] = cos
        givens[:, first, second] = -sin
        givens[:, second, first] = sin
        result = np.matmul(result, givens)
    inv_scale = 1.0 / np.asarray(scale, dtype=np.double)
    return np.ascontiguousarray(inv_scale[:, :, None] * result)
