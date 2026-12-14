"""Direct Sampling simulation engine.

`ds_simulate` is the entry point; `_DirectSamplingEngine` holds one run's
state and builds the native inputs. The complete node path executes in the
Rust engine, which updates the run's field buffer in place.
"""

import warnings

import numpy as np

from gstools import config

# The complete engine comes from gstools.mps._core, which checks the installed
# gstools_core package and its supported MPS API revision.
from gstools.mps._core import mps_cleanup_pass as _mps_cleanup_pass_gsc
from gstools.mps._core import mps_simulate as _mps_simulate_gsc
from gstools.mps._validation import condition_values, exact_count
from gstools.mps.neighbors import _lag_transform_matrices, _precompute_offsets


def _native_metric(categorical, p_norm, variation_p):
    if categorical:
        return {"kind": "categorical"}
    if p_norm is not None:
        return {"kind": "lp", "p": float(p_norm)}
    return {"kind": "variation", "p": float(variation_p)}


def _native_variables(variables, n_neighbors, max_radius, weights):
    """Native settings of ``variables`` with their packed penalty matrices.

    ``n_neighbors``, ``max_radius`` and ``weights`` map variable names to the
    values of the pass; the other settings come from the variables.
    """
    configs = []
    parts = []
    offset = 0
    for v in variables:
        metric = _native_metric(v.categorical, v.p_norm, v.variation_p_norm)
        matrix = v.penalty_matrix
        if matrix is not None:
            if v.categorical:
                metric = {
                    "kind": "categorical_penalty",
                    "offset": offset,
                    "ncat": matrix.shape[0],
                }
            parts.append(
                np.ascontiguousarray(matrix, dtype=np.float64).ravel()
            )
            offset += matrix.size
        configs.append(
            {
                "n_neighbors": int(n_neighbors[v.name]),
                "max_radius": max_radius[v.name],
                "weight": float(weights[v.name]),
                "metric": metric,
                "distance_power": float(v.distance_power),
                "cond_weight": float(v.cond_weight),
            }
        )
    return {
        "configs": configs,
        "penalty": np.concatenate(parts)
        if parts
        else np.empty(0, dtype=np.float64),
    }


def _native_training(variables, shape, zones):
    """Native training-image group for ``variables`` in engine order."""
    return {
        "rows": np.ascontiguousarray(
            np.stack(
                [
                    np.asarray(v.data, dtype=np.float64).ravel()
                    for v in variables
                ]
            )
        ),
        "shape": np.asarray(shape, dtype=np.int64),
        "ranges": np.array(
            [1.0 if v.d_max is None else v.d_max for v in variables],
            dtype=np.float64,
        ),
        "zones": zones,
    }


def _build_path(unknown, path, rng_path, sim_shape):
    """Build the (N, dim) node visit order.

    Parameters
    ----------
    unknown : numpy.ndarray of bool, shape sim_shape
        Mask of nodes that require simulation (at least one uninformed variable).
    path : str or array-like
        ``"random"`` — uniformly shuffled raster order (default DS behaviour).
        ``"sequential"`` — lexicographic (raster) order; ``rng_path`` is not
        consumed, making the visit order deterministic without a ``path_seed``.
        An explicit ``(N, dim)`` integer array — the caller-supplied visit
        order.  Must include every unknown node; conditioned nodes present in
        the array are silently skipped so that a full-grid path (e.g. a spiral
        over all nodes) works unchanged with conditioning data.  Duplicate rows
        and missing unknown nodes are still errors.
    rng_path : numpy.random.RandomState
        Controls shuffling when ``path="random"``; unused for the other modes.
    sim_shape : tuple of int
        Simulation grid shape.

    Returns
    -------
    numpy.ndarray, shape (N, dim), dtype numpy.intp
        Node visit order.

    Raises
    ------
    ValueError
        For an unrecognised string or an invalid explicit array.
    """
    base = np.argwhere(
        unknown
    )  # raster (lexicographic) order over unknown nodes
    if isinstance(path, str):
        if path == "sequential":
            return base
        if path == "random":
            return base[rng_path.permutation(len(base))]
        raise ValueError(
            f"DirectSampling: path must be 'random', 'sequential', or an "
            f"(N, dim) array; got {path!r}"
        )
    arr = np.asarray(path)
    dim = len(sim_shape)
    # Shape check
    if arr.ndim != 2 or arr.shape[1] != dim:
        raise ValueError(
            f"DirectSampling: explicit path shape must be (N, dim={dim}); "
            f"got {arr.shape!r}"
        )
    if not np.issubdtype(arr.dtype, np.integer):
        if not (
            np.issubdtype(arr.dtype, np.floating)
            and np.isfinite(arr).all()
            and np.all(arr == np.floor(arr))
        ):
            raise ValueError(
                "DirectSampling: explicit path must contain integer coordinates"
            )
    # Bounds are checked in the source dtype before narrowing to intp.
    for d in range(dim):
        if np.any(arr[:, d] < 0) or np.any(arr[:, d] >= sim_shape[d]):
            raise ValueError(
                f"DirectSampling: explicit path has out-of-bounds coordinates "
                f"along axis {d} for grid shape {sim_shape!r}"
            )
    arr = arr.astype(np.intp, copy=False)
    # Validation: duplicates → error; conditioned extras → silently drop;
    # missing unknown nodes → error.
    flat_path = np.ravel_multi_index(arr.T, sim_shape)
    flat_base = (
        np.ravel_multi_index(base.T, sim_shape)
        if len(base)
        else np.empty(0, dtype=np.intp)
    )
    if len(np.unique(flat_path)) != len(flat_path):
        raise ValueError(
            "DirectSampling: explicit path contains duplicate nodes"
        )
    # Keep only unknown-set nodes (conditioned entries are silently dropped)
    unknown_mask = np.isin(flat_path, flat_base)
    arr = arr[unknown_mask]
    flat_path = flat_path[unknown_mask]
    # Every unknown node must appear in the (filtered) path
    if not np.array_equal(np.sort(flat_path), np.sort(flat_base)):
        raise ValueError(
            "DirectSampling: explicit path is missing one or more unknown nodes "
            "(every unset grid node must appear in the path)"
        )
    return arr


def _condition_arrays(conditions, dim):
    """Return checked conditioning data as ``(nodes, {variable: values})``.

    Accepts the array form or a ``{node_index: {variable: value}}`` dict,
    which gets ``NaN`` for nodes with missing variables. Every value column is
    checked here with :func:`~gstools.mps._validation.condition_values`, so
    the engine can use the result as is.
    """
    if not isinstance(conditions, dict):
        nodes, values = conditions
        return nodes, {
            v: condition_values(
                column, False, f"DirectSampling conditioning {v!r}"
            )
            for v, column in values.items()
        }
    idx = np.array(list(conditions))
    if idx.dtype.kind not in "iu":
        raise ValueError(
            "ds_simulate: condition node indices must be integers"
        )
    # Narrowing an unsigned index can turn it into a valid negative index.
    limits = np.iinfo(np.intp)
    if idx.size and (
        int(idx.min()) < limits.min or int(idx.max()) > limits.max
    ):
        raise OverflowError("ds_simulate: condition node index exceeds intp")
    idx = idx.astype(np.intp).reshape(len(conditions), dim)
    # Collect Python objects first: writing a large integer straight into a
    # float array would round it before it can be checked.
    columns = {}
    for k, vd in enumerate(conditions.values()):
        for v, val in vd.items():
            columns.setdefault(v, [np.nan] * len(conditions))[k] = val
    values = {
        v: condition_values(
            column, False, f"DirectSampling conditioning {v!r}"
        )
        for v, column in columns.items()
    }
    return tuple(idx.T), values


class _DirectSamplingEngine:
    """Holds one Direct Sampling run's state and orchestrates it."""

    def __init__(
        self,
        model,
        sim_shape,
        rng_path,
        rng_nodes,
        conditions=None,
        rotation_map=None,
        scale_map=None,
        path="random",
        zone_selector=None,
        control_streams=None,
    ):
        training_image = model.ti
        self.training_image = training_image
        self.zones = model.zones
        self.zone_selector = zone_selector
        self.variables = [v.name for v in training_image.variables]
        self.weights = (
            {
                v.name: training_image.weights[v.name]
                for v in training_image.variables
            }
            if training_image.multivariate
            # A univariate image has one variable, of any name.
            else {training_image.variables[0].name: 1.0}
        )
        self.ti_shape = np.array(training_image.shape)
        self.sim_shape = sim_shape
        self.dim = len(sim_shape)
        self.threshold = 0.0 if model.threshold is None else model.threshold
        self.scan_fraction = model.scan_fraction
        self.boundary = model.boundary
        self.random_scan = model.scan_path == "random"
        # An exact identity transform must select the same events as no
        # transform. The transformed route reduces events geometrically to fit
        # the TI, the stationary route keeps the nearest prefix, so a globally
        # identity map is dropped and takes the stationary route.
        if rotation_map is not None and np.all(rotation_map == 0.0):
            rotation_map = None
        if scale_map is not None and np.all(scale_map == 1.0):
            scale_map = None
        self.rotation_map = rotation_map
        self.scale_map = scale_map

        # The model checked the mask's type; its shape depends on the grid.
        self.active_mask = model.active_mask
        if self.active_mask is not None and self.active_mask.shape != tuple(
            sim_shape
        ):
            raise ValueError(
                "DirectSampling: active_mask shape must match the simulation grid"
            )
        # One (variables, cells) buffer is the state of the run. Core updates
        # it in place; ``sg`` and ``is_cond`` hold per-variable grid views.
        cells = int(np.prod(sim_shape))
        self._fields = np.full((len(self.variables), cells), np.nan)
        self._conditioned = np.zeros(self._fields.shape, dtype=np.uint8)
        self.sg = {
            v: self._fields[row].reshape(sim_shape)
            for row, v in enumerate(self.variables)
        }
        self.is_cond = {
            v: self._conditioned[row].reshape(sim_shape).view(bool)
            for row, v in enumerate(self.variables)
        }
        # ``conditions`` comes checked from ``DirectSampling.set_condition``
        # or from ``_condition_arrays`` in ``ds_simulate``.
        if conditions:
            nodes, values = conditions
            for v, column in values.items():
                known = ~np.isnan(column)
                at = tuple(n[known] for n in nodes)
                if (
                    self.active_mask is not None
                    and not self.active_mask[at].all()
                ):
                    raise ValueError(
                        "DirectSampling: hard conditions outside active_mask are not allowed"
                    )
                self.sg[v][at] = column[known]
                self.is_cond[v][at] = True
        self._grid = {
            "fields": self._fields,
            "conditioned": self._conditioned,
            "shape": np.asarray(sim_shape, dtype=np.int64),
            "active_mask": None
            if self.active_mask is None
            else self.active_mask.astype(np.uint8).ravel(),
        }

        # Post-processing (Meerschman et al. 2013, Sect. 4) runs after the
        # main path as Gauss-Seidel cleanup passes in the Rust engine.
        post = model.post_processing
        self.post_processing = 0 if post is None else post.passes
        self.post_processing_factor = 1.0 if post is None else post.factor
        post_processing_path = None if post is None else post.path
        post_processing_mask = None if post is None else post.mask
        # None inherits the main-path mode; an explicit main-path array has no
        # meaning for a full-grid re-visit, so it becomes random.
        if post_processing_path is None:
            post_processing_path = (
                "sequential"
                if isinstance(path, str) and path == "sequential"
                else "random"
            )
        self._post_path = post_processing_path
        self._post_ti = (
            training_image if post is None else model._resolved.post_ti
        )
        self._post_n_k = model._resolved.post_n_k
        self._post_max_radius_per_var = {
            v.name: v.max_radius for v in self._post_ti.variables
        }
        # NumPy would broadcast a smaller mask against the grid, and a
        # non-broadcastable one would only fail after the main pass, so the
        # shape must match exactly and is checked before any randomness is used.
        if post_processing_mask is not None and tuple(
            np.shape(post_processing_mask)
        ) != tuple(sim_shape):
            raise ValueError(
                "DirectSampling: post_processing_mask shape "
                f"{np.shape(post_processing_mask)!r} must match the simulation "
                f"grid shape {tuple(sim_shape)!r}."
            )
        self._post_processing_mask = post_processing_mask

        max_radius = {v.name: v.max_radius for v in training_image.variables}
        # The offset table is shared by the main and cleanup passes, so it
        # also covers a larger cleanup radius. That only adds farther offsets
        # the main pass never reaches.
        radii = list(max_radius.values())
        if self.post_processing > 0:
            radii += list(self._post_max_radius_per_var.values())
        # Any unlimited radius makes the table unlimited, bounded per axis by
        # the grid extent in ``_precompute_offsets``.
        if any(r is None for r in radii):
            max_off_int = None
        else:
            max_off_int = int(np.ceil(max(radii)))
        self._offsets = np.asarray(
            _precompute_offsets(sim_shape, max_off_int), dtype=np.int64
        )
        self._zone_inputs = self._pack_zones()
        self._training = _native_training(
            training_image.variables, self.ti_shape, self._zone_inputs
        )
        self._variables = _native_variables(
            training_image.variables,
            {v.name: v.n_neighbors for v in training_image.variables},
            max_radius,
            self.weights,
        )

        # Node path: every node with >= 1 uninformed variable. Fully
        # conditioned nodes need no simulation.
        unknown = np.isnan(self._fields).any(axis=0).reshape(sim_shape)
        if self.active_mask is not None:
            unknown &= self.active_mask
        # A joint fallback draw must have all variables defined.
        if training_image.has_nan:
            finite_all = np.ones(self.ti_shape, dtype=bool)
            for variable in training_image.variables:
                data = variable.data
                if np.issubdtype(data.dtype, np.floating):
                    finite_all &= ~np.isnan(data)
            if not finite_all.any():
                raise ValueError(
                    "TrainingImage has no cell defined in all variables (every "
                    "cell is NaN in at least one variable); cannot simulate."
                )

        if not isinstance(self._post_path, str):
            targets = (
                unknown
                if post_processing_mask is None
                else (unknown & post_processing_mask)
            )
            if targets.any():
                self._post_path = _build_path(
                    targets, self._post_path, None, sim_shape
                )
        random_main = isinstance(path, str) and path == "random"
        if not random_main:
            self.path = _build_path(unknown, path, None, sim_shape)
        if control_streams is not None:
            rng_path, rng_nodes = control_streams()
        self._rng_path, self._rng_nodes = rng_path, rng_nodes
        if random_main:
            self.path = _build_path(unknown, path, rng_path, sim_shape)
        n_nodes = len(self.path)
        self.u_start = rng_nodes.uniform(size=n_nodes)
        self.u_fallback = rng_nodes.uniform(size=(n_nodes, self.dim))

    def _node_domain_for(self, path):
        """Per-path-node domain selector (0 = primary, k = zones[k-1])."""
        if self.zones and self.zone_selector is not None:
            return np.ascontiguousarray(
                self.zone_selector[tuple(np.asarray(path).T)], dtype=np.int64
            )
        return np.zeros(len(path), dtype=np.int64)

    def _pack_zones(self):
        """Zone TIs packed column-wise in variable order, with their geometry.

        Zones share the primary's search settings; only data, shape and range
        differ per domain. The main and cleanup passes share the result.
        """
        n_zones = len(self.zones)
        if not n_zones:
            return None
        n_vars = len(self.variables)
        zone_offsets = np.zeros(n_zones + 1, dtype=np.int64)
        zone_shapes = np.zeros((n_zones, self.dim), dtype=np.int64)
        zone_d_max = np.ones((n_zones, n_vars), dtype=np.float64)
        zone_ti_parts = []
        running = 0
        for z, zone in enumerate(self.zones):
            zti = zone.ti
            rows = np.stack(
                [
                    np.asarray(zti.variable(v).data, dtype=np.float64).ravel()
                    for v in self.variables
                ],
                axis=0,
            )
            zone_ti_parts.append(rows)
            running += rows.shape[1]
            zone_offsets[z + 1] = running
            zone_shapes[z] = np.asarray(zti.shape, dtype=np.int64)
            for vi, v in enumerate(self.variables):
                dm = zti.variable(v).d_max
                zone_d_max[z, vi] = 1.0 if dm is None else dm
        return {
            "rows": np.ascontiguousarray(
                np.concatenate(zone_ti_parts, axis=1)
            ),
            "offsets": zone_offsets,
            "shapes": zone_shapes,
            "ranges": zone_d_max,
        }

    def _native_path(self, coords, u_start, u_fallback):
        coords = np.asarray(coords, dtype=np.int64)
        transformed = (
            self.rotation_map is not None or self.scale_map is not None
        ) and len(coords)
        return {
            "coords": coords,
            "lag_matrices": _lag_transform_matrices(
                self.dim, self.rotation_map, self.scale_map, coords
            )
            if transformed
            else None,
            "u_start": np.asarray(u_start, dtype=np.float64),
            "u_fallback": np.asarray(u_fallback, dtype=np.float64),
            "domain": self._node_domain_for(coords),
        }

    def _native_search(self, scan_fraction, n_threads):
        return {
            "threshold": self.threshold,
            "scan_fraction": scan_fraction,
            "random_scan": self.random_scan,
            "partial_boundary": self.boundary == "partial",
            "num_threads": n_threads,
        }

    def _run_rust_engine(self, n_threads):
        """Run the complete node path inside one Rust call."""
        strict_fallbacks, collapsed_lags = _mps_simulate_gsc(
            training=self._training,
            grid=self._grid,
            path=self._native_path(self.path, self.u_start, self.u_fallback),
            offsets=self._offsets,
            variables=self._variables,
            search=self._native_search(self.scan_fraction, n_threads),
        )
        if strict_fallbacks:
            warnings.warn(
                "gstools.mps: boundary='strict' could not fit the full data "
                "event inside the TI; falling back to partial mode (dropping "
                "the furthest neighbour(s)). Ensure the TI is at least as "
                "large as the data event extent to enforce strict mode.",
                RuntimeWarning,
                stacklevel=2,
            )
        if collapsed_lags:
            warnings.warn(
                "gstools.mps: anisotropy/rotation transform collapsed "
                "neighbour lag(s) onto duplicate TI positions; the "
                "duplicates are excluded from the data event. Reduce the "
                "anisotropy ratio or rotation to retain them.",
                RuntimeWarning,
                stacklevel=2,
            )

    def run(self, n_threads):
        """Run the main pass and the cleanup passes with ``n_threads``."""
        self._run_rust_engine(n_threads)
        self._run_post_passes(n_threads)
        return self.sg

    def _run_cleanup_pass(self, order, u_start, u_fallback, inputs, n_threads):
        """One Gauss-Seidel cleanup pass through the Rust engine.

        Reopens each node of ``order`` (its non-conditioned variables) and
        updates the field buffer in place. The engine orders the sweep by
        its dependency levels, so the result is the same for any
        ``n_threads``.
        """
        training, variables, scan_fraction = inputs
        strict_fallbacks, collapsed_lags = _mps_cleanup_pass_gsc(
            training=training,
            grid=self._grid,
            path=self._native_path(order, u_start, u_fallback),
            offsets=self._offsets,
            variables=variables,
            search=self._native_search(scan_fraction, n_threads),
        )
        if strict_fallbacks:
            warnings.warn(
                "gstools.mps: boundary='strict' could not fit the full data "
                "event inside the TI during a post-processing pass; falling "
                "back to partial mode (dropping the furthest neighbour(s)).",
                RuntimeWarning,
                stacklevel=2,
            )
        if collapsed_lags:
            warnings.warn(
                "gstools.mps: anisotropy/rotation transform collapsed "
                "neighbour lag(s) during a post-processing pass; the "
                "duplicates are excluded from the data event.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _run_post_passes(self, n_threads):
        """Run ``post_processing`` cleanup passes (Meerschman et al. 2013, Sect. 4).

        Eligible nodes are those with at least one non-conditioned variable,
        intersected with ``post_processing_mask`` when given. ``n_neighbors``
        and ``scan_fraction`` are divided by ``post_processing_factor``.
        ``post_processing=0`` draws no extra random numbers.
        """
        if self.post_processing <= 0:
            return
        resim = (self._conditioned == 0).any(axis=0).reshape(self.sim_shape)
        if self.active_mask is not None:
            resim &= self.active_mask
        if self._post_processing_mask is not None:
            resim &= self._post_processing_mask
        if not resim.any():
            return
        # The cleanup inputs are the same for every pass.
        by_name = {v.name: v for v in self._post_ti.variables}
        ordered = [by_name[name] for name in self.variables]
        weights = (
            {name: self._post_ti.weights[name] for name in self.variables}
            if self._post_ti.multivariate
            else {self.variables[0]: 1.0}
        )
        inputs = (
            _native_training(ordered, self.ti_shape, self._zone_inputs),
            _native_variables(
                ordered, self._post_n_k, self._post_max_radius_per_var, weights
            ),
            self.scan_fraction / self.post_processing_factor,
        )
        for _ in range(self.post_processing):
            if isinstance(self._post_path, str) and self._post_path == "same":
                # Without a mask, resim is exactly the main path's unknown set,
                # so filtering self.path preserves its order. With a mask, this
                # narrows to the eligible subset, still in main-path order.
                order = self.path[resim[tuple(self.path.T)]]
            else:
                order = _build_path(
                    resim, self._post_path, self._rng_path, self.sim_shape
                )
            u_start = self._rng_nodes.uniform(size=len(order))
            u_fallback = self._rng_nodes.uniform(size=(len(order), self.dim))
            self._run_cleanup_pass(
                order, u_start, u_fallback, inputs, n_threads
            )


def ds_simulate(
    training_image,
    sim_shape,
    threshold,
    scan_fraction,
    rng_path,
    rng_nodes,
    conditions=None,
    boundary="strict",
    num_threads=None,
    rotation_map=None,
    scale_map=None,
    path="random",
    scan_path="sequential",
    zones=None,
    zone_selector=None,
    post_processing=0,
    post_processing_factor=1.0,
    post_processing_path=None,
    post_processing_overrides=None,
    post_processing_mask=None,
    active_mask=None,
):
    """Node-wise multivariate Direct Sampling (Mariethoz et al. 2010, Sect. 3).

    ``active_mask`` is an optional boolean array matching ``sim_shape``. False
    cells are never targets or neighbors and remain NaN, including in cleanup.
    Hard conditions outside the mask are rejected. ``None`` preserves the full
    rectangular domain.

    Co-simulates every variable of a dict-valued :class:`TrainingImage` on one
    structured grid, treating all variables equally. The path visits every
    *node* with at least one unknown variable; at each node a single joint scan
    finds the TI cell ``y`` minimising the weighted distance ``Σ_k w_k d_k`` over
    all variables, and that one cell's whole vector ``{TI[v][y]}`` is copied to
    the node's *uninformed* variables. Because every variable at a node is drawn
    from the same TI cell, the collocated cross-variable tuple pasted at that
    node is exactly a tuple that occurs in the TI (when copied without variation
    correction or retained partial conditioning). This preserves the local joint
    relationship cell-by-cell; it does not by itself guarantee exact finite-
    sample joint frequencies or higher-order multipoint statistics over the
    realization. Variables already known at the node (only ever via
    conditioning data) act as collocated ``h = 0`` constraints, weighted by
    ``cond_weight``.

    Parameters
    ----------
    training_image : TrainingImage
        Training image; per-variable ``n_neighbors`` and ``max_radius`` are
        read from each :class:`Variable` object.
    sim_shape : tuple
        Simulation grid shape.
    threshold : float or None
        Distance threshold for early acceptance, as in :class:`MPSModel`.
        ``None`` takes the best candidate of the scan.
    scan_fraction : float
        Fraction of the TI to scan per node, capped at the valid search window.
    rng_path : numpy.random.RandomState
        RandomState controlling the simulation path (node visit order).
        Only consumed when ``path="random"``; unused otherwise.
    rng_nodes : numpy.random.RandomState
        RandomState controlling TI scan entry points and fallback cells.
    path : str or array-like, optional
        Node visit order.  ``"random"`` (default) shuffles the unknown nodes
        uniformly using ``rng_path`` — the standard DS behaviour.
        ``"sequential"`` visits nodes in raster (lexicographic) order, which
        is deterministic and does not consume ``rng_path``.  An explicit
        integer array of shape ``(N, dim)`` provides a caller-supplied order
        and must include every unknown node (conditioned nodes are ignored;
        missing unknown nodes and duplicate rows raise ``ValueError``).
        Default: ``"random"``.
    conditions : dict or tuple, optional
        ``{node_index: {variable: value}}`` conditioning data, or the
        equivalent array form ``(nodes, {variable: values})`` with ``nodes`` a
        tuple of per-axis index arrays and ``NaN`` marking a variable that is
        not conditioned at a node. Per-variable conditioning-node weights are
        read from each :class:`Variable`.
    active_mask : numpy.ndarray of bool or None, optional
        Boolean array with shape ``sim_shape``. False cells remain NaN and are
        excluded as simulation targets and neighbors in the main run and
        cleanup passes. Conditions on inactive cells raise ``ValueError``.
        ``None`` uses the full rectangular domain.
    boundary : str, optional
        ``"strict"`` (default) or ``"partial"`` search-window strategy.
    num_threads : int or None, optional
        ``None`` falls back to ``config.NUM_THREADS``. If both are unset,
        Core uses the current Rayon pool, as it does for a count of 0. A
        count of 1 and paths shorter than 512 visits select serial execution.
    rotation_map : numpy.ndarray or None, optional
        Canonical per-node rotation map, shape ``grid_shape +
        (no_of_angles(dim),)`` from :func:`gstools.mps.nonstationary.resolve_spec`.
        ``None`` → no rotation (stationary).
    scale_map : numpy.ndarray or None, optional
        Canonical per-node scale map, shape ``grid_shape + (dim,)`` from
        :func:`~gstools.mps.nonstationary.resolve_spec`. ``None`` → no dilation.
        All values must be positive.
    scan_path : str, optional
        TI window scan order per node, ``"sequential"`` (default) or
        ``"random"``, as in :class:`MPSModel`.
    zones : list of Zone or None, optional
        Zonation regions, as in :class:`MPSModel`.
    zone_selector : numpy.ndarray or None, optional
        Integer array of shape ``sim_shape`` assigning each node to a domain
        (``0`` = primary TI, ``i + 1`` = ``zones[i]``), as built by
        :func:`gstools.mps.nonstationary.build_zone_selector`. Without it,
        every node uses the primary TI, even if ``zones`` is given.
    post_processing : int, optional
        Number of cleanup passes after the main pass; ``0`` (default) turns
        cleanup off.
    post_processing_factor : float, optional
        Factor dividing ``scan_fraction`` and every ``n_neighbors`` in the
        cleanup passes. Default: 1.0.
    post_processing_path : str, array-like or None, optional
        Visit order of the cleanup passes, as ``PostProcessing(path=...)``.
    post_processing_overrides : dict or None, optional
        Search settings used only in the cleanup passes, as
        ``{variable name: {field: value}}``. Same format and allowed fields
        as ``PostProcessing(overrides=...)``; unset fields inherit the
        variable's own value.
    post_processing_mask : numpy.ndarray of bool or None, optional
        Nodes the cleanup passes may re-simulate, as
        ``PostProcessing(mask=...)``.

    Returns
    -------
    dict
        ``{variable: numpy.ndarray}`` — one simulated field per variable.
    """
    from gstools.mps._validation import exact_count
    from gstools.mps.model import MPSModel
    from gstools.mps.post_processing import PostProcessing

    passes = exact_count(post_processing, minimum=0, context="post_processing")
    if num_threads is not None:
        num_threads = exact_count(
            num_threads, minimum=0, context="num_threads"
        )
    post = PostProcessing(
        max(1, passes),
        factor=post_processing_factor,
        path=post_processing_path,
        overrides=post_processing_overrides,
        mask=post_processing_mask,
    )
    model = MPSModel(
        training_image,
        threshold=threshold,
        scan_fraction=scan_fraction,
        boundary=boundary,
        scan_path=scan_path,
        zones=zones,
        post_processing=post if passes else None,
        active_mask=active_mask,
    )
    if conditions:
        conditions = _condition_arrays(conditions, len(sim_shape))
    return _simulate_model(
        model,
        sim_shape,
        rng_path,
        rng_nodes,
        conditions=conditions,
        rotation_map=rotation_map,
        scale_map=scale_map,
        path=path,
        zone_selector=zone_selector,
        num_threads=num_threads,
    )


def _simulate_model(
    model, sim_shape, rng_path, rng_nodes, *, num_threads, **preparation
):
    """Simulate with a validated configuration and resolved grid settings.

    ``num_threads=None`` falls back to ``gstools.config.NUM_THREADS``. When
    that is ``None`` too, Core uses the current Rayon pool. The setting is
    read once for all passes.
    """
    if num_threads is None and config.NUM_THREADS is not None:
        num_threads = exact_count(
            config.NUM_THREADS, minimum=0, context="gstools.config.NUM_THREADS"
        )
    return _DirectSamplingEngine(
        model, sim_shape, rng_path, rng_nodes, **preparation
    ).run(num_threads)
