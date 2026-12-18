"""
GStools subpackage providing the TrainingImage class for MPS simulations.

.. currentmodule:: gstools.mps

The following classes and functions are provided

.. autosummary::
   Variable
   TrainingImage
"""

import warnings

import numpy as np

# gstools.mps._core checks the installed gstools_core MPS interface.
from gstools.mps._validation import _validate_real_data, exact_count

__all__ = ["Variable", "TrainingImage"]


def _any_float_nan(*arrays):
    """Return True if any floating-dtype array in *arrays* contains NaN."""
    return any(
        np.issubdtype(arr.dtype, np.floating) and np.isnan(arr).any()
        for arr in arrays
    )


def _data_range(arr):
    """Continuous data range over *defined* cells (NaN excluded).

    Returns the ``max - min`` spread of the finite values, or ``1.0`` when the
    array is constant or entirely undefined (avoids a zero/NaN normalizer).

    Integer extrema are subtracted as Python integers before float conversion.
    Floating extrema are each widened before subtraction, so their dtype cannot
    overflow the subtraction: e.g. ``int8`` ``[-128, 127]`` yields
    ``255`` rather than the ``1`` that ``int8(127) - int8(-128)`` wraps to, and
    ``float32`` extrema do not saturate to ``inf``. A genuinely non-constant
    range that still exceeds float64 is a hard error rather than a silent
    ``inf`` normalizer that would collapse every distance to zero.
    """
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 1.0
    if np.issubdtype(arr.dtype, np.integer):
        dmax = float(int(np.max(finite)) - int(np.min(finite)))
    else:
        dmax = float(np.max(finite)) - float(np.min(finite))
    if dmax == 0.0:
        return 1.0
    if not np.isfinite(dmax):
        raise ValueError(
            "TrainingImage: continuous data range is not finite (the spread of "
            "the data exceeds float64); rescale the data before simulation."
        )
    return dmax


def _parse_distance(distance):
    """Parse a continuous-distance string into (p_norm, variation_p_norm).

    Exactly one of the two return values is non-``None``:
    ``"l<p>"`` -> ``(p, None)``; ``"variation"`` -> ``(None, 2.0)``;
    ``"variation<p>"`` -> ``(None, p)``.

    Returns
    -------
    tuple of (float or None, float or None)
    """
    distance_lower = str(distance).lower()
    if distance_lower.startswith("l"):
        try:
            p_val = float(distance_lower[1:])
        except ValueError:
            raise ValueError(
                f"TrainingImage: distance starting with 'l' must be followed by "
                f"a positive number (e.g. 'l1', 'l2', 'l3.5'). Got {distance!r}"
            )
        if not 0 < p_val < np.inf:  # also rejects 'lnan' / 'linf'
            raise ValueError(
                f"TrainingImage: Lp norm exponent must be finite and > 0, "
                f"got {p_val}."
            )
        return p_val, None
    if distance_lower == "variation":
        return None, 2.0
    if distance_lower.startswith("variation"):
        try:
            p_val = float(distance_lower[len("variation") :])
        except ValueError:
            raise ValueError(
                f"TrainingImage: distance starting with 'variation' must be "
                f"followed by a positive number (e.g. 'variation1', 'variation1.5'). "
                f"Got {distance!r}"
            )
        if not 0 < p_val < np.inf:
            raise ValueError(
                f"TrainingImage: variation exponent must be finite and > 0, "
                f"got {p_val}."
            )
        return None, p_val
    raise ValueError(
        f"TrainingImage: distance must be 'l<p>' (e.g. 'l1', 'l2'), "
        f"'variation', or 'variation<p>' (e.g. 'variation1'). "
        f"Got {distance!r}"
    )


def _validate_n_neighbors(value, variation_p_norm):
    """Validate n_neighbors >= 1 (and >= 2 under distance='variation')."""
    v = exact_count(value, minimum=1, context="Variable: n_neighbors")
    if variation_p_norm is not None and v < 2:
        raise ValueError(
            "Variable: distance='variation' requires n_neighbors >= 2 "
            "(a single-point data event has no local mean deviation)."
        )
    return v


def _check_category_codes(values, n_cat, context):
    """Validate that every finite value is an integer category code < ``n_cat``.

    A ``penalty_matrix`` is indexed directly by the category codes it meets, so
    any non-integer or out-of-range code turns into a raw ``IndexError`` deep in
    the scan loop (or, for a negative code, a silently wrapped lookup). Every
    array that can reach that indexing — a :class:`Variable`'s own data, the
    conditioning values, a zone TI's data — must be screened here first.
    ``context`` prefixes the error message with what was checked.
    """
    finite_vals = np.asarray(values, dtype=np.double)
    if np.isinf(finite_vals).any():
        raise ValueError(f"{context}: infinite category values are invalid.")
    finite_vals = finite_vals[np.isfinite(finite_vals)]
    if not finite_vals.size:
        return
    non_integer = finite_vals != np.floor(finite_vals)
    out_of_range = (finite_vals < 0) | (finite_vals >= n_cat)
    invalid = non_integer | out_of_range
    if invalid.any():
        bad_val = finite_vals[invalid].flat[0]
        raise ValueError(
            f"{context}: with a penalty_matrix set, values must be "
            f"non-negative integer-valued category codes < {n_cat}; found "
            f"invalid value {bad_val!r}."
        )


_SENTINEL = object()
ANON_NAME = "field"

SEARCH_FIELDS = frozenset(
    {
        "distance",
        "weight",
        "n_neighbors",
        "max_radius",
        "penalty_matrix",
        "distance_power",
        "cond_weight",
    }
)


def _view_variable(var, slices):
    """Variable sharing ``var``'s configuration with ``data = var.data[slices]``.

    The data is a NumPy **view** (no copy; the parent buffer is module-owned
    and frozen, so ``Variable.__init__`` is told to skip copying it).
    ``d_max``/``has_nan`` are recomputed from the sliced data as a side
    effect of delegating to ``Variable``'s own constructor.
    """
    view = var.data[slices]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Variable(
            var._name,
            view,
            categorical=var._categorical,
            distance=var._distance,
            weight=var._weight,
            n_neighbors=var._n_neighbors,
            max_radius=var._max_radius,
            penalty_matrix=var._penalty_matrix,
            distance_power=var._distance_power,
            cond_weight=var._cond_weight,
            _trusted=True,
        )


class Variable:
    """One channel's data and per-variable distance configuration for MPS.

    Parameters
    ----------
    name : str
        Valid Python identifier, unique within a TrainingImage. A bare array
        passed to :class:`TrainingImage` becomes a variable named ``"field"``.
    data : numpy.ndarray
        n-D array. Copied defensively at construction.
    categorical : bool, optional
        Whether the variable is categorical. Default: ``True``.
    distance : str, optional
        Continuous-distance metric: ``"l1"`` (default), ``"l2"``, ``"lp"``
        (p > 0), ``"variation"``, ``"variation<p>"``. Categorical variables
        only accept ``"l1"``.
    weight : float or None, optional
        Relative weight for the multivariate joint distance. ``None`` means
        equal share (resolved at ``TrainingImage`` level). Default: ``None``.
    n_neighbors : int, optional
        Maximum neighbours in the data event. Default: 32.
    max_radius : float or None, optional
        Exclude SG neighbours beyond this Euclidean distance (in grid cells,
        ``>= 1``) from the data event. ``None`` → no limit (default).

    Raises
    ------
    ValueError
        If ``name`` is not an identifier, ``data`` is not real numeric,
        contains ``+-inf`` or integers not exact in float64, or a search
        setting is invalid or inconsistent with the data (e.g. a
        ``penalty_matrix`` on a continuous variable).

    Examples
    --------
    >>> import numpy as np
    >>> import gstools as gs
    >>> facies = np.indices((10, 10)).sum(axis=0) % 2.0
    >>> var = gs.mps.Variable("facies", facies, n_neighbors=8, max_radius=3.0)
    >>> var.n_neighbors, var.max_radius
    (8, 3.0)
    """

    def __init__(
        self,
        name,
        data,
        *,
        categorical=True,
        distance="l1",
        weight=None,
        n_neighbors=32,
        max_radius=None,
        penalty_matrix=None,
        distance_power=0.0,
        cond_weight=1.0,
        _trusted=False,
    ):
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(
                f"Variable: name must be a valid Python identifier, got {name!r}."
            )
        self._name = name
        # Defensive copy of external data. Only module-internal callers
        # (``replace()``, ``_view_variable()``) pass ``_trusted=True``: they
        # hand in this module's own already-frozen buffer. A read-only *view*
        # of a writable base is not safe to share, so the flag is never
        # inferred from ``flags.writeable``. has_nan/d_max are still recomputed.
        data_arr = np.asarray(data)
        if not _trusted:
            _validate_real_data(data, bool(categorical), f"Variable {name!r}")
        self._data = data_arr if _trusted else np.array(data_arr, copy=True)
        if (
            np.issubdtype(self._data.dtype, np.floating)
            and np.isinf(self._data).any()
        ):
            raise ValueError(
                f"Variable {name!r}: data contains +-inf; use NaN to mark "
                "undefined cells."
            )
        self._categorical = bool(categorical)
        self._distance = str(distance)
        self._weight = None if weight is None else float(weight)
        if self._weight is not None and not 0 <= self._weight < np.inf:
            raise ValueError(
                f"Variable {name!r}: weight must be finite and >= 0, got {weight!r}."
            )
        self._distance_power = float(distance_power)
        if not 0 <= self._distance_power < np.inf:
            raise ValueError(
                "Variable: distance_power must be finite and >= 0, got "
                f"{distance_power!r}."
            )
        self._cond_weight = float(cond_weight)
        if not 0 <= self._cond_weight < np.inf:
            raise ValueError(
                f"Variable: cond_weight must be finite and >= 0, got "
                f"{cond_weight!r}."
            )
        if max_radius is not None and not 1 <= float(max_radius) < np.inf:
            raise ValueError(
                "Variable: max_radius is in grid cells and must be finite "
                f"and >= 1 (None for no limit), got {max_radius!r}."
            )
        self._max_radius = None if max_radius is None else float(max_radius)
        self._has_nan = _any_float_nan(self._data)
        if self._has_nan:
            warnings.warn(
                f"Variable {name!r}: contains NaN cell(s); treated as undefined "
                "(excluded from continuous data range and pattern distances, "
                "never pasted into the simulation).",
                UserWarning,
                stacklevel=2,
            )
        if not self._categorical:
            self._p_norm, self._variation_p_norm = _parse_distance(
                self._distance
            )
            self._d_max = _data_range(self._data)
        elif self._distance.lower() != "l1":
            raise ValueError(
                f"Variable {name!r}: distance={distance!r} only applies to "
                "continuous variables (categorical=False); categorical "
                "variables use 'l1'."
            )
        else:
            self._p_norm = None
            self._variation_p_norm = None
            self._d_max = None
        self._penalty_matrix = self._validate_penalty_matrix(penalty_matrix)
        self._n_neighbors = _validate_n_neighbors(
            n_neighbors, self._variation_p_norm
        )
        # Mark the data array read-only: the engine reads it directly and
        # nothing downstream should ever write through .data.
        self._data.flags.writeable = False

    def _validate_penalty_matrix(self, penalty_matrix):
        """Validate and freeze a per-category penalty matrix, or return None.

        Constraints: 2-D square, zero diagonal, off-diagonal entries in
        ``(0, 1]`` (NaN rejected); asymmetric matrices are allowed. The
        variable's own data must contain non-negative integer-valued codes
        ``< C`` at every finite cell.
        """
        if penalty_matrix is None:
            return None
        if not self._categorical:
            raise ValueError(
                f"Variable {self._name!r}: penalty_matrix is only valid for "
                "categorical variables (categorical=False was given)."
            )
        _validate_real_data(penalty_matrix, False, "penalty_matrix")
        mat = np.array(penalty_matrix, copy=True, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(
                f"Variable {self._name!r}: penalty_matrix must be a 2D square "
                f"array, got shape {mat.shape!r}."
            )
        n_cat = mat.shape[0]
        if n_cat == 0:
            raise ValueError(
                "Variable: penalty_matrix must have at least one category."
            )
        diag = np.diagonal(mat)
        bad_diag = np.flatnonzero(diag != 0.0)
        if bad_diag.size:
            raise ValueError(
                f"Variable {self._name!r}: penalty_matrix diagonal must be all-"
                f"zero; violated at index/indices {bad_diag.tolist()} "
                f"(values {diag[bad_diag].tolist()})."
            )
        off_diag_mask = ~np.eye(n_cat, dtype=bool)
        off_vals = mat[off_diag_mask]
        bad_off = ~((off_vals > 0.0) & (off_vals <= 1.0))  # NaN is bad too
        if bad_off.any():
            off_idx = np.argwhere(off_diag_mask)
            bad_pairs = off_idx[bad_off]
            bad_vals = off_vals[bad_off]
            raise ValueError(
                f"Variable {self._name!r}: penalty_matrix off-diagonal entries "
                "must be in (0, 1]; violated at "
                f"{[tuple(p) for p in bad_pairs.tolist()]} "
                f"(values {bad_vals.tolist()})."
            )
        _check_category_codes(
            self._data, n_cat, f"Variable {self._name!r} data"
        )
        mat.flags.writeable = False
        return mat

    # --- read-only properties ---

    @property
    def name(self):
        """:class:`str`: Variable name."""
        return self._name

    @property
    def data(self):
        """:class:`numpy.ndarray`: Training image data array (shared internal reference).

        The returned array is the live internal buffer and must **not** be
        mutated by the caller.  The array is marked read-only (``flags.writeable
        == False``) at construction time to enforce this at the NumPy level.
        """
        return self._data

    @property
    def categorical(self):
        """:class:`bool`: Whether the variable is categorical."""
        return self._categorical

    @property
    def distance(self):
        """:class:`str`: Distance metric string (e.g. ``"l1"``, ``"variation"``)."""
        return self._distance

    @property
    def weight(self):
        """:class:`float` or None: Raw (un-normalized) weight, or None for equal share."""
        return self._weight

    @property
    def p_norm(self):
        """:class:`float` or None: Lp exponent for continuous variables; None for categorical/variation."""
        return self._p_norm

    @property
    def variation_p_norm(self):
        """:class:`float` or None: Variation-distance exponent; None unless distance is 'variation'."""
        return self._variation_p_norm

    @property
    def d_max(self):
        """:class:`float` or None: Data range (max−min over finite cells) for normalization."""
        return self._d_max

    @property
    def has_nan(self):
        """:class:`bool`: True if the data array contains any NaN."""
        return self._has_nan

    @property
    def max_radius(self):
        """:class:`float` or None: Maximum neighbour radius, or ``None`` for no limit."""
        return self._max_radius

    @property
    def distance_power(self):
        """:class:`float`: Spatial-decay exponent δ for node weighting.

        See :ref:`Mariethoz et al. (2010) <mps-mariethoz2010>`.
        """
        return self._distance_power

    @property
    def cond_weight(self):
        """:class:`float`: Weight multiplier for conditioning nodes of this variable."""
        return self._cond_weight

    @property
    def penalty_matrix(self):
        """:class:`numpy.ndarray` or None: Frozen per-category penalty matrix (read-only)."""
        return self._penalty_matrix

    @property
    def n_neighbors(self):
        """:class:`int`: Maximum neighbours in the data event."""
        return self._n_neighbors

    def replace(self, **overrides):
        """New Variable sharing this one's data buffer; only search config differs.

        No copy: the buffer is this module's own frozen array, so sharing it is
        safe (``_trusted`` skips the copy). ``data`` and ``categorical`` cannot
        be overridden -- they define what the variable *is*; construct a new
        Variable instead.
        """
        if "data" in overrides or "categorical" in overrides:
            raise ValueError(
                "Variable.replace(): 'data' and 'categorical' cannot be "
                "overridden here -- they define what the variable is; "
                "construct a new Variable instead."
            )
        unknown = set(overrides) - SEARCH_FIELDS
        if unknown:
            raise ValueError(
                f"Variable.replace(): unknown field(s) {sorted(unknown)!r}; "
                f"valid fields are {sorted(SEARCH_FIELDS)!r}."
            )
        kwargs = dict(
            categorical=self._categorical,
            distance=self._distance,
            weight=self._weight,
            n_neighbors=self._n_neighbors,
            max_radius=self._max_radius,
            penalty_matrix=self._penalty_matrix,
            distance_power=self._distance_power,
            cond_weight=self._cond_weight,
        )
        kwargs.update(overrides)
        # data/categorical are unchanged, so has_nan is already known --
        # suppress the NaN warning re-firing on every replace().
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            variable = Variable(
                self._name, self._data, _trusted=True, **kwargs
            )
        return variable

    def __repr__(self):
        parts = [
            f"Variable({self._name!r}, shape={self._data.shape}",
            f"categorical={self._categorical}",
            f"distance={self._distance!r}",
            f"n_neighbors={self._n_neighbors}",
        ]
        if self._max_radius is not None:
            parts.append(f"max_radius={self._max_radius!r}")
        if self._penalty_matrix is not None:
            parts.append(f"penalty_matrix={self._penalty_matrix.shape!r}")
        return ", ".join(parts) + ")"


class TrainingImage:
    """Training image for multiple point statistics simulation.

    The MPS analogue of :class:`gstools.CovModel`: encapsulates training
    data and the distance function for comparing data events.

    Parameters
    ----------
    data : numpy.ndarray, Variable, or list or tuple of Variable
        A bare array creates a variable named ``"field"``. Preconfigured
        variables keep their names and declaration order. A collection with
        one variable behaves like a single Variable.
    categorical : :class:`bool`, optional
        Whether the variable is categorical (univariate TIs only). Default: ``True``.
    distance : :class:`str`, optional
        Distance metric for continuous variables (univariate TIs only):
        ``"l1"`` (default), ``"l2"``, ``"lp"`` (p > 0), ``"variation"``,
        ``"variation<p>"``. Needs ``categorical=False`` unless ``"l1"``.
    n_neighbors : :class:`int`, optional
        Maximum neighbours in the data event (univariate TIs only). Default: 32.
    max_radius : :class:`float` or None, optional
        Exclude SG neighbours beyond this distance (univariate TIs only). Default: None.
    penalty_matrix : array-like, optional
        Categorical mismatch costs for bare-array input. See :class:`Variable`
        for the required shape and category codes.
    distance_power : :class:`float`, optional
        Exponent δ for spatial-decay weighting of neighbours
        (:ref:`Mariethoz et al. (2010) <mps-mariethoz2010>`).
        Applied to **all** distance types.
        ``0.0`` → uniform weights (oracle-compatible default).
        ``1.0`` → closer neighbours weighted more heavily. Bare-array
        (univariate) sugar only — set it on each :class:`Variable` otherwise.
    cond_weight : :class:`float`, optional
        Weight multiplier for conditioning nodes of this variable. Bare-array
        (univariate) sugar only — set it on each :class:`Variable` otherwise.

    Raises
    ------
    TypeError
        If ``data`` is an empty list or holds a non-:class:`Variable`.
    ValueError
        If bare-array arguments are given with :class:`Variable` input,
        variable names repeat, shapes differ, or weights are mixed (some
        ``None``) or sum to zero.

    Examples
    --------
    >>> import numpy as np
    >>> import gstools as gs
    >>> ti = gs.mps.TrainingImage(np.zeros((100, 100)))
    >>> ti.shape
    (100, 100)
    >>> ti_mv = gs.mps.TrainingImage(
    ...     [
    ...         gs.mps.Variable("a", np.zeros((10, 10))),
    ...         gs.mps.Variable("b", np.ones((10, 10)), categorical=False),
    ...     ]
    ... )
    >>> ti_mv.weights
    {'a': 0.5, 'b': 0.5}
    """

    def __init__(
        self,
        data,
        *,
        categorical=_SENTINEL,
        distance=_SENTINEL,
        n_neighbors=_SENTINEL,
        max_radius=_SENTINEL,
        penalty_matrix=_SENTINEL,
        distance_power=_SENTINEL,
        cond_weight=_SENTINEL,
    ):
        sugar_kwargs = {
            "categorical": categorical,
            "distance": distance,
            "n_neighbors": n_neighbors,
            "max_radius": max_radius,
            "penalty_matrix": penalty_matrix,
            "distance_power": distance_power,
            "cond_weight": cond_weight,
        }
        given = {k: v for k, v in sugar_kwargs.items() if v is not _SENTINEL}

        if isinstance(data, (list, tuple)):
            if given:
                raise ValueError(
                    f"TrainingImage: {sorted(given)!r} are array-input "
                    "sugar keyword arguments and have no effect when data "
                    "is a list of Variable objects (each Variable already "
                    "carries its own search config). Configure them on the "
                    "Variable instead, or omit them here."
                )
            self._init_from_variables(list(data))
        elif isinstance(data, Variable):
            if given:
                raise ValueError(
                    f"TrainingImage: {sorted(given)!r} are array-input "
                    "sugar keyword arguments and have no effect when data "
                    "is a pre-built Variable (it already carries its own "
                    "search config). Configure them on the Variable "
                    "instead, or omit them here."
                )
            self._init_from_variables([data])
        else:
            self._init_from_variables([Variable(ANON_NAME, data, **given)])

    def _init_from_variables(self, var_list):
        if not var_list or not all(isinstance(v, Variable) for v in var_list):
            raise TypeError(
                "TrainingImage: data must be a numpy.ndarray (univariate) or a "
                "non-empty list of Variable objects (multivariate)."
            )
        names = [v.name for v in var_list]
        if len(set(names)) != len(names):
            raise ValueError(
                f"TrainingImage: Variable names must be unique, got {names!r}."
            )
        shapes = {v.data.shape for v in var_list}
        if len(shapes) != 1:
            raise ValueError(
                "TrainingImage: All variables must have the same shape."
            )
        self._multivariate = len(var_list) > 1
        self._variables = list(var_list)
        self._var_map = {v.name: v for v in self._variables}
        self._shape = shapes.pop()
        self._has_nan = any(v.has_nan for v in self._variables)

        # Weight normalization: all-None → uniform 1/m; all-explicit → normalize;
        # mixed → error.
        raw = [v.weight for v in var_list]
        n = len(var_list)
        if n == 1 or all(w is None for w in raw):
            self._normalized_weights = {v.name: 1.0 / n for v in var_list}
        elif any(w is None for w in raw):
            raise ValueError(
                "TrainingImage: mixing None and explicit weights is not allowed. "
                "Either specify weight on every Variable or on none."
            )
        else:
            # Normalize after scaling by the largest positive weight:
            # summing raw weights first overflows to inf for large finite
            # inputs such as [1e308, 1e308] and then normalizes to [0, 0],
            # violating the sum-to-one joint-distance contract. Dividing by the
            # max keeps every term in [0, 1]; the result is invariant to a
            # common positive rescaling of the weights.
            scale = max(raw)
            if scale <= 0:
                raise ValueError(
                    "TrainingImage: sum of weights must be positive."
                )
            scaled = [w / scale for w in raw]
            total = sum(scaled)
            self._normalized_weights = {
                v.name: s / total for v, s in zip(var_list, scaled)
            }

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def has_nan(self):
        """:class:`bool`: True if any Variable contains NaN."""
        return self._has_nan

    @property
    def _sole_variable(self):
        """The single Variable of a univariate TI, whatever its name."""
        return next(iter(self._var_map.values()))

    @property
    def data(self):
        """:class:`numpy.ndarray` or None: Raw data for univariate TIs; None for MV."""
        if self._multivariate:
            return None
        return self._sole_variable.data

    @property
    def ndim(self):
        """:class:`int`: Number of spatial dimensions."""
        return len(self._shape)

    @property
    def shape(self):
        """:class:`tuple`: Shape of the training image."""
        return self._shape

    @property
    def multivariate(self):
        """:class:`bool`: True for Variable-list TIs; False for bare-array TIs."""
        return self._multivariate

    @property
    def variables(self):
        """:class:`list` of :class:`Variable`: All variables (univariate has one entry)."""
        return list(self._variables)

    @property
    def weights(self):
        """:class:`dict`: Normalized weights by variable name."""
        return dict(self._normalized_weights)

    def variable(self, name=_SENTINEL):
        """Return the live Variable by name, or the sole variable if called with no argument.

        Parameters
        ----------
        name : str, optional
            Variable name. Omit to return the single variable of a one-variable TI.

        Returns
        -------
        Variable
        """
        if name is _SENTINEL:
            if len(self._variables) != 1:
                raise TypeError(
                    "variable() with no argument requires exactly one variable; "
                    f"this TI has {len(self._variables)}."
                )
            return self._variables[0]
        if name not in self._var_map:
            raise KeyError(f"TrainingImage: no variable named {name!r}.")
        return self._var_map[name]

    def _validate_window_slices(self, slices):
        """Normalize/validate window slices: unit step, in-bounds, non-degenerate."""
        if isinstance(slices, slice):
            slices = (slices,)
        try:
            slices = tuple(slices)
        except TypeError:
            raise ValueError(
                f"TrainingImage.window: expected a tuple of {self.ndim} "
                f"slice objects (one per dimension), got {slices!r}."
            )
        if len(slices) != self.ndim or not all(
            isinstance(s, slice) for s in slices
        ):
            raise ValueError(
                f"TrainingImage.window: expected a tuple of {self.ndim} "
                f"slice objects (one per dimension), got {slices!r}."
            )
        out = []
        for d, sl in enumerate(slices):
            if sl.step not in (None, 1):
                raise ValueError(
                    f"TrainingImage.window: axis {d} has step {sl.step!r}; "
                    "only unit-step slices are allowed — a strided slice "
                    "subsamples the TI and destroys pattern continuity."
                )
            start = 0 if sl.start is None else int(sl.start)
            stop = self._shape[d] if sl.stop is None else int(sl.stop)
            if start < 0 or stop > self._shape[d]:
                raise ValueError(
                    f"TrainingImage.window: slice {start}:{stop} on axis {d} "
                    f"is out of bounds for TI shape {self._shape!r} "
                    "(negative indices are not supported)."
                )
            if stop - start < 1:
                raise ValueError(
                    f"TrainingImage.window: slice {start}:{stop} on axis {d} "
                    "is degenerate (empty)."
                )
            out.append(slice(start, stop))
        return tuple(out)

    def window(self, slices):
        """Return a TrainingImage **view** over a sub-region of this TI.

        Supports zonated simulation from sub-regions of one large TI
        (Mariethoz et al. 2010, para [40]) without copying data. Per-variable
        ``d_max`` is recomputed from the sliced data; all other per-variable
        settings carry over unchanged.

        Parameters
        ----------
        slices : tuple of :class:`slice`
            One unit-step, in-bounds, non-degenerate slice per dimension,
            e.g. ``np.s_[:250, 300:]``. A single slice is accepted for 1-D.

        Returns
        -------
        TrainingImage
            A view sharing this TI's data buffers.
        """
        slices = self._validate_window_slices(slices)
        new_vars = [_view_variable(v, slices) for v in self._variables]
        return (
            TrainingImage(new_vars)
            if self._multivariate
            else TrainingImage(new_vars[0])
        )

    @property
    def categorical(self):
        """:class:`bool`: Whether the variable is categorical (univariate TIs only)."""
        if self._multivariate:
            raise AttributeError(
                "TrainingImage.categorical is not available for multivariate TIs. "
                "Use ti.variable(name).categorical."
            )
        return self._sole_variable.categorical

    @property
    def distance_type(self):
        """:class:`str`: Distance metric string (univariate TIs only)."""
        if self._multivariate:
            raise AttributeError(
                "TrainingImage.distance_type is not available for multivariate TIs. "
                "Use ti.variable(name).distance."
            )
        return self._sole_variable.distance

    @property
    def distance_power(self):
        """:class:`float`: Spatial-decay exponent δ (univariate TIs only).

        Per-variable for multivariate TIs; use ``ti.variable(name).distance_power``.
        """
        if self._multivariate:
            raise AttributeError(
                "TrainingImage.distance_power is not available for multivariate "
                "TIs. Use ti.variable(name).distance_power."
            )
        return self._sole_variable.distance_power

    def __repr__(self):
        if self._multivariate:
            names = [v.name for v in self._variables]
            return f"TrainingImage(variables={names!r}, shape={self.shape})"
        v = self._sole_variable
        return (
            f"TrainingImage(shape={self.shape}, "
            f"categorical={v.categorical}, "
            f"distance={v.distance!r})"
        )


def _post_pass_n_neighbors(post_ti, p_f):
    """Post-pass ``n_neighbors`` per variable: ``round(n / p_f)``, floored at 1.

    Raises ``ValueError`` when a ``distance="variation"`` variable would get
    fewer than 2 neighbours (a one-point event has no local mean).
    """
    n_k = {}
    for v in post_ti.variables:
        n = max(1, int(round(v.n_neighbors / p_f)))
        if v.variation_p_norm is not None and n < 2:
            raise ValueError(
                "post-processing: "
                + (f"variable {v.name!r}" if v.name is not None else "the TI")
                + " has distance='variation' "
                f"with n_neighbors={v.n_neighbors}; post_processing_factor="
                f"{p_f:g} gives {n} post-pass neighbour(s), but variation "
                "needs >= 2."
            )
        n_k[v.name] = n
    return n_k
