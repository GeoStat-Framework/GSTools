"""Small shared validators for DS counts and float64 representation."""

import numbers

import numpy as np


def read_only_copy(arr):
    """Return a private, non-writeable copy of ``arr``."""
    arr = np.array(arr)
    arr.flags.writeable = False
    return arr


def exact_count(value, *, minimum, context):
    """Return ``value`` as an int.

    Raises ``ValueError`` for bool, fractional, non-finite or text input and
    for ``value < minimum``.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{context} must be an integer, not a bool, got {value!r}"
        )
    if isinstance(value, numbers.Integral):
        result = int(value)
    elif isinstance(value, numbers.Real) and np.isfinite(value):
        result = int(value)
        if value != result:
            raise ValueError(f"{context} must be an integer, got {value!r}")
    else:
        raise ValueError(f"{context} must be an integer, got {value!r}")
    if result < minimum:
        raise ValueError(f"{context} must be >= {minimum}, got {value!r}")
    return result


def check_float64_integers(values, categorical, context):
    """Raise ``ValueError`` for integer values that change under float64 conversion."""
    if isinstance(values, np.ndarray):
        array = values
        if not np.issubdtype(array.dtype, np.integer) or not array.size:
            return
        if int(array.min()) >= -(2**53) and int(array.max()) <= 2**53:
            return
        integers = (int(v) for v in np.unique(array))
    else:  # Python ints would be rounded by np.asarray, so check them as given
        flat = np.asarray(values, dtype=object).ravel()
        integers = (
            int(v)
            for v in flat
            if isinstance(v, numbers.Integral) and not isinstance(v, bool)
        )
    for integer in integers:
        try:
            exact = int(float(integer)) == integer
        except OverflowError:
            exact = False
        if not exact:
            remedy = (
                "recode categorical labels to small integer codes"
                if categorical
                else "center/rescale continuous values before float64 conversion"
            )
            raise ValueError(
                f"{context}: integer value {integer} is not exactly representable "
                f"in the float64 DS engine; {remedy}."
            )
