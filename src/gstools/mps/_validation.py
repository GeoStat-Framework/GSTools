"""Small shared validators for DS counts and float64 representation."""

import numbers

import numpy as np


def read_only_copy(arr):
    """Return a private, non-writeable copy of ``arr``."""
    arr = np.array(arr)
    arr.flags.writeable = False
    return arr


def condition_values(values, categorical, context):
    """Return hard conditioning values as float64, NaN marking missing ones.

    This is the single check for conditioning values: they must be float64,
    and not be infinity.
    """
    _validate_real_data(values, categorical, context)
    result = np.asarray(values, dtype=np.double)
    if np.isinf(result).any():
        raise ValueError(
            f"{context}: conditioning values must not contain infinity; "
            "use NaN for unconditioned values."
        )
    return result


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


def _validate_real_data(values, categorical, context):
    """Require real numeric arrays with values representable in float64.

    Python integers make the comparison safe at signed/unsigned endpoints.
    Exactly representable large powers of two remain supported. This checks
    representation, not whether a value is a valid penalty matrix index.
    """
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(
            f"{context}: expected real numeric data, got dtype {array.dtype}."
        )
    if array.dtype.kind == "f" and array.dtype.itemsize > 8:
        with np.errstate(over="ignore", under="ignore"):
            finite = array[np.isfinite(array)]
            if np.any(finite != finite.astype(np.float64).astype(array.dtype)):
                raise ValueError(
                    f"{context}: values must be exactly representable in float64."
                )
    if array.dtype.kind in "iu" and array.size:
        if int(array.min()) >= -(2**53) and int(array.max()) <= 2**53:
            return
        integers = np.unique(array)
    elif not isinstance(values, np.ndarray):
        # Mixed Python integers and floats can lose bits during np.asarray.
        integers = (
            v
            for v in np.asarray(values, dtype=object).flat
            if isinstance(v, numbers.Integral) and abs(int(v)) > 2**53
        )
    else:
        return
    for value in integers:
        integer = int(value)
        if int(float(integer)) != integer:
            remedy = (
                "recode categorical labels to small integer codes"
                if categorical
                else "center/rescale continuous values before float64 conversion"
            )
            raise ValueError(
                f"{context}: integer value {integer} is not exactly representable "
                f"in the float64 DS engine; {remedy}."
            )
