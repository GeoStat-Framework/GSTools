"""
GStools subpackage providing tools for Kriging.

.. currentmodule:: gstools.krige.tools

The following classes and functions are provided

.. autosummary::
   set_condition
   get_drift_functions
"""

from itertools import combinations_with_replacement

import numpy as np

__all__ = ["set_condition", "get_drift_functions"]


def set_condition(cond_pos, cond_val, dim, stacked=False):
    """
    Set the conditions for kriging.

    Parameters
    ----------
    cond_pos : :class:`list`
        the position tuple of the conditions (x, [y, z])
    cond_val : :class:`numpy.ndarray`
        the values of the conditions (nan values will be ignored)
    dim : :class:`int`, optional
        Spatial dimension
    stacked : :class:`bool`, optional
        Whether 2D ``cond_val`` with shape ``(field_no, cond_no)`` are allowed
        (multiple fields). Then all points are kept and nan marks a missing
        value in that field only. All other shapes are flattened to a single
        field, as without ``stacked``. Default: False

    Raises
    ------
    ValueError
        If the given data does not match the given dimension.

    Returns
    -------
    cond_pos : :class:`list`
        the error checked cond_pos with all finite values
    cond_val : :class:`numpy.ndarray`
        the error checked cond_val for all finite cond_pos values
    """
    # convert the input for right shapes and dimension checks
    cond_val = np.asarray(cond_val, dtype=np.double)
    cond_pos = np.asarray(cond_pos, dtype=np.double).reshape(dim, -1)
    cond_no = len(cond_pos[0])
    # multiple fields: (field_no, cond_no), all other shapes are flattened
    if stacked and cond_val.ndim == 2 and cond_val.shape[1] == cond_no:
        return cond_pos, cond_val.copy()
    multi = cond_val.ndim == 2
    shape = cond_val.shape
    cond_val = cond_val.reshape(-1)
    if cond_no != len(cond_val):
        msg = (
            "Please check your 'cond_pos' and 'cond_val' parameters. "
            "The shapes do not match."
        )
        if stacked:
            msg += (
                f" 'cond_val' has the shape {shape}, but needs "
                f"{cond_no} values for a single field or the shape "
                f"(field_no, {cond_no}) for multiple fields."
            )
        elif multi:
            msg += " Multiple fields (2D 'cond_val') need a 'local_radius'."
        raise ValueError(msg)
    mask = np.isfinite(cond_val)
    return cond_pos[:, mask], cond_val[mask]


def get_drift_functions(dim, drift_type):
    """
    Get functions for a given drift type in universal kriging.

    Parameters
    ----------
    dim : :class:`int`
        Given dimension.
    drift_type : :class:`str` or :class:`int`
        Drift type: 'linear' or 'quadratic' or an integer for the polynomial
        order of the drift type. (linear equals 1, quadratic equals 2 ...)

    Returns
    -------
    :class:`list` of :any:`callable`
        List of drift functions.
    """
    if drift_type in ["lin", "linear"]:
        drift_type = 1
    elif drift_type in ["quad", "quadratic"]:
        drift_type = 2
    else:
        drift_type = int(drift_type)
    drift_functions = []
    for d in range(drift_type):
        selects = combinations_with_replacement(range(dim), d + 1)
        for select in selects:
            drift_functions.append(_f_factory(select))
    return drift_functions


def _f_factory(select):
    def f(*pos):
        res = 1.0
        for i in select:
            res *= np.asarray(pos[i])
        return res

    return f
