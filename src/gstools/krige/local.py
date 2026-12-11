"""
GStools subpackage providing the interface to the local kriging backend.

.. currentmodule:: gstools.krige.local

Local (moving-neighborhood) kriging is used by :any:`Krige`, when a
``local_radius`` is given. This module only holds the call to GSTools-Core.
"""

from gstools_core import CovModel as CovModelGSC
from gstools_core import calc_field_krige_local as calc_field_krige_local_gsc

__all__ = []


# model classes the local kriging backend implements, with their
# GSTools-Core constructor
_CORE_MODELS = {
    "Gaussian": CovModelGSC.gaussian,
    "Exponential": CovModelGSC.exponential,
    "Matern": CovModelGSC.matern,
    "Spherical": CovModelGSC.spherical,
}


def _cov_model_to_core(model):
    """
    Convert a :any:`gstools.CovModel` to the GSTools-Core ``CovModel``.

    Only ``var``, ``len_rescaled`` (the length scale divided by the
    rescale factor) and ``nugget`` (and, for Matern, ``nu``) are passed.
    """
    if model.name not in _CORE_MODELS:
        raise NotImplementedError(
            "Krige: local kriging does not (yet) support the "
            f"'{model.name}' covariance model; supported: "
            f"{tuple(_CORE_MODELS)}."
        )
    kwargs = {
        "var": model.var,
        "len_rescaled": model.len_rescaled,
        "nugget": model.nugget,
    }
    if model.name == "Matern":
        kwargs["nu"] = model.nu
    return _CORE_MODELS[model.name](**kwargs)


def _calc_field_krige_local(
    cond_pos,
    cond_val,
    target_pos,
    model,
    cond_err,
    drift_cond,
    drift_target,
    unbiased,
    exact,
    local_radius,
    min_neighbors=1,
    return_var=True,
    num_threads=None,
):
    """
    A wrapper function for calling the local krige algorithm (Rust).

    ``cond_val`` has the shape ``(field_no, cond_no)``: one row per field
    (NaN = missing in that field), a single field is one row. Returns
    ``field`` and ``error`` with the shape ``(field_no, pnt_cnt)`` and a dict
    with statistics. ``error`` is None if not ``return_var``.
    """
    return calc_field_krige_local_gsc(
        cond_pos,
        cond_val,
        target_pos,
        _cov_model_to_core(model),
        cond_err,
        drift_cond,
        drift_target,
        unbiased,
        exact,
        local_radius,
        min_neighbors=min_neighbors,
        return_var=return_var,
        num_threads=num_threads,
    )
