"""
GStools subpackage providing the interface to the local kriging backend.

.. currentmodule:: gstools.krige.local

Local (moving-neighborhood) kriging is used by :any:`Krige`, when a
``local_radius`` is given. This module only holds the call to GSTools-Core.
"""

import json

from gstools_core import calc_field_krige_local as calc_field_krige_local_gsc

__all__ = []


# model classes GSTools-Core's CovModelSpec (covmodel_spec.rs) currently
# implements; the JSON "type" tag is just the lowercased class name for
# all four
_CORE_MODEL_TYPES = ("Gaussian", "Exponential", "Matern", "Spherical")


def _cov_model_to_json(model):
    """
    Serialize a :any:`gstools.CovModel` to the JSON wire format the
    GSTools-Core Rust backend expects (``CovModelSpec`` in
    ``covmodel_spec.rs``: a ``{"type": ..., ...}``-tagged enum).

    Only ``var``/``len_scale``/``nugget`` (and, for Matern, ``nu``) travel
    over the wire. The backend always applies the default rescale factor of
    the model, so a custom one is included in ``len_scale``.
    """
    if model.name not in _CORE_MODEL_TYPES:
        raise NotImplementedError(
            "Krige: local kriging does not (yet) support the "
            f"'{model.name}' covariance model; supported: "
            f"{_CORE_MODEL_TYPES}."
        )
    spec = {
        "type": model.name.lower(),
        "var": model.var,
        "len_scale": model.len_scale
        * (model.default_rescale() / model.rescale),
        "nugget": model.nugget,
    }
    if model.name == "Matern":
        spec["nu"] = model.nu
    return json.dumps(spec)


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

    ``cond_val`` has the shape ``(cond_no, field_no)``: one column per field
    (NaN = missing in that field), a single field is one column. Returns
    ``field`` and ``error`` with the shape ``(pnt_cnt, field_no)`` and a dict
    with statistics. ``error`` is None if not ``return_var``.
    """
    return calc_field_krige_local_gsc(
        cond_pos,
        cond_val,
        target_pos,
        _cov_model_to_json(model),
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
