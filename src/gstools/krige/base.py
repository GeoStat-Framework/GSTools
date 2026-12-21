"""
GStools subpackage providing a base class for kriging.

.. currentmodule:: gstools.krige.base

The following classes are provided

.. autosummary::
   Krige
"""

import collections
import warnings

import numpy as np
import scipy.linalg as spl
from gstools_core import calc_field_krige, calc_field_krige_and_variance
from scipy.spatial.distance import cdist

from gstools import config
from gstools.field.base import Field
from gstools.krige.local import _calc_field_krige_local
from gstools.krige.tools import get_drift_functions, set_condition
from gstools.tools.geometric import rotated_main_axes
from gstools.tools.misc import eval_func
from gstools.variogram import vario_estimate

__all__ = ["Krige"]


P_INV = {"pinv": spl.pinv, "pinvh": spl.pinvh}
"""dict: Standard pseudo-inverse routines"""


class Krige(Field):
    """
    A Swiss Army knife for kriging.

    A Kriging class enabling the basic kriging routines:
    Simple-, Ordinary-, Universal-, External Drift-
    and detrended/regression-Kriging as well as
    Kriging the Mean [Wackernagel2003]_.

    By default, all conditioning points are used for every target point
    (global kriging). If a ``local_radius`` is given, only the conditioning
    points within this radius are used (local kriging, see Notes),
    optionally only the nearest ``max_neighbors`` of them.

    Parameters
    ----------
    model : :any:`CovModel`
        Covariance Model used for kriging.
    cond_pos : :class:`list`
        tuple, containing the given condition positions (x, [y, z])
    cond_val : :class:`numpy.ndarray`
        the values of the conditions (nan values will be ignored).
        For local kriging, this can also be 2D with shape
        ``(field_no, cond_no)`` to krige multiple fields at once (see Notes),
        even with a single field (``field_no = 1``). Other shapes with
        ``cond_no`` values, e.g. ``(cond_no, 1)``, are a single field.
    drift_functions : :class:`list` of :any:`callable`, :class:`str` or :class:`int`
        Either a list of callable functions, an integer representing
        the polynomial order of the drift or one of the following strings:

            * "linear" : regional linear drift (equals order=1)
            * "quadratic" : regional quadratic drift (equals order=2)

    ext_drift : :class:`numpy.ndarray` or :any:`None`, optional
        the external drift values at the given cond. positions.
    mean : :class:`float`, optional
        mean value used to shift normalized conditioning data.
        Could also be a callable. The default is None.
    normalizer : :any:`None` or :any:`Normalizer`, optional
        Normalizer to be applied to the input data to gain normality.
        The default is None.
    trend : :any:`None` or :class:`float` or :any:`callable`, optional
        A callable trend function. Should have the signature: f(x, [y, z, ...])
        This is used for detrended kriging, where the trended is subtracted
        from the conditions before kriging is applied.
        This can be used for regression kriging, where the trend function
        is determined by an external regression algorithm.
        If no normalizer is applied, this behaves equal to 'mean'.
        The default is None.
    unbiased : :class:`bool`, optional
        Whether the kriging weights should sum up to 1, so the estimator
        is unbiased. If unbiased is `False` and no drifts are given,
        this results in simple kriging.
        Default: True
    exact : :class:`bool`, optional
        Whether the interpolator should reproduce the exact input values.
        If `False`, `cond_err` is interpreted as measurement error
        at the conditioning points and the result will be more smooth.
        Default: False
    cond_err : :class:`str`, :class :class:`float` or :class:`list`, optional
        The measurement error at the conditioning points.
        Either "nugget" to apply the model-nugget, a single value applied to
        all points or an array with individual values for each point.
        The "exact=True" variant only works with "cond_err='nugget'".
        Default: "nugget"
    pseudo_inv : :class:`bool`, optional
        Whether the kriging system is solved with the pseudo inverted
        kriging matrix. If `True`, this leads to more numerical stability
        and redundant points are averaged. But it can take more time.
        Not used for local kriging.
        Default: True
    pseudo_inv_type : :class:`str` or :any:`callable`, optional
        Here you can select the algorithm to compute the pseudo-inverse matrix:

            * `"pinv"`: use `pinv` from `scipy` which uses `SVD`
            * `"pinvh"`: use `pinvh` from `scipy` which uses eigen-values

        If you want to use another routine to invert the kriging matrix,
        you can pass a callable which takes a matrix and returns the inverse.
        Not used for local kriging.
        Default: `"pinv"`
    fit_normalizer : :class:`bool`, optional
        Whether to fit the data-normalizer to the given conditioning data.
        Default: False
    fit_variogram : :class:`bool`, optional
        Whether to fit the given variogram model to the data.
        Directional variogram fitting is triggered by setting
        any anisotropy factor of the model to anything unequal 1
        but the main axes of correlation are taken from the model
        rotation angles. If the model is a spatio-temporal latlon
        model, this will raise an error.
        This assumes the sill to be the data variance and with
        standard bins provided by the :any:`standard_bins` routine.
        Default: False
    local_radius : :class:`float` or :any:`None`, optional
        Search radius for local kriging, in the isotropic distance of the
        model: only conditioning points within this distance are used for a
        target point. Can be ``np.inf`` to only limit the number of
        neighbors with ``max_neighbors``.
        If None, all points are used (global kriging).
        Default: None
    max_neighbors : :class:`int` or :any:`None`, optional
        Maximal number of neighbors for local kriging: only the nearest
        ``max_neighbors`` conditioning points within ``local_radius`` are
        used for a target point. If None, there is no limit.
        Default: None

    Notes
    -----
    If you have changed any properties in the class, you can update the kriging
    setup by calling :any:`Krige.set_condition` without any arguments.

    **Local kriging** (``local_radius`` is given) solves a small kriging system
    for every target point instead of one system with all conditioning points:

    * With ``max_neighbors``, every field uses the nearest ``max_neighbors``
      conditioning points with a value in that field. This limits the size
      of the kriging systems for a large ``local_radius``.
    * Target points without neighbors (or with fewer than ``min_neighbors``)
      get nan. Their number is given in the statistics of the call
      (``return_stats=True``, ``"n_skipped"``).
    * All drift terms are dropped for target points with too few neighbors
      to estimate them, which then results in ordinary kriging
      (or simple kriging, if not ``unbiased``)::

          n_neighbors <= unbiased + drift_no   ->   no drift terms

      The same applies if the drift at the target contradicts the drift at
      the neighbors, e.g. for an external drift with the same value at all
      neighbors (flat terrain) and another one at the target. The data then
      hold no information on how the field changes with the drift.
      Both cases are given in the statistics (``"n_without_drift"``).
      Without ``return_stats=True``, a warning gives their number.

    * Multiple fields can be kriged at once with 2D ``cond_val`` of shape
      ``(field_no, cond_no)``, where nan marks a missing value in that field
      only. The results then have the shape ``(field_no, *field_shape)``.
      Kriging weights are reused for all fields with the same neighbors.
      The results are not stored by default (see ``store`` in
      :any:`Krige.__call__`).
      Fitting a normalizer or variogram is not possible in this case.
    * :any:`Krige.get_mean`, ``only_mean`` and ``chunk_size`` are not
      available.

    Local kriging skips the global kriging routines (kriging matrix and
    vectors, summation). Subclasses that override them have to set
    ``supports_local = False``.

    References
    ----------
    .. [Wackernagel2003] Wackernagel, H.,
           "Multivariate geostatistics",
           Springer, Berlin, Heidelberg (2003)
    """

    valid_value_types = ["scalar"]
    """:class:`list` of :class:`str`: valid field value types."""

    default_field_names = ["field", "krige_var", "mean_field"]
    """:class:`list`: Default field names."""

    supports_local = True
    """:class:`bool`: Whether local kriging (``local_radius``) is supported."""

    def __init__(
        self,
        model,
        cond_pos,
        cond_val,
        drift_functions=None,
        ext_drift=None,
        mean=None,
        normalizer=None,
        trend=None,
        unbiased=True,
        exact=False,
        cond_err="nugget",
        pseudo_inv=True,
        pseudo_inv_type="pinv",
        fit_normalizer=False,
        fit_variogram=False,
        *,
        local_radius=None,
        max_neighbors=None,
    ):
        super().__init__(model, mean=mean, normalizer=normalizer, trend=trend)
        self._unbiased = bool(unbiased)
        self._exact = bool(exact)
        self._pseudo_inv = bool(pseudo_inv)
        self._pseudo_inv_type = None
        self.pseudo_inv_type = pseudo_inv_type
        # initialize private attributes
        self._cond_pos = None
        self._cond_val = None
        self._cond_err = None
        self._krige_mat = None
        self._krige_pos = None
        self._cond_drift = None
        self._local_radius = None
        self._max_neighbors = None
        self._cond_trend = None
        self._cond_ext_drift = np.array([])
        self._drift_functions = None
        self.local_radius = local_radius
        self.max_neighbors = max_neighbors
        self.set_drift_functions(drift_functions)
        self.set_condition(
            cond_pos,
            cond_val,
            ext_drift,
            cond_err,
            fit_normalizer,
            fit_variogram,
        )

    def __call__(
        self,
        pos=None,
        mesh_type="unstructured",
        ext_drift=None,
        chunk_size=None,
        only_mean=False,
        return_var=True,
        post_process=True,
        store=None,
        *,
        min_neighbors=1,
        num_threads=None,
        return_stats=False,
    ):
        """
        Generate the kriging field.

        The field is saved as `self.field` and is also returned.
        The error variance is saved as `self.krige_var` and is also returned.

        For multiple fields (2D conditioning values in local kriging), the
        results have the shape ``(field_no, *field_shape)``. They are only
        returned and not stored, unless ``store`` is given.

        Parameters
        ----------
        pos : :class:`list`, optional
            the position tuple, containing main direction and transversal
            directions (x, [y, z])
        mesh_type : :class:`str`, optional
            'structured' / 'unstructured'
        ext_drift : :class:`numpy.ndarray` or :any:`None`, optional
            the external drift values at the given positions (only for EDK)
        chunk_size : :class:`int`, optional
            Chunk size to cut down the size of the kriging system to prevent
            memory errors. Only for global kriging.
            Default: None
        only_mean : :class:`bool`, optional
            Whether to only calculate the mean of the kriging field.
            Only for global kriging.
            Default: `False`
        return_var : :class:`bool`, optional
            Whether to return the variance along with the field.
            Default: `True`
        post_process : :class:`bool`, optional
            Whether to apply mean, normalizer and trend to the field.
            Default: `True`
        store : :class:`str` or :class:`bool` or :class:`list`, optional
            Whether to store kriging fields (True/False) with default name
            or with specified names.
            The default is :any:`None`: :any:`True` for default names
            ["field", "krige_var"] or "mean_field" if `only_mean=True`,
            but :any:`False` for multiple fields to save memory.
        min_neighbors : :class:`int`, optional
            Target points with fewer neighbors are set to nan.
            Only for local kriging.
            Default: 1
        num_threads : :class:`int` or :any:`None`, optional
            Number of threads used. Only for local kriging.
            Default: :any:`None` (use ``gstools.config.NUM_THREADS``)
        return_stats : :class:`bool`, optional
            Whether to return statistics of the call. Only for local kriging.
            Default: `False`

        Returns
        -------
        field : :class:`numpy.ndarray`
            the kriged field or mean_field
        krige_var : :class:`numpy.ndarray`, optional
            the kriging error variance
            (if return_var is True and only_mean is False)
        stats : :class:`dict`, optional
            Statistics of the local kriging (if return_stats is True):
            number of solved systems (``n_solves``), reused weights
            (``n_hits_last``, ``n_hits_hash``), values set to nan because of
            too few neighbors or an unknown drift at the target point
            (``n_skipped``), values without drift terms because of too few
            neighbors or a contradicting drift (``n_without_drift``)
            and the most neighbor patterns of one
            target point (``max_masks_per_target``).
        """
        self._check_call_args(
            chunk_size, only_mean, min_neighbors, num_threads, return_stats
        )
        return_var &= not only_mean  # don't return variance when calc. mean
        fld_cnt = 2 if return_var else 1
        default = self.default_field_names[2] if only_mean else None
        if store is None:  # multiple fields could need a lot of memory
            store = not self.is_multi
        name, save = self.get_store_config(store, default, fld_cnt)

        iso_pos, shape = self.pre_pos(pos, mesh_type)
        pnt_cnt = len(iso_pos[0])

        field = np.empty(pnt_cnt, dtype=np.double)
        krige_var = np.empty(pnt_cnt, dtype=np.double) if return_var else None
        # local kriging
        if self.is_local:
            field, krige_var, stats = self._krige_local(
                iso_pos, ext_drift, return_var, min_neighbors, num_threads
            )
            if stats["n_without_drift"] and not return_stats:
                warnings.warn(
                    f"{self.name}: drift terms were dropped for "
                    f"{stats['n_without_drift']} of {field.size} values "
                    "(too few neighbors or a drift that contradicts the "
                    "drift at the neighbors, e.g. the same value at all "
                    "neighbors). Use return_stats=True for details.",
                    stacklevel=2,
                )
        # set constant mean if present and wanted
        elif only_mean and self.drift_no == 0:
            field[...] = self.get_mean(post_process=False)
        # execute the kriging routine
        else:
            # set chunk size
            chunk_size = pnt_cnt if chunk_size is None else int(chunk_size)
            chunk_no = int(np.ceil(pnt_cnt / chunk_size))
            ext_drift = self._pre_ext_drift(pnt_cnt, ext_drift)
            # iterate chunks
            for i in range(chunk_no):
                # get chunk slice for actual chunk
                chunk_slice = (
                    i * chunk_size,
                    min(pnt_cnt, (i + 1) * chunk_size),
                )
                c_slice = slice(*chunk_slice)
                # get RHS of the kriging system
                k_vec = self._get_krige_vecs(
                    iso_pos, chunk_slice, ext_drift, only_mean
                )
                # generate the raw kriging field and error variance
                self._summate(field, krige_var, c_slice, k_vec, return_var)
        # reshape field if we got a structured mesh and save it to class
        stacked = self.is_multi
        field = self.post_field(field, name[0], post_process, save[0], stacked)
        result = (field,)
        if return_var:  # care about the estimated error variance
            krige_var = np.maximum(self.model.sill - krige_var, 0)
            krige_var = self.post_field(
                krige_var, name[1], False, save[1], stacked
            )
            result += (krige_var,)
        if return_stats:
            result += (stats,)
        return result[0] if len(result) == 1 else result

    def _check_call_args(
        self, chunk_size, only_mean, min_neighbors, num_threads, return_stats
    ):
        """Check for arguments that are not available in the current mode."""
        if self.is_local:
            max_nb = self.max_neighbors
            if max_nb is not None and max_nb < max(min_neighbors, 1):
                raise ValueError(
                    f"Krige: max_neighbors ({max_nb}) has to be at least "
                    f"min_neighbors ({min_neighbors})."
                )
            if chunk_size is not None:
                raise ValueError(
                    "Krige: chunk_size is only available for global kriging."
                )
            if only_mean:
                raise NotImplementedError(
                    "Krige: only_mean is not implemented for local kriging."
                )
        elif (
            min_neighbors != 1
            or num_threads is not None
            or return_stats
            or self.max_neighbors is not None
        ):
            raise ValueError(
                "Krige: max_neighbors, min_neighbors, num_threads and "
                "return_stats are only available for local kriging. "
                "Please set a local_radius."
            )

    def _krige_local(
        self, iso_pos, ext_drift, return_var, min_neighbors, num_threads
    ):
        """
        Calculate the raw local kriging field and error variance.

        Returns
        -------
        field, krige_var : :class:`numpy.ndarray`
            Shape ``(pnt_cnt,)`` or ``(field_no, pnt_cnt)``. As in ``_summate``,
            the variance still has to be subtracted from the sill.
            ``krige_var`` is None if not ``return_var`` (not even computed).
        stats : :class:`dict`
            Statistics of the call.
        """
        pnt_cnt = len(iso_pos[0])
        ext_drift = self._pre_ext_drift(pnt_cnt, ext_drift)
        # drift functions need the anisotropic and rotated positions
        pos = self.model.anisometrize(iso_pos) if self.int_drift_no else None
        field, error, stats = _calc_field_krige_local(
            cond_pos=self._krige_pos,
            # (field_no, cond_no), a single field is one row
            cond_val=np.atleast_2d(self._prep_cond_val),
            target_pos=iso_pos,
            model=self.model,
            cond_err=np.array(
                np.broadcast_to(self.cond_err, self.cond_no), dtype=np.double
            ),
            drift_cond=self._cond_drift,
            drift_target=self._get_drift(pos, ext_drift, pnt_cnt),
            unbiased=self.unbiased,
            exact=self.exact,
            local_radius=self.local_radius,
            min_neighbors=min_neighbors,
            max_neighbors=self.max_neighbors,
            return_var=return_var,
            num_threads=(
                config.NUM_THREADS if num_threads is None else num_threads
            ),
        )
        # one row per field, a single field is 1D
        field = field if self.is_multi else field[0]
        if error is not None:
            error = error if self.is_multi else error[0]
        return field, error, stats

    def _summate(self, field, krige_var, c_slice, k_vec, return_var):
        if return_var:  # estimate error variance
            field[c_slice], krige_var[c_slice] = calc_field_krige_and_variance(
                self._krige_mat,
                k_vec,
                self._krige_cond,
                config.NUM_THREADS,
            )
        else:  # solely calculate the interpolated field
            field[c_slice] = calc_field_krige(
                self._krige_mat, k_vec, self._krige_cond, config.NUM_THREADS
            )

    def _inv(self, mat):
        # return pseudo-inverted matrix if wanted (numerically more stable)
        if self.pseudo_inv:
            # if the given type is a callable, call it
            if callable(self.pseudo_inv_type):
                return self.pseudo_inv_type(mat)
            # use the selected method to compute the pseudo-inverse matrix
            return P_INV[self.pseudo_inv_type](mat)
        # if no pseudo-inverse is wanted, calculate the real inverse
        return spl.inv(mat)

    def _get_krige_mat(self):
        """Calculate the inverse matrix of the kriging equation."""
        res = np.empty((self.krige_size, self.krige_size), dtype=np.double)
        # fill the kriging matrix with the covariance
        res[: self.cond_no, : self.cond_no] = self.model.covariance(
            self._get_dists(self._krige_pos)
        )
        # apply the measurement error (nugget by default)
        res[np.diag_indices(self.cond_no)] += self.cond_err
        # set unbias condition (weights have to sum up to 1)
        if self.unbiased:
            res[self.cond_no, : self.cond_no] = 1
            res[: self.cond_no, self.cond_no] = 1
        # set drift terms
        if self.drift_no > 0:
            drift = self._get_drift(
                self.cond_pos, self.cond_ext_drift, self.cond_no
            )
            res[-self.drift_no :, : self.cond_no] = drift
            res[: self.cond_no, -self.drift_no :] = drift.T
        # set lower right part of the matrix to 0
        res[self.cond_no :, self.cond_no :] = 0
        return self._inv(res)

    def _get_krige_vecs(
        self, pos, chunk_slice=(0, None), ext_drift=None, only_mean=False
    ):
        """Calculate the RHS of the kriging equation."""
        # determine the chunk size
        chunk_size = len(pos[0]) if chunk_slice[1] is None else chunk_slice[1]
        chunk_size -= chunk_slice[0]
        chunk_pos = None  # init value
        res = np.empty((self.krige_size, chunk_size), dtype=np.double)
        if only_mean:
            # set points to limit of the covariance to only get the mean
            res[: self.cond_no, :] = 0
        else:
            # get correct covariance functions (depending on exact values)
            cf = self.model.cov_nugget if self.exact else self.model.covariance
            res[: self.cond_no, :] = cf(
                self._get_dists(self._krige_pos, pos, chunk_slice)
            )
        # apply the unbiased condition
        if self.unbiased:
            res[self.cond_no, :] = 1
        # drift function need the anisotropic and rotated positions
        if self.int_drift_no > 0:
            chunk_pos = self.model.anisometrize(pos)[:, slice(*chunk_slice)]
        if self.ext_drift_no > 0:
            ext_drift = ext_drift[:, slice(*chunk_slice)]
        # apply drift terms
        if self.drift_no > 0:
            res[-self.drift_no :, :] = self._get_drift(
                chunk_pos, ext_drift, chunk_size
            )
        return res

    def _get_drift(self, pos, ext_drift, pnt_cnt):
        """
        Evaluate all drift terms (functional ones first, then external ones).

        Parameters
        ----------
        pos : :class:`numpy.ndarray` or :any:`None`
            Anisotropic and rotated positions for the drift functions.
        ext_drift : :class:`numpy.ndarray`
            External drift values at the positions.
        pnt_cnt : :class:`int`
            Number of points.

        Returns
        -------
        :class:`numpy.ndarray`
            Drift terms with shape ``(drift_no, pnt_cnt)``.
        """
        res = np.empty((self.drift_no, pnt_cnt), dtype=np.double)
        for i, f in enumerate(self.drift_functions):
            res[i] = f(*pos)
        if self.ext_drift_no > 0:
            res[self.int_drift_no :] = ext_drift
        return res

    def _pre_cond_err(self, cond_err, cond_no):
        """Check and format the measurement errors for cond_no conditions."""
        if isinstance(cond_err, str) and cond_err == "nugget":
            return cond_err
        if self.exact:
            raise ValueError(
                "krige.cond_err: measurement errors can't be given, "
                "when interpolator should be exact."
            )
        cond_err = np.asarray(cond_err, dtype=np.double).reshape(-1)
        if cond_err.size == 1:
            return cond_err.item()
        if cond_err.size != cond_no:
            raise ValueError(
                "krige.cond_err: wrong number of measurement errors."
            )
        return cond_err

    def _pre_ext_drift(self, pnt_cnt, ext_drift=None, set_cond=False):
        """
        Preprocessor for external drifts.

        Parameters
        ----------
        pnt_cnt : :class:`numpy.ndarray`
            Number of points of the mesh.
        ext_drift : :class:`numpy.ndarray` or :any:`None`, optional
            the external drift values at the given positions (only for EDK)
            For multiple external drifts, the first dimension
            should be the index of the drift term.
        set_cond : :class:`bool`, optional
            State if the given external drift is set for the conditioning
            points. Default: False

        Returns
        -------
        ext_drift : :class:`numpy.ndarray` or :any:`None`
            the drift values at the given positions
        """
        if ext_drift is not None:
            ext_drift = np.atleast_2d(np.asarray(ext_drift, dtype=np.double))
            if ext_drift.size == 0:  # treat empty array as no ext_drift
                return np.array([])
            if set_cond:
                if len(ext_drift.shape) > 2 or ext_drift.shape[1] != pnt_cnt:
                    raise ValueError("Krige: wrong number of ext. drifts.")
                return ext_drift
            ext_shape = np.shape(ext_drift)
            shape = (self.ext_drift_no, pnt_cnt)
            if self.drift_no > 1 and ext_shape[0] != self.ext_drift_no:
                raise ValueError("Krige: wrong number of external drifts.")
            if np.prod(ext_shape) != np.prod(shape):
                raise ValueError("Krige: wrong number of ext. drift values.")
            return np.asarray(ext_drift, dtype=np.double).reshape(shape)
        if not set_cond and self._cond_ext_drift.size > 0:
            raise ValueError("Krige: wrong number of ext. drift values.")
        return np.array([])

    def _get_dists(self, pos1, pos2=None, pos2_slice=(0, None)):
        """
        Calculate pairwise distances.

        Parameters
        ----------
        pos1 : :class:`tuple` of :class:`numpy.ndarray`
            the first position tuple
        pos2 : :class:`tuple` of :class:`numpy.ndarray`, optional
            the second position tuple. If none, the first one is taken.
        pos2_slice : :class:`tuple` of :class:`int`, optional
            Start and stop of slice for the pos2 array. Default: all values.

        Returns
        -------
        :class:`numpy.ndarray`
            Matrix containing the pairwise distances.
        """
        if pos2 is None:
            return cdist(pos1.T, pos1.T)
        return cdist(pos1.T, pos2.T[slice(*pos2_slice), ...])

    def get_mean(self, post_process=True):
        """Calculate the estimated mean of the detrended field.

        Parameters
        ----------
        post_process : :class:`bool`, optional
            Whether to apply field-mean and normalizer.
            Default: `True`

        Returns
        -------
        mean : :class:`float` or :any:`None`
            Mean of the Kriging System.

        Raises
        ------
        NotImplementedError
            For local kriging.

        Notes
        -----
        Only not ``None`` if the Kriging System has a constant mean.
        This means, no drift is given and the given field-mean is constant.
        The result is neglecting a potential given trend.
        """
        if self.is_local:
            raise NotImplementedError(
                "Krige: get_mean is not implemented for local kriging."
            )
        # if there are drift-terms, no constant mean can be calculated -> None
        # if mean should not be post-processed, it exists when no drift given
        if not self.has_const_mean and (post_process or self.drift_no > 0):
            return None
        res = 0.0  # for simple kriging return the given mean
        # correctly setting given mean
        mean = 0.0 if self.mean is None else self.mean
        # for ordinary kriging return the estimated mean
        if self.unbiased:
            # set the right side of the kriging system to the limit of cov.
            mean_est = np.concatenate((np.full_like(self.cond_val, 0.0), [1]))
            # execute the kriging routine with einsum
            res = np.einsum(
                "i,ij,j", self._krige_cond, self._krige_mat, mean_est
            )
        return self.normalizer.denormalize(res + mean) if post_process else res

    def set_condition(
        self,
        cond_pos=None,
        cond_val=None,
        ext_drift=None,
        cond_err=None,
        fit_normalizer=False,
        fit_variogram=False,
    ):
        """Set the conditions for kriging.

        This method could also be used to update the kriging setup, when
        properties were changed. Then you can call it without arguments.
        If the given arguments are wrong, the previous conditions are kept.

        Parameters
        ----------
        cond_pos : :class:`list`, optional
            the position tuple of the conditions (x, [y, z]). Default: current.
        cond_val : :class:`numpy.ndarray`, optional
            the values of the conditions (nan values will be ignored).
            Can be 2D with shape ``(field_no, cond_no)`` for local kriging
            (see :any:`Krige`).
            Default: current.
        ext_drift : :class:`numpy.ndarray` or :any:`None`, optional
            the external drift values at the given conditions (only for EDK)
            For multiple external drifts, the first dimension
            should be the index of the drift term. When passing `None`, the
            extisting external drift will be used.
        cond_err : :class:`str`, :class :class:`float`, :class:`list`, optional
            The measurement error at the conditioning points.
            Either "nugget" to apply the model-nugget, a single value applied
            to all points or an array with individual values for each point.
            The measurement error has to be <= nugget.
            The "exact=True" variant only works with "cond_err='nugget'".
            Default: "nugget"
        fit_normalizer : :class:`bool`, optional
            Whether to fit the data-normalizer to the given conditioning data.
            Default: False
        fit_variogram : :class:`bool`, optional
            Whether to fit the given variogram model to the data.
            Directional variogram fitting is triggered by setting
            any anisotropy factor of the model to anything unequal 1
            but the main axes of correlation are taken from the model
            rotation angles. If the model is a spatio-temporal latlon
            model, this will raise an error.
            This assumes the sill to be the data variance and with
            standard bins provided by the :any:`standard_bins` routine.
            Default: False
        """
        # only use existing external drift, if no new positions are given
        ext_drift = (
            self._cond_ext_drift
            if (ext_drift is None and cond_pos is None)
            else ext_drift
        )
        # use existing values or set default
        cond_pos = self._cond_pos if cond_pos is None else cond_pos
        cond_val = self._cond_val if cond_val is None else cond_val
        cond_err = self._cond_err if cond_err is None else cond_err
        cond_err = "nugget" if cond_err is None else cond_err  # default
        if cond_pos is None or cond_val is None:
            raise ValueError("Krige.set_condition: missing cond_pos/cond_val.")
        # check everything first, so wrong arguments don't change anything
        cond_pos, cond_val = set_condition(
            cond_pos, cond_val, self.dim, stacked=self.is_local
        )
        cond_no = len(cond_pos[0])
        cond_err = self._pre_cond_err(cond_err, cond_no)
        ext_drift = self._pre_ext_drift(cond_no, ext_drift, set_cond=True)
        if not np.all(np.isfinite(cond_pos)):
            raise ValueError("Krige: cond_pos has non-finite values.")
        if cond_val.ndim == 2 and (fit_normalizer or fit_variogram):
            raise NotImplementedError(
                "Krige: fit_normalizer and fit_variogram are not "
                "implemented for multiple fields (2D cond_val)."
            )
        if fit_variogram and self.model.latlon and self.model.temporal:
            msg = "Krige: can't fit variogram for spatio-temporal latlon data."
            raise ValueError(msg)
        # set the conditions
        self._cond_pos, self._cond_val = cond_pos, cond_val
        self._cond_err, self._cond_ext_drift = cond_err, ext_drift
        if fit_normalizer:  # fit normalizer to detrended data
            self.normalizer.fit(self.cond_val - self.cond_trend)
        if fit_variogram:  # fitting model to empirical variogram of data
            # normalize field
            field = self.normalizer.normalize(self.cond_val - self.cond_trend)
            field -= self.cond_mean
            sill = np.var(field)
            if self.model.is_isotropic:
                emp_vario = vario_estimate(
                    self.cond_pos,
                    field,
                    latlon=self.model.latlon,
                    geo_scale=self.model.geo_scale,
                )
            else:
                axes = rotated_main_axes(self.model.dim, self.model.angles)
                emp_vario = vario_estimate(
                    self.cond_pos, field, direction=axes
                )
            # set the sill to the field variance
            self.model.fit_variogram(*emp_vario, sill=sill)
        # upate the internal kriging settings for the current mode (local/global)
        self._update_setup()

    def _update_setup(self):
        """Update the kriging setup for the current mode (local/global)."""
        # krige pos are the unrotated and isotropic condition positions
        self._krige_pos = self.model.isometrize(self.cond_pos)
        self._krige_mat = self._cond_drift = None
        if self.is_local:
            # the systems are set up for each target point by the backend
            self._cond_drift = self._get_drift(
                self.cond_pos, self.cond_ext_drift, self.cond_no
            )
        else:
            self._krige_mat = self._get_krige_mat()

    def set_drift_functions(self, drift_functions=None):
        """
        Set the drift functions for universal kriging.

        Parameters
        ----------
        drift_functions : :class:`list` of :any:`callable`, :class:`str` or :class:`int`
            Either a list of callable functions, an integer representing
            the polynomial order of the drift or one of the following strings:

                * "linear" : regional linear drift (equals order=1)
                * "quadratic" : regional quadratic drift (equals order=2)

        Raises
        ------
        ValueError
            If the given drift functions are not callable.
        """
        if drift_functions is None:
            self._drift_functions = []
        elif isinstance(drift_functions, (str, int)):
            self._drift_functions = get_drift_functions(
                self.dim, drift_functions
            )
        else:
            if isinstance(drift_functions, collections.abc.Iterator):
                drift_functions = list(drift_functions)
            # check for a single content thats not a string
            try:
                iter(drift_functions)
            except TypeError:
                drift_functions = [drift_functions]
            for f in drift_functions:
                if not callable(f):
                    raise ValueError("Krige: Drift functions not callable")
            self._drift_functions = drift_functions

    @property
    def _prep_cond_val(self):
        """:class:`numpy.ndarray`: The prepared condition values."""
        # detrend data and normalize
        val = self.normalizer.normalize(self.cond_val - self.cond_trend)
        # set to zero mean
        val -= self.cond_mean
        return val

    @property
    def _krige_cond(self):
        """:class:`numpy.ndarray`: The prepared kriging conditions."""
        pad_size = self.drift_no + int(self.unbiased)
        return np.pad(
            self._prep_cond_val,
            (0, pad_size),
            mode="constant",
            constant_values=0,
        )

    @property
    def local_radius(self):
        """
        :class:`float` or :any:`None`: Search radius for local kriging.

        If None, all conditioning points are used (global kriging).
        Switching between local and global kriging updates the kriging setup.
        """
        return self._local_radius

    @local_radius.setter
    def local_radius(self, value):
        if value is None:
            if self.is_multi:
                raise ValueError(
                    "Krige: multiple fields (2D cond_val) need a local_radius."
                )
        else:
            if not self.supports_local:
                raise NotImplementedError(
                    f"{self.name}: local kriging is not supported."
                )
            value = float(value)
            if not value > 0:  # np.inf is allowed, nan is not
                raise ValueError("Krige: local_radius has to be > 0.")
        was_local = self.is_local
        self._local_radius = value
        # update setup if conditions are present and the mode has changed
        if self._cond_pos is not None and was_local != self.is_local:
            self._update_setup()

    @property
    def max_neighbors(self):
        """
        :class:`int` or :any:`None`: Maximal number of neighbors.

        Only the nearest ``max_neighbors`` conditioning points within the
        ``local_radius`` are used for local kriging. If None, there is no
        limit.
        """
        return self._max_neighbors

    @max_neighbors.setter
    def max_neighbors(self, value):
        if value is not None and not np.isposinf(value):
            if not np.isfinite(value) or value < 1 or int(value) != value:
                raise ValueError(
                    "Krige: max_neighbors has to be a positive integer, "
                    f"got {value}."
                )
            value = int(value)
        else:
            value = None
        self._max_neighbors = value

    @property
    def is_local(self):
        """:class:`bool`: Whether local kriging is used."""
        return self._local_radius is not None

    @property
    def is_multi(self):
        """:class:`bool`: Whether multiple fields are given (2D cond_val)."""
        return np.ndim(self._cond_val) == 2

    @property
    def cond_pos(self):
        """:class:`list`: The position tuple of the conditions."""
        return self._cond_pos

    @property
    def cond_val(self):
        """:class:`list`: The values of the conditions."""
        return self._cond_val

    @property
    def cond_err(self):
        """:class:`list`: The measurement errors at the condition points."""
        if isinstance(self._cond_err, str) and self._cond_err == "nugget":
            return self.model.nugget
        return self._cond_err

    @cond_err.setter
    def cond_err(self, value):
        self._cond_err = self._pre_cond_err(value, self.cond_no)

    @property
    def cond_no(self):
        """:class:`int`: The number of the conditions."""
        return len(self._cond_pos[0])

    @property
    def cond_ext_drift(self):
        """:class:`numpy.ndarray`: The ext. drift at the conditions."""
        return self._cond_ext_drift

    @property
    def cond_mean(self):
        """:class:`numpy.ndarray`: Trend at the conditions."""
        return eval_func(self.mean, self.cond_pos, self.dim, broadcast=True)

    @property
    def cond_trend(self):
        """:class:`numpy.ndarray`: Trend at the conditions."""
        return eval_func(self.trend, self.cond_pos, self.dim, broadcast=True)

    @property
    def unbiased(self):
        """:class:`bool`: Whether the kriging is unbiased or not."""
        return self._unbiased

    @property
    def exact(self):
        """:class:`bool`: Whether the interpolator is exact."""
        return self._exact

    @property
    def pseudo_inv(self):
        """:class:`bool`: Whether pseudo inverse matrix is used."""
        return self._pseudo_inv

    @property
    def pseudo_inv_type(self):
        """:class:`str`: Method selector for pseudo inverse calculation."""
        return self._pseudo_inv_type

    @pseudo_inv_type.setter
    def pseudo_inv_type(self, val):
        if val not in P_INV and not callable(val):
            raise ValueError(f"Krige: pseudo_inv_type not in {sorted(P_INV)}")
        self._pseudo_inv_type = val

    @property
    def drift_functions(self):
        """:class:`list` of :any:`callable`: The drift functions."""
        return self._drift_functions

    @property
    def has_const_mean(self):
        """:class:`bool`: Whether the field has a constant mean or not."""
        return self.drift_no == 0 and not callable(self.mean)

    @property
    def krige_size(self):
        """:class:`int`: Size of the (global) kriging system."""
        return self.cond_no + self.drift_no + int(self.unbiased)

    @property
    def drift_no(self):
        """:class:`int`: Number of drift values per point."""
        return self.int_drift_no + self.ext_drift_no

    @property
    def int_drift_no(self):
        """:class:`int`: Number of internal drift values per point."""
        return len(self.drift_functions)

    @property
    def ext_drift_no(self):
        """:class:`int`: Number of external drift values per point."""
        return self.cond_ext_drift.shape[0]

    def __repr__(self):
        """Return String representation."""
        local = f", local_radius={self.local_radius}" if self.is_local else ""
        if self.max_neighbors is not None:
            local += f", max_neighbors={self.max_neighbors}"
        return (
            f"{self.name}(model={self.model.name}, "
            f"cond_no={self.cond_no}{local}{self._fmt_mean_norm_trend()})"
        )
