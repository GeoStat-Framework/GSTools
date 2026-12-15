"""
Purpose
=======

GSTools is a library providing geostatistical tools
for random field generation, conditioned field generation,
kriging and variogram estimation
based on a list of provided or even user-defined covariance models.

The following functionalities are directly provided on module-level.

Subpackages
===========

.. autosummary::
   :toctree: api

    covmodel
    field
    variogram
    krige
    cokriging
    random
    tools
    transform
    normalizer
    mps
    geometry

Classes
=======

Kriging
^^^^^^^
Swiss-Army-Knife for Kriging. For short cut classes see: :any:`gstools.krige`

.. currentmodule:: gstools.krige

.. autosummary::
   Krige

Cokriging
^^^^^^^^^
Collocated cokriging methods for multivariate estimation

.. currentmodule:: gstools.cokriging

.. autosummary::
   CollocatedCokriging
   Correlogram
   SimpleCollocated
   IntrinsicCollocated
   MarkovModel1

Spatial Random Field
^^^^^^^^^^^^^^^^^^^^
Classes for (conditioned) random field generation

.. currentmodule:: gstools.field

.. autosummary::
   SRF
   CondSRF
   PGS

Stochastic Geometry
^^^^^^^^^^^^^^^^^^^
Surface-based stochastic geometry: layered stratigraphy, interfaces and
facies fields with borehole conditioning

.. currentmodule:: gstools.geometry

.. autosummary::
   Region
   Composite
   HalfSpace
   StratColumn
   ThicknessLink
   LogLink
   Layer
   LayerStack
   Surface
   SurfaceStack
   FaciesField
   BoreholeData

Covariance Base-Class
^^^^^^^^^^^^^^^^^^^^^
Class to construct user defined covariance models

.. currentmodule:: gstools.covmodel

.. autosummary::
   CovModel
   SumModel

Covariance Models
^^^^^^^^^^^^^^^^^

Standard Covariance Models
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   Nugget
   Gaussian
   Exponential
   Matern
   Integral
   Stable
   Rational
   Cubic
   Linear
   Circular
   Spherical
   HyperSpherical
   SuperSpherical
   JBessel

Truncated Power Law Covariance Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   TPLGaussian
   TPLExponential
   TPLStable
   TPLSimple

Functions
=========

VTK-Export
^^^^^^^^^^
Routines to export fields to the vtk format

.. currentmodule:: gstools.tools

.. autosummary::
   vtk_export
   to_vtk

Geometric
^^^^^^^^^
Some convenient functions for geometric operations

.. autosummary::
   rotated_main_axes
   generate_grid
   generate_st_grid

Variogram Estimation
^^^^^^^^^^^^^^^^^^^^
Estimate the variogram of a given field with these routines

.. currentmodule:: gstools.variogram

.. autosummary::
   vario_estimate
   vario_estimate_axis
   standard_bins

Misc
====

.. currentmodule:: gstools.tools

.. autosummary::
   EARTH_RADIUS
   KM_SCALE
   DEGREE_SCALE
   RADIAN_SCALE
"""

# Hooray!
from gstools import (  # noqa: I001
    config,
    covmodel,
    field,
    krige,
    mps,
    cokriging,
    geometry,
    normalizer,
    random,
    tools,
    transform,
    variogram,
)
from gstools.cokriging import (
    CollocatedCokriging,
    Correlogram,
    IntrinsicCollocated,
    MarkovModel1,
    SimpleCollocated,
)
from gstools.covmodel import (
    Circular,
    CovModel,
    Cubic,
    Exponential,
    Gaussian,
    HyperSpherical,
    Integral,
    JBessel,
    Linear,
    Matern,
    Nugget,
    Rational,
    Spherical,
    Stable,
    SumModel,
    SuperSpherical,
    TPLExponential,
    TPLGaussian,
    TPLSimple,
    TPLStable,
)
from gstools.field import PGS, SRF, CondSRF
from gstools.geometry import (
    BoreholeData,
    FaciesField,
    HalfSpace,
    Layer,
    LayerStack,
    StratColumn,
    Surface,
    SurfaceStack,
)
from gstools.krige import Krige
from gstools.tools import (
    DEGREE_SCALE,
    EARTH_RADIUS,
    KM_SCALE,
    RADIAN_SCALE,
    generate_grid,
    generate_st_grid,
    rotated_main_axes,
    to_vtk,
    to_vtk_structured,
    to_vtk_unstructured,
    vtk_export,
    vtk_export_structured,
    vtk_export_unstructured,
)
from gstools.variogram import (
    standard_bins,
    vario_estimate,
    vario_estimate_axis,
    vario_estimate_structured,
    vario_estimate_unstructured,
)

try:
    from gstools._version import __version__
except ModuleNotFoundError:  # pragma: no cover
    # package is not installed
    __version__ = "0.0.0.dev0"

__all__ = ["__version__"]
__all__ += [
    "covmodel",
    "field",
    "variogram",
    "krige",
    "cokriging",
    "geometry",
    "random",
    "tools",
]
__all__ += ["transform", "normalizer", "config", "mps"]
__all__ += [
    "CovModel",
    "SumModel",
    "Nugget",
    "Gaussian",
    "Exponential",
    "Matern",
    "Integral",
    "Stable",
    "Rational",
    "Cubic",
    "Linear",
    "Circular",
    "Spherical",
    "HyperSpherical",
    "SuperSpherical",
    "JBessel",
    "TPLGaussian",
    "TPLExponential",
    "TPLStable",
    "TPLSimple",
]

__all__ += [
    "vario_estimate",
    "vario_estimate_axis",
    "vario_estimate_structured",
    "vario_estimate_unstructured",
    "standard_bins",
]

__all__ += [
    "Krige",
    "CollocatedCokriging",
    "Correlogram",
    "SimpleCollocated",
    "IntrinsicCollocated",
    "MarkovModel1",
    "SRF",
    "CondSRF",
    "PGS",
    "BoreholeData",
    "FaciesField",
    "HalfSpace",
    "Layer",
    "LayerStack",
    "StratColumn",
    "Surface",
    "SurfaceStack",
    "rotated_main_axes",
    "generate_grid",
    "generate_st_grid",
    "EARTH_RADIUS",
    "KM_SCALE",
    "DEGREE_SCALE",
    "RADIAN_SCALE",
    "vtk_export",
    "vtk_export_structured",
    "vtk_export_unstructured",
    "to_vtk",
    "to_vtk_structured",
    "to_vtk_unstructured",
]
