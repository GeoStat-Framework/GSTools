"""
GStools subpackage for Multiple Point Statistics (MPS).

.. currentmodule:: gstools.mps

Training Image
^^^^^^^^^^^^^^
Training image wrapper holding spatial pattern data and distance metrics.

.. autosummary::
   :toctree:

   TrainingImage
   Variable

MPS Model
^^^^^^^^^
Configuration class bundling a training image with Direct Sampling search parameters.

.. autosummary::
   :toctree:

   MPSModel
   PostProcessing

Zonation
^^^^^^^^
Bind a training image to a region of the simulation grid for zonated Direct Sampling.

.. autosummary::
   :toctree:

   Zone

Simulation
^^^^^^^^^^
Direct Sampling simulation following the gstools field interface.

.. autosummary::
   :toctree:

   DirectSampling

References
----------
.. [Mariethoz2010] Mariethoz, G., Renard, P., Straubhaar, J.,
   "The Direct Sampling method to perform multiple-point geostatistical
   simulations", Water Resources Research, 46, W11536 (2010).
   https://doi.org/10.1029/2008WR007621
.. [Meerschman2013] Meerschman, E., Pirot, G., Mariethoz, G., Straubhaar, J.,
   Van Meirvenne, M., Renard, P., "A practical guide to performing
   multiple-point statistical simulations with the Direct Sampling
   algorithm", Computers & Geosciences, 52, 307-324 (2013).
   https://doi.org/10.1016/j.cageo.2012.09.019
.. [Juda2022] Juda, P., Renard, P., Straubhaar, J., "A parsimonious
   parametrization of the Direct Sampling algorithm for multiple-point
   statistical simulations", Applied Computing and Geosciences, 16, 100091
   (2022). https://doi.org/10.1016/j.acags.2022.100091
.. [Straubhaar2020] Straubhaar, J., Renard, P., Chugunova, T.,
   "Multiple-point statistics using multi-resolution images", Stochastic
   Environmental Research and Risk Assessment, 34, 251-273 (2020).
   https://doi.org/10.1007/s00477-020-01770-8
"""

from gstools.mps.direct_sampling import DirectSampling
from gstools.mps.model import MPSModel
from gstools.mps.post_processing import PostProcessing
from gstools.mps.training_image import TrainingImage, Variable
from gstools.mps.zone import Zone

__all__ = [
    "DirectSampling",
    "MPSModel",
    "PostProcessing",
    "TrainingImage",
    "Variable",
    "Zone",
]
