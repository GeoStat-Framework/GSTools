.. _mps-contracts:

Direct Sampling controls and reproducibility
============================================

This page describes the Direct Sampling (DS) controls of :mod:`gstools.mps`:
candidate selection, search geometry, cleanup, active domains, random streams
and threads.

Candidate selection
-------------------

``threshold=None`` is the default best-candidate (DSBC) mode, in which DS
returns the lowest-distance candidate examined within the scan budget. The
search stops early at a zero distance, which neither requires an exact match
nor implies a full search of the training image (TI). Ties keep the first
minimum encountered.

With a finite positive threshold, DS accepts the first candidate with a distance
**strictly below** the threshold, or else the best candidate examined. Zero,
negative and nonfinite thresholds are rejected. For distances bounded by one, a
threshold above one accepts the first candidate, whereas Lp distances can exceed
one when conditioning lies outside the TI value range. Hard conditioning is
preserved at every threshold.

The scan budget per node is
``max(1, min(window_size, floor(scan_fraction * TI_size)))``, where the TI is
the zone TI at a zoned node, and cleanup divides ``scan_fraction`` by
``PostProcessing.factor``. If a node has no neighbors or no selectable
candidate, DS draws a random TI cell, which is finite in all variables.

The ordering controls are independent:

* ``path`` sets the visit order on the simulation grid.
* ``scan_path`` sets the candidate order within the TI at each node.
  Sequential scanning wraps raster order from a random start, whereas random
  scanning samples distinct positions without replacement.
* ``PostProcessing.path`` sets the visit order of the cleanup passes.

Large grids
-----------

On large grids, an unbounded search radius raises an error once the table of
neighbor offsets exceeds five million entries. Thus, a finite ``max_radius`` has
to be set for each variable, in the main and in the cleanup configuration. This
simulates a 100 × 100 × 100 grid with a one-cell search radius::

    import numpy as np
    import gstools as gs

    image = gs.mps.TrainingImage(np.ones((3, 3, 3)), n_neighbors=1, max_radius=1)
    ds = gs.mps.DirectSampling(gs.mps.MPSModel(image, scan_fraction=0.1), seed=42)
    field = ds([np.arange(100)] * 3, num_threads=4, store=False)

Coordinates and transformations
-------------------------------

Neighbor offsets and ``max_radius`` are given in **grid-index units**, and axes
have to be finite. Physical coordinates are only used for conditioning-point
snapping and coordinate callables, so unequal or nonuniform axis spacing does
not turn the neighbor search into a physical-distance search.

Rotation angles are given in **radians** in GSTools angle ordering, and scale
factors are positive and dimensionless, one per axis. Both transform
simulation-grid offsets into TI offsets and leave the TI data unchanged. In 2D,
``rotation=np.pi/2`` with ``scale=[2, 1]`` applies a quarter turn and stretches
simulated structures by a factor of two along the first local axis, relative to
the TI. As in the rest of GSTools, a single angle, scalar or one value per node,
sets the first angle and leaves the others at zero, so in 3D all three have to
be passed.

Distances and penalties
-----------------------

The variation distance compares deviations from local event means over the
finite values common to both events. Weights are renormalized on this support,
and the pasted value is shifted by the difference of the two means, so simulated
values can lie outside the TI range. Although a variation event requests at
least two neighbors, the common support can be smaller. Thresholds depend on
this normalization and do not carry over to other metrics.

For categorical variables, a penalty matrix replaces the plain mismatch cost by
``T[simulation_category, TI_category]``, with a zero diagonal, off-diagonal
entries in ``(0, 1]`` and asymmetry allowed. These costs only compare event
values and neither forbid neighboring facies pairs nor impose a transition
energy on the simulated grid, so transition statistics should be checked over an
ensemble.

Cleanup and zones
-----------------

``PostProcessing`` groups the number of passes, search effort, visit order,
variable overrides and a cleanup mask. For a training image with a variable
named ``"facies"``::

    cleanup = gs.mps.PostProcessing(2, factor=2, path="same",
                                   overrides={"facies": {"n_neighbors": 12}})
    model = gs.mps.MPSModel(ti, post_processing=cleanup)

The cleanup neighbor count is ``max(1, round(n / factor))``, with ties rounded
to even, and variation distances need at least two. Cleanup revisits the active
nodes without hard conditioning, restricted by the optional cleanup mask, and
each pass sees the values updated earlier in the same pass.

A zone provides the TI data, shape and value range for its region, whereas the
search settings always come from the primary configuration or its cleanup
overrides. Neighbors can come from across zone boundaries, which does not
guarantee a seamless boundary.

For continuous variables, ``post_process=False`` at call time skips the mean,
normalizer and trend of the field and returns raw values, whereas categorical
variables keep their labels. One variable returns one array, several return a
tuple in training-image declaration order, stored under the variable names by
default. ``store`` takes other names, or ``False`` to skip storage. A training
image built from a bare array names its variable ``"field"``.

Active domains
--------------

``MPSModel(active_mask=mask)`` takes a boolean array with exactly the grid
shape. Inactive cells are excluded from the simulation path, all neighbor events
and the cleanup passes, and stay NaN in every output variable. Hard conditioning
outside the mask is rejected. ``PostProcessing.mask`` only narrows the cleanup
targets and does not replace the active mask.

``None`` uses the full rectangular domain. An explicit path may contain inactive
nodes, which are dropped, but has to cover every active node that needs
simulation. The mask removes cells as contributors, not as connections, so two
active cells across a hole are still neighbors within the search radius.

Random streams and threads
--------------------------

DS draws its random numbers from ``SeedSequence``/``MT19937`` streams, whereas
other GSTools features keep their seeding.

A constructor ``seed`` of ``None`` or NaN creates an entropy-seeded master
stream. At call time, an omitted or NaN ``seed`` continues it, an integer resets
it reproducibly, and ``None`` resets it from fresh entropy. Omitted, NaN or
``None`` values of ``path_seed`` and ``node_seed`` derive their streams from the
master stream, whereas explicit integers select repeatable streams independent
of it, so equal seeds give equal streams. Fixing the path stream fixes only the
visit order.

The number of threads is taken from the call-time ``num_threads``, then the
instance ``num_threads``, then ``gstools.config.NUM_THREADS``. If all are unset,
GSTools-Core uses all available cores, as other GSTools functions do. A count of
0 also selects this default, and a count of 1 runs serially. Bitwise identity does not hold across operating systems,
library versions or algorithm releases, but within a fixed GSTools-Core build,
fixed seeds and inputs give identical fields for any number of threads.

Numeric input limits
--------------------

DS stores values as float64. Integers in ``[-2**53, 2**53]`` are always exact,
as are some larger ones such as powers of two, so ``2**60`` is accepted and
``2**60 + 3`` is rejected. Such labels should be recoded to small integers, and
such continuous values centered and rescaled.

Counts have to be non-boolean integers, and neighbor counts positive.
``PostProcessing.passes`` has to be at least one, and ``post_processing=None``
disables cleanup. Radii are in grid-index units and have to be at least one.
