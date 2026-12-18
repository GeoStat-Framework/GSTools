r"""
Local External Drift Kriging of Multiple Fields
-----------------------------------------------

Kriging large data sets with all conditioning points at once can get
expensive. With a ``local_radius``, :any:`Krige` only uses the conditioning
points within this radius around each target point (local kriging).

Local kriging can also interpolate many fields at the same time, as long as
they share the conditioning positions, the covariance model and the external
drift. A typical use case are daily measurements of a station network,
where every day is one field and stations can be out of order for some days.

In this case, ``cond_val`` is given as a 2D array of shape
``(field_no, cond_no)`` and missing values are marked with nan.
For every target point, the kriging weights only depend on which neighbors
hold a value. So they are computed once for each such neighbor pattern and
then reused for all other fields with the same pattern.

Example
^^^^^^^

We create daily temperatures at 200 stations for 30 days.
They depend linearly on the elevation, which is used as external drift.
On top of that, there is a spatially correlated residual,
which is different every day.
"""

import matplotlib.pyplot as plt
import numpy as np

import gstools as gs

rng = np.random.default_rng(20170519)
field_no, cond_no = 30, 200

# station positions and a smooth elevation (in km) as external drift
x, y = rng.uniform(0, 100, size=(2, cond_no))
elev_srf = gs.SRF(gs.Gaussian(dim=2, var=0.1, len_scale=30), mean=0.6, seed=19)
cond_drift = elev_srf((x, y))

# temperature: day specific offset and lapse rate plus a correlated residual
model = gs.Exponential(dim=2, var=1.0, len_scale=15)
srf = gs.SRF(model)
offset = 15 + 3 * np.sin(np.linspace(0, np.pi, field_no))
lapse = rng.normal(-6.5, 0.5, size=field_no)
cond_val = np.array(
    [
        offset[i] + lapse[i] * cond_drift + srf((x, y), seed=i)
        for i in range(field_no)
    ]
)

###############################################################################
# Some stations are out of order for a few consecutive days,
# so the neighbor patterns change only now and then.

for station in rng.choice(cond_no, size=30, replace=False):
    start = rng.integers(field_no)
    cond_val[start : start + rng.integers(2, 8), station] = np.nan

print(f"missing values: {np.isnan(cond_val).sum()} of {cond_val.size}")

###############################################################################
# Now we set up the kriging. Only conditioning points within a distance
# of 20 are used for each target point.

krig = gs.krige.ExtDrift(
    model, (x, y), cond_val, ext_drift=cond_drift, local_radius=20
)

###############################################################################
# The external drift has to be given at the target points as well.
# With ``min_neighbors``, target points with less neighbors holding a value
# are set to nan. With ``return_stats=True``, we also get some statistics
# about the local kriging.

gridx = gridy = np.linspace(0, 100, 101)
grid_drift = elev_srf((gridx, gridy), mesh_type="structured")
field, krige_var, stats = krig(
    (gridx, gridy),
    mesh_type="structured",
    ext_drift=grid_drift,
    min_neighbors=5,
    return_stats=True,
)
print(field.shape)

###############################################################################
# The statistics show how often a kriging system was actually solved
# (``n_solves``), compared to the number of all kriged values.
# All others reused weights of the field before (``n_hits_last``)
# or of an earlier field with the same neighbor pattern (``n_hits_hash``).
# ``n_skipped`` counts values that were set to nan, ``n_without_drift``
# values with too few neighbors to estimate the drift or with a drift that
# contradicts the neighbors (e.g. the same elevation at all neighbors).

print(f"kriged values: {field.size}")
for key, value in stats.items():
    print(f"{key}: {value}")

###############################################################################
# Finally we plot the elevation and some of the days together with
# the stations holding a value on that day.

days = [0, 10, 20]
fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained")
ax = axes[0, 0]
im = ax.pcolormesh(gridx, gridy, grid_drift.T, cmap="terrain")
ax.scatter(x, y, c="k", s=3)
ax.set_title("elevation (external drift)")
fig.colorbar(im, ax=ax)
ax = axes[0, 1]
im = ax.pcolormesh(gridx, gridy, krige_var[days[0]].T, vmax=model.sill)
ax.scatter(x, y, c="w", s=3)
ax.set_title(f"kriging variance (day {days[0]})")
fig.colorbar(im, ax=ax, extend="max")
ax = axes[0, 2]
missing = np.isnan(cond_val)
ax.imshow(missing[:, missing.any(axis=0)].T, aspect="auto", cmap="Greys")
ax.set_xlabel("day")
ax.set_ylabel("station")
ax.set_yticks([])
ax.set_title("missing values (stations with gaps)")
vmin, vmax = np.nanmin(field[days]), np.nanmax(field[days])
style = dict(vmin=vmin, vmax=vmax, cmap="coolwarm")
for ax, day in zip(axes[1], days):
    im = ax.pcolormesh(gridx, gridy, field[day].T, **style)
    ok = ~missing[day]
    ax.scatter(
        x[ok], y[ok], c=cond_val[day, ok], edgecolors="k", s=15, **style
    )
    ax.scatter(x[~ok], y[~ok], c="k", marker="x", s=20)
    ax.set_title(f"temperature (day {day})")
fig.colorbar(im, ax=axes[1].tolist())
for ax in [*axes[0, :2], *axes[1]]:
    ax.set_aspect("equal")
plt.show()

###############################################################################
# Stations without a value on that day are marked with crosses.
# Even though every day has its own set of available stations,
# only about 15% of the values needed their own kriging system.
#
# In the corners, there are less than 5 stations within the radius,
# so these values are nan (``n_skipped``). Close to that, the kriging variance
# is large, since the drift has to be estimated from only a few neighbors.
