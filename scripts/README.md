# Direct Sampling maintenance tools

These source-only entry points are included in the source archive, not installed
in the runtime wheel. Run them with a Python environment containing GSTools.

`validate_mps_ensembles.py --count 1 --out /tmp/new-ds-study` uses the current
interpreter and requires optional Matplotlib and SciPy tool dependencies.
It writes design/provenance, raw fields, per-realization metrics, summaries, and
plots to a new directory, refusing to overwrite an existing study. Included
synthetic cases are illustrations, not certification for every TI/application.
Exit zero means the diagnostic completed, not scientific equivalence. Diagnostic
tolerances are not calibrated scientific acceptance margins. Realizations,
rather than spatially dependent pixels, are the units for Monte Carlo summaries.
`--count 1` is only a smoke profile; sample-variance intervals are unavailable.
The default count is 100; larger studies are explicitly requested work.
