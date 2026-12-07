# The Roussillon reproduction helper

[`input/roussillon_hess_tools.inc`](input/roussillon_hess_tools.inc) contains the
Python implementation of the Roussillon aquifer case study. The short
[gallery example](15_roussillon_hess_reproduction.py) describes the workflow and
displays the curated preview figures during a regular documentation build.

The launcher uses Python's `SourceFileLoader` to load the helper and call its
`main()` when a command is requested. Sphinx-Gallery discovers examples by
their `.py` extension. Keeping the helper as `.inc` lets the launcher use it
without adding a duplicate gallery page. Keep the helper under `input/` beside
the launcher when copying the example for local use.

## Commands

| Command | What it does |
| --- | --- |
| `audit` | Opens the research archive and checks the training image, transformed grid, trend and rotation maps, and hard conditioning data. |
| `small` | Runs Direct Sampling on a reduced subdomain of the real aquifer grid. |
| `full` | Runs the full aquifer workflow. |
| `figures` | Rebuilds the plots from a previously saved simulation run. |

From the repository root, run the launcher with `--help` for the available
settings. To audit an archive you already downloaded, run the following command
with your local archive path.

```bash
python examples/13_mps/15_roussillon_hess_reproduction.py audit \
  --archive /path/to/roussillon_mps_2020_dallalba.zip \
  --no-download --output-dir /tmp/roussillon-audit
```

The example keeps the preview PNGs in Git. Full runs can write realizations,
diagnostic reports, and plots locally. The research archive is published
separately. [Roussillon dataset on Zenodo](https://doi.org/10.5281/zenodo.4110278)
