"""Central gstools_core import and MPS interface check.

MPS Direct Sampling runs in ``gstools_core``. This module imports the core,
checks that it provides the MPS functions with the interface revision this
frontend was written for, and re-exports them.

The engine functions read their NumPy inputs in place and update the field
buffer in place. Do not use those arrays from another thread until the call
returns.
"""

_REQUIRED_EXPORTS = (
    "mps_simulate",
    "mps_cleanup_pass",
    "mps_api_version",
)
# Interface revision of the MPS functions. The Core package version does not
# change with every interface change, so Core reports this number as well.
# Update it together with ``mps_api_version`` in GSTools-Core.
_REQUIRED_MPS_API = 1
_MSG = "GSTools MPS requires gstools-core with MPS support"

try:
    import gstools_core as _gstools_core
except ImportError as exc:
    raise ImportError(f"{_MSG}; gstools_core is not installed.") from exc

_version = getattr(_gstools_core, "__version__", "unknown")
_missing = [
    name for name in _REQUIRED_EXPORTS if not hasattr(_gstools_core, name)
]
if _missing:
    raise ImportError(
        f"{_MSG} (found gstools_core {_version}, missing MPS exports: "
        f"{', '.join(_missing)})."
    )
_found_api = _gstools_core.mps_api_version()
if _found_api != _REQUIRED_MPS_API:
    raise ImportError(
        f"{_MSG}: this GSTools needs MPS interface revision "
        f"{_REQUIRED_MPS_API}, but gstools_core {_version} provides revision "
        f"{_found_api}. Install a matching gstools-core."
    )

mps_simulate = _gstools_core.mps_simulate
mps_cleanup_pass = _gstools_core.mps_cleanup_pass
mps_api_version = _gstools_core.mps_api_version
