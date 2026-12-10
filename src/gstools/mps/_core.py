"""Central gstools_core import + MPS capability check.

MPS Direct Sampling is Rust-only: it requires ``gstools_core`` (>= 1.4.0, the
release that first shipped the MPS kernels). This module hard-imports the core,
validates its version *and* that every required MPS export is present, then
re-exports the kernels. A single, explicit error is raised for both failure
modes — core missing, or an older core without the MPS exports.

The package declares Core as a mandatory dependency. The MPS interface gate
additionally rejects stale or incompatible local binaries even when their
package metadata reports a suitable version.

The kernels read their NumPy inputs in place. Do not modify those arrays
from another thread until the call returns.
"""

from inspect import signature

from packaging.version import InvalidVersion, Version

_REQUIRED_EXPORTS = (
    "mps_simulate",
    "mps_cleanup_pass",
    "mps_dist_block",
    "mps_api_version",
)
_MIN_VERSION = Version("1.4.0")
# MPS native ABI revision this Python layer requires. The crate version can
# stay 1.4.0 across an ABI change, so version alone is insufficient; the Core
# exports ``mps_api_version()`` and we gate on it. Bump in lockstep with the
# Rust ``mps_api_version_py`` whenever an MPS entry-point signature changes.
_REQUIRED_MPS_API = 8
_ENGINE_PARAMETERS = (
    "training",
    "grid",
    "path",
    "offsets",
    "variables",
    "search",
)
_GROUPED_PARAMETERS = {
    "mps_simulate": _ENGINE_PARAMETERS,
    "mps_cleanup_pass": _ENGINE_PARAMETERS,
    "mps_dist_block": (
        "event",
        "ti",
        "bases",
        "metric",
        "masked",
        "d_max",
    ),
}
_MSG = "GSTools MPS requires gstools-core>=1.4.0 with MPS support"


def _supported_version(value):
    """Require a PEP-440 release at least 1.4.0 (including post/local builds)."""
    try:
        return Version(str(value)) >= _MIN_VERSION
    except InvalidVersion:
        return False


try:
    import gstools_core as _gstools_core
except ImportError as exc:  # core not installed at all
    raise ImportError(f"{_MSG}; gstools_core is not installed.") from exc

_missing = [
    name for name in _REQUIRED_EXPORTS if not hasattr(_gstools_core, name)
]
_version = getattr(_gstools_core, "__version__", "0")
if _missing or not _supported_version(_version):
    _detail = (
        f" (found gstools_core {_version}, missing MPS exports: "
        f"{', '.join(_missing)})"
        if _missing
        else f" (found gstools_core {_version})"
    )
    raise ImportError(f"{_MSG}{_detail}.")

# Interface-revision gate (later revisions are not assumed callable): a same-versioned Core built before the current MPS
# entry-point signatures must be rejected with an actionable message rather
# than failing later with an opaque argument/type error.
try:
    _found_api = _gstools_core.mps_api_version()
except (TypeError, ValueError, OverflowError) as exc:
    raise ImportError(f"{_MSG}: invalid MPS interface revision") from exc
if type(_found_api) is not int or _found_api != _REQUIRED_MPS_API:
    raise ImportError(
        f"{_MSG}: this GSTools needs MPS native ABI revision "
        f"exactly {_REQUIRED_MPS_API}, but the installed gstools_core {_version} "
        f"reports revision {_found_api}. Rebuild gstools-core from the matching "
        "source (maturin build --release) and reinstall it."
    )


def _validate_grouped_schema(core):
    """Reject Core builds whose MPS signatures differ from this frontend."""
    for name, expected in _GROUPED_PARAMETERS.items():
        try:
            actual = tuple(signature(getattr(core, name)).parameters)
        except (TypeError, ValueError):
            actual = ()
        if actual != expected:
            raise ImportError(
                f"{_MSG}: expected the grouped MPS API 8 signature for {name}. "
                "Rebuild gstools-core from the matching source "
                "(maturin build --release) and reinstall it."
            )


_validate_grouped_schema(_gstools_core)

# Re-export the validated kernels so the MPS modules import them from here.
mps_simulate = _gstools_core.mps_simulate
mps_cleanup_pass = _gstools_core.mps_cleanup_pass
mps_dist_block = _gstools_core.mps_dist_block
mps_api_version = _gstools_core.mps_api_version
