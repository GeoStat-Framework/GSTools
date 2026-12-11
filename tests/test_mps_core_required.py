"""MPS needs gstools_core with the MPS functions of the expected revision."""

import importlib
import sys
import types
import unittest

from gstools.mps import _core


def _import_core_with(fake_core):
    """Import ``gstools.mps._core`` against ``fake_core``, restoring afterwards."""
    saved = {
        name: sys.modules.get(name)
        for name in ("gstools_core", "gstools.mps._core")
    }
    try:
        sys.modules.pop("gstools.mps._core", None)
        sys.modules["gstools_core"] = fake_core
        return importlib.import_module("gstools.mps._core")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _fake_core(revision=_core._REQUIRED_MPS_API, skip=()):
    fake = types.ModuleType("gstools_core")
    fake.__version__ = "1.4.0"
    for name in _core._REQUIRED_EXPORTS:
        if name not in skip:
            setattr(fake, name, getattr(_core._gstools_core, name))
    fake.mps_api_version = lambda: revision
    return fake


class TestCoreRequired(unittest.TestCase):
    def test_missing_core(self):
        # A ``None`` entry in sys.modules makes ``import gstools_core`` raise.
        with self.assertRaisesRegex(ImportError, "not installed"):
            _import_core_with(None)

    def test_core_without_mps(self):
        old = types.ModuleType("gstools_core")
        old.__version__ = "1.3.0"
        with self.assertRaisesRegex(ImportError, "missing MPS exports"):
            _import_core_with(old)

    def test_other_interface_revision(self):
        for revision in (0, 2, 8, None, "1"):
            with self.subTest(revision=revision):
                with self.assertRaisesRegex(ImportError, "revision"):
                    _import_core_with(_fake_core(revision))

    def test_matching_core(self):
        module = _import_core_with(_fake_core())
        self.assertIs(module.mps_simulate, _core._gstools_core.mps_simulate)


if __name__ == "__main__":
    unittest.main()
