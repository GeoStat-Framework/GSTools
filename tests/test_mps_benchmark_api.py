"""Check MPS benchmark API compatibility without timing performance."""

import importlib.util
from pathlib import Path

import pytest

import gstools.config as gs_config

MODULE_PATH = Path(__file__).parents[1] / "benchmarks" / "benchmark_mps.py"
SPEC = importlib.util.spec_from_file_location(
    "mps_benchmark_api_tests", MODULE_PATH
)
SUITE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUITE)


@pytest.fixture(scope="module")
def ti_benchmark_data():
    return SUITE.TrainingImageBenchmarks().setup_cache()


@pytest.fixture(scope="module")
def ds_benchmark_data():
    return SUITE.DirectSamplingBenchmarks().setup_cache()


@pytest.mark.parametrize("case", SUITE.TI_CASES)
def test_mps_training_image_benchmark_setup(case, ti_benchmark_data):
    bench = SUITE.TrainingImageBenchmarks()
    bench.setup(ti_benchmark_data, case)
    bench.time_training_image_construct(ti_benchmark_data, case)


@pytest.mark.parametrize("case", SUITE.DS_CASES)
def test_mps_simulation_benchmark_setup(case, ds_benchmark_data, monkeypatch):
    monkeypatch.setattr(gs_config, "USE_GSTOOLS_CORE", True, raising=False)
    bench = SUITE.DirectSamplingBenchmarks()
    bench.setup(ds_benchmark_data, case, "core")
    if case in {"cat_dsbc_small", "cat_dsbc_cleanup"}:
        bench.time_simulate(ds_benchmark_data, case, "core")
