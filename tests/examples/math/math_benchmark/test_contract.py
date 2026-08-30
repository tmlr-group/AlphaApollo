"""Shared layout and registration checks for external Math benchmarks."""

from pathlib import Path

from examples.math.registry import MATH_VERIFIERS

BENCHMARK_PACKAGES = {
    "horizon_math": "math.horizon_math",
    "ale_bench": "math.ale_bench",
    "algotune": "math.algotune",
}


def test_benchmark_adapters_are_task_owned_and_registered() -> None:
    repository_root = Path(__file__).resolve().parents[4]

    for package, verifier_name in BENCHMARK_PACKAGES.items():
        assert (repository_root / "examples" / "math" / package / "problem.py").is_file()
        assert (repository_root / "examples" / "math" / package / "verifier.py").is_file()
        assert verifier_name in MATH_VERIFIERS
