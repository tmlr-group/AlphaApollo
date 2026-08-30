"""Shared layout, registration, and source-audit checks for Math benchmarks."""

import shutil
import subprocess
from pathlib import Path

import pytest

from examples.math.horizon_math.verifier import _AUDITED_EVALUATOR_PATHS
from examples.math.registry import MATH_VERIFIERS
from examples.math.verifier_support import audit_git_checkout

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


def test_source_audit_rejects_dirty_validator_code(tmp_path: Path) -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is unavailable")
    assert {"validators", "conjectures"} <= set(_AUDITED_EVALUATOR_PATHS)
    checkout = tmp_path / "upstream"
    validator = checkout / "validators" / "task.py"
    validator.parent.mkdir(parents=True)
    validator.write_text("VALID = True\n", encoding="utf-8")
    for arguments in (
        ("init", "--quiet"),
        ("config", "user.name", "AlphaApollo Tests"),
        ("config", "user.email", "tests@example.invalid"),
        ("add", "validators/task.py"),
        ("commit", "--quiet", "-m", "fixture"),
    ):
        subprocess.run((git, "-C", str(checkout), *arguments), check=True)
    revision = subprocess.run(
        (git, "-C", str(checkout), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert audit_git_checkout(
        checkout,
        expected_revision=revision,
        relevant_paths=("validators",),
    )

    validator.write_text("VALID = False\n", encoding="utf-8")

    with pytest.raises(ValueError, match="changes in files used"):
        audit_git_checkout(
            checkout,
            expected_revision=revision,
            relevant_paths=("validators",),
        )
