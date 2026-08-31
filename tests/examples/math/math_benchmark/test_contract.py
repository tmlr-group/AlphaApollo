"""Shared layout, registration, and source-audit checks for Math benchmarks."""

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from alphaapollo.reasoning.verification import Verifier, get_custom_verifier_factory
from alphaapollo.reasoning.verification import registry as custom_verifier_registry
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.resources import compose_resources
from examples.math.ale_bench.problem import ALE_BENCH_SOURCE_REVISION
from examples.math.ale_bench.verifier import AleBenchVerifier
from examples.math.algotune.verifier import AlgoTuneVerifier
from examples.math.horizon_math.verifier import (
    _AUDITED_EVALUATOR_PATHS,
    HorizonMathVerifier,
)
from examples.math.registry import MATH_VERIFIERS, register_math_verifiers
from examples.math.verifier_support import audit_git_checkout

BENCHMARK_PACKAGES = {
    "horizon_math": "math.horizon_math",
    "ale_bench": "math.ale_bench",
    "algotune": "math.algotune",
}
FIXTURE_ROOT = Path(__file__).parent / "fixtures"


def test_benchmark_adapters_are_task_owned_and_registered() -> None:
    repository_root = Path(__file__).resolve().parents[4]

    for package, verifier_name in BENCHMARK_PACKAGES.items():
        assert (repository_root / "examples" / "math" / package / "problem.py").is_file()
        assert (repository_root / "examples" / "math" / package / "verifier.py").is_file()
        assert verifier_name in MATH_VERIFIERS


def test_fresh_registry_composes_all_three_benchmark_verifiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin the documented registration -> config -> resource-build path."""

    monkeypatch.setattr(custom_verifier_registry, "_FACTORIES", {})
    roots = _benchmark_roots(tmp_path)
    verifier_configs = {
        "math.horizon_math": {
            "upstream_root": str(roots["horizon_math"]),
        },
        "math.ale_bench": {
            "source_revision": ALE_BENCH_SOURCE_REVISION,
            "data_dir": str(roots["ale_bench"]),
        },
        "math.algotune": {
            "upstream_root": str(roots["algotune"]),
            "data_dir": str(roots["algotune_data"]),
            "generation_file": str(roots["algotune_generation"]),
        },
    }
    expected_types = {
        "math.horizon_math": HorizonMathVerifier,
        "math.ale_bench": AleBenchVerifier,
        "math.algotune": AlgoTuneVerifier,
    }

    register_math_verifiers()

    for verifier_id, verifier_config in verifier_configs.items():
        assert get_custom_verifier_factory(verifier_id) is MATH_VERIFIERS[verifier_id]
        config = parse_run_config(
            _run_mapping(tmp_path, verifier_id=verifier_id, verifier_config=verifier_config),
            base_dir=tmp_path,
        )
        with compose_resources(config) as resources:
            verifier = resources.verifiers["benchmark_verifier"]
            assert isinstance(verifier, Verifier)
            assert isinstance(verifier, expected_types[verifier_id])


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


def _benchmark_roots(tmp_path: Path) -> dict[str, Path]:
    horizon_root = tmp_path / "HorizonMath"
    shutil.copytree(FIXTURE_ROOT / "horizon_math" / "catalog", horizon_root / "data")
    shutil.copytree(FIXTURE_ROOT / "horizon_math" / "scripts", horizon_root / "scripts")

    ale_root = tmp_path / "ALE-Bench-data"
    ale_root.mkdir()
    (ale_root / "problem_ids.txt").write_text("ahc017\n", encoding="utf-8")
    _write_ale_archive(ale_root / "ahc017.zip")

    algotune_root = tmp_path / "AlgoTune"
    shutil.copytree(FIXTURE_ROOT / "algotune" / "AlgoTuneTasks", algotune_root / "AlgoTuneTasks")
    evaluation_script = algotune_root / "scripts" / "evaluate_results.py"
    evaluation_script.parent.mkdir()
    evaluation_script.write_text("# constructed evaluator fixture\n", encoding="utf-8")
    generation_file = algotune_root / "reports" / "generation.json"
    generation_file.parent.mkdir()
    generation_file.write_text('{"toy_speed": {}}\n', encoding="utf-8")
    algotune_data = tmp_path / "AlgoTune-data"
    algotune_data.mkdir()
    return {
        "horizon_math": horizon_root,
        "ale_bench": ale_root,
        "algotune": algotune_root,
        "algotune_data": algotune_data,
        "algotune_generation": generation_file,
    }


def _write_ale_archive(path: Path) -> None:
    payload = {
        "metadata": {
            "problem_id": "ahc017",
            "title": "Fixture AHC task",
            "problem_type": "batch",
            "score_type": "minimize",
            "contest_url": "https://atcoder.jp/contests/ahc017",
        },
        "constraints": {
            "time_limit": 2.0,
            "memory_limit": 1073741824,
        },
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ahc017/data.json", json.dumps(payload))
        archive.writestr("ahc017/statement_en.md", "Optimize the fixture graph.\n")


def _run_mapping(
    tmp_path: Path,
    *,
    verifier_id: str,
    verifier_config: dict[str, object],
) -> dict[str, object]:
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": f"registration-{verifier_id.rsplit('.', 1)[-1]}",
            "roles": [
                {"id": "solver", "target": "solver", "system_prompt": "Solve."},
                {"id": "judge", "target": "benchmark_verifier"},
            ],
            "steps": [
                {"id": "solve", "kind": "agent", "role": "solver"},
                {"id": "verify", "kind": "verifier", "role": "judge", "output": True},
            ],
            "entry_step": "solve",
            "transitions": [{"source": "solve", "target": "verify"}],
        },
        "dataset": {
            "path": str(tmp_path / "injected-inputs.jsonl"),
            "format": "jsonl",
            "input_key": "problem",
            "id_key": "id",
        },
        "runtimes": {
            "solver": {
                "type": "external",
                "options": {
                    "agent": "fake",
                    "model": "fixture-model",
                    "session": {"answer": "candidate"},
                },
            }
        },
        "verifiers": {
            "benchmark_verifier": {
                "type": "custom",
                "options": {"name": verifier_id, "config": verifier_config},
            }
        },
        "environment": {"type": "none"},
        "output": {"directory": str(tmp_path / "output"), "format": "jsonl"},
    }
