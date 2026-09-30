"""Shared layout, registration, and source-audit checks for Math benchmarks."""

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from alphaapollo.reasoning.verification import Verifier, get_custom_verifier_factory
from alphaapollo.reasoning.verification import registry as custom_verifier_registry
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.resources import compose_resources
from examples.math.ale_bench.feedback_verifier import AleBenchFeedbackVerifier
from examples.math.ale_bench.problem import ALE_BENCH_SOURCE_REVISION
from examples.math.ale_bench.verifier import AleBenchVerifier
from examples.math.algotune.verifier import AlgoTuneVerifier
from examples.math.horizon_math.verifier import (
    _AUDITED_EVALUATOR_PATHS,
    HorizonMathVerifier,
)
from examples.math.registry import MATH_VERIFIERS, register_math_verifiers
from examples.math.verifier_support import (
    audit_git_checkout,
    candidate_process_environment,
    run_candidate_process,
)

BENCHMARK_PACKAGES = {
    "horizon_math": "math.horizon_math",
    "ale_bench": "math.ale_bench",
    "algotune": "math.algotune",
}
THIN_PACKAGE_FILES = {
    ".gitignore",
    "README.md",
    "__init__.py",
    "config.yaml",
    "problem.py",
    "verifier.py",
    "workflow.yaml",
}
ALE_BENCH_ITERATIVE_FILES = {
    "VALIDATION.md",
    "config_iterative.yaml",
    "feedback_verifier.py",
    "main.py",
    "run_iterative.py",
    "unified_verifier.py",
    "workflow_iterative.yaml",
}
FIXTURE_ROOT = Path(__file__).parent / "fixtures"


def test_benchmark_adapters_are_task_owned_and_registered() -> None:
    repository_root = Path(__file__).resolve().parents[4]

    for package, verifier_name in BENCHMARK_PACKAGES.items():
        assert (repository_root / "examples" / "math" / package / "problem.py").is_file()
        assert (repository_root / "examples" / "math" / package / "verifier.py").is_file()
        assert verifier_name in MATH_VERIFIERS


def test_benchmark_packages_do_not_vendor_upstream_suites() -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is unavailable")
    repository_root = Path(__file__).resolve().parents[4]

    for package in BENCHMARK_PACKAGES:
        prefix = Path("examples") / "math" / package
        completed = subprocess.run(
            (
                git,
                "-C",
                str(repository_root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                str(prefix),
            ),
            check=True,
            capture_output=True,
            text=True,
        )
        tracked_names = {
            Path(line).relative_to(prefix).as_posix()
            for line in completed.stdout.splitlines()
            if line and (repository_root / line).is_file()
        }
        expected = THIN_PACKAGE_FILES
        if package == "horizon_math":
            expected = expected | {
                "main.py",
                "diagnostics.py",  # Advisory interpretation stays separate from official scoring.
                "qualification.py",
                "qualification.json",
                "VALIDATION.md",
            }
        elif package == "ale_bench":
            expected = expected | ALE_BENCH_ITERATIVE_FILES
        assert tracked_names == expected


def test_fresh_registry_composes_benchmark_verifiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pin the documented registration -> config -> resource-build path."""

    monkeypatch.setattr(custom_verifier_registry, "_FACTORIES", {})
    monkeypatch.setattr(
        "examples.math.horizon_math.verifier.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "examples.math.algotune.verifier.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "examples.math.ale_bench.verifier.audit_git_checkout",
        lambda *args, **kwargs: True,
    )
    roots = _benchmark_roots(tmp_path)
    verifier_configs = {
        "math.horizon_math": {
            "upstream_root": str(roots["horizon_math"]),
            "allow_unsafe_host_execution": True,
        },
        "math.ale_bench": {
            "source_revision": ALE_BENCH_SOURCE_REVISION,
            "upstream_root": str(roots["ale_bench_upstream"]),
            "data_dir": str(roots["ale_bench"]),
        },
        "math.ale_bench_feedback": {
            "source_revision": ALE_BENCH_SOURCE_REVISION,
            "upstream_root": str(roots["ale_bench_upstream"]),
            "data_dir": str(roots["ale_bench"]),
            "workspace": str(tmp_path / "ale-feedback-workspace"),
            "algorithm_versions": str(tmp_path / "ale-feedback-versions"),
            "round_budget": 1,
            "private_final": False,
        },
        "math.algotune": {
            "upstream_root": str(roots["algotune"]),
            "data_dir": str(roots["algotune_data"]),
            "generation_file": str(roots["algotune_generation"]),
            "allow_unsafe_host_execution": True,
        },
    }
    expected_types = {
        "math.horizon_math": HorizonMathVerifier,
        "math.ale_bench": AleBenchVerifier,
        "math.ale_bench_feedback": AleBenchFeedbackVerifier,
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


def test_candidate_environment_keeps_temporary_outputs_in_workspace(tmp_path: Path) -> None:
    environment = candidate_process_environment(tmp_path)

    assert environment["TMPDIR"] == str(tmp_path)
    assert environment["TMP"] == str(tmp_path)
    assert environment["TEMP"] == str(tmp_path)
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert environment["PYTHONPYCACHEPREFIX"] == str(tmp_path / "pycache")
    assert environment["XDG_CACHE_HOME"] == str(tmp_path / "cache")


@pytest.mark.skipif(os.name != "posix", reason="candidate process supervision requires POSIX")
def test_candidate_timeout_reaps_same_group_descendant_processes(tmp_path: Path) -> None:
    ready = tmp_path / "descendant-started.txt"
    release = tmp_path / "release-descendant.txt"
    sentinel = tmp_path / "orphan-output.txt"
    child = "\n".join(
        (
            "import pathlib, signal, time",
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)",
            f"pathlib.Path({str(ready)!r}).write_text('ready', encoding='utf-8')",
            f"release = pathlib.Path({str(release)!r})",
            "while not release.exists():",
            "    time.sleep(0.01)",
            f"pathlib.Path({str(sentinel)!r}).write_text('leaked', encoding='utf-8')",
        )
    )
    parent = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "time.sleep(10)"
    )

    with pytest.raises(subprocess.TimeoutExpired):
        run_candidate_process(
            (sys.executable, "-c", parent),
            cwd=tmp_path,
            # Allow the supervisor, parent and descendant to start on busy hosts.
            timeout_s=2.0,
            env=candidate_process_environment(tmp_path),
        )

    assert ready.is_file(), "the descendant must start before the timeout"
    release.write_text("release", encoding="utf-8")
    time.sleep(0.5)
    assert not sentinel.exists()


@pytest.mark.skipif(os.name != "posix", reason="candidate process supervision requires POSIX")
def test_candidate_success_reaps_same_group_descendant_processes(tmp_path: Path) -> None:
    ready = tmp_path / "descendant-started.txt"
    release = tmp_path / "release-descendant.txt"
    sentinel = tmp_path / "orphan-output.txt"
    child = "\n".join(
        (
            "import pathlib, signal, time",
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)",
            f"pathlib.Path({str(ready)!r}).write_text('ready', encoding='utf-8')",
            f"release = pathlib.Path({str(release)!r})",
            "while not release.exists():",
            "    time.sleep(0.01)",
            f"pathlib.Path({str(sentinel)!r}).write_text('leaked', encoding='utf-8')",
        )
    )
    parent = "\n".join(
        (
            "import pathlib, subprocess, sys, time",
            f"subprocess.Popen([sys.executable, '-c', {child!r}],",
            "    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)",
            f"ready = pathlib.Path({str(ready)!r})",
            "while not ready.exists():",
            "    time.sleep(0.01)",
        )
    )

    completed = run_candidate_process(
        (sys.executable, "-c", parent),
        cwd=tmp_path,
        timeout_s=5.0,
        env=candidate_process_environment(tmp_path),
    )

    assert completed.returncode == 0
    assert ready.is_file(), "the descendant must start before the parent exits"
    release.write_text("release", encoding="utf-8")
    time.sleep(0.5)
    assert not sentinel.exists()


def _benchmark_roots(tmp_path: Path) -> dict[str, Path]:
    horizon_root = tmp_path / "HorizonMath"
    shutil.copytree(FIXTURE_ROOT / "horizon_math" / "catalog", horizon_root / "data")
    shutil.copytree(FIXTURE_ROOT / "horizon_math" / "scripts", horizon_root / "scripts")

    ale_root = tmp_path / "ALE-Bench-data"
    ale_root.mkdir()
    (ale_root / "problem_ids.txt").write_text("ahc017\n", encoding="utf-8")
    _write_ale_archive(ale_root / "ahc017.zip")
    ale_upstream = tmp_path / "ALE-Bench"
    (ale_upstream / "src" / "ale_bench").mkdir(parents=True)
    (ale_upstream / "src" / "ale_bench" / "__init__.py").write_text(
        "# constructed package fixture\n",
        encoding="utf-8",
    )
    (ale_upstream / "pyproject.toml").write_text(
        "[project]\nname = 'ale-bench-fixture'\nversion = '0'\n",
        encoding="utf-8",
    )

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
        "ale_bench_upstream": ale_upstream,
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
        "image_files": {},
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ahc017/data.json", json.dumps(payload))
        archive.writestr("ahc017/statement_en.md", "Optimize the fixture graph.\n")
        archive.writestr("ahc017/example_input.txt", "fixture input\n")
        archive.writestr("ahc017/example_output.txt", "fixture output\n")
        archive.writestr("ahc017/tools/README.md", "fixture tools\n")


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
