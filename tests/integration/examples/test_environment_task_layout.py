"""Repository-level contracts for task-owned environment examples."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_EXAMPLES = _ROOT / "examples"
_CIRCLE_PACKING = _EXAMPLES / "math/circle_packing"


def test_environment_examples_are_grouped_by_task() -> None:
    assert not (_EXAMPLES / "_unowned").exists()
    for relative_path in ("Containerfile", "README.md", "initial_program.py", "run_candidate.py"):
        assert (_CIRCLE_PACKING / relative_path).is_file()


def test_task_owned_python_examples_parse() -> None:
    paths = tuple(_CIRCLE_PACKING.rglob("*.py"))
    assert paths
    for path in paths:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_circle_packing_image_bounds_native_thread_pools() -> None:
    containerfile = (_EXAMPLES / "math/circle_packing/Containerfile").read_text(encoding="utf-8")

    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        assert f"{variable}=1" in containerfile


@pytest.mark.parametrize("relative_path", ["software/alfworld", "basic/search", "software/sokoban"])
def test_removed_benchmark_examples_are_absent(relative_path: str) -> None:
    assert not (_EXAMPLES / relative_path).exists()


def test_docs_do_not_reference_the_removed_holding_area() -> None:
    referenced_files = [
        _ROOT / "examples/README.md",
        *(_ROOT / "docs/guides/environments").glob("*.md"),
    ]
    for path in referenced_files:
        assert "examples/_unowned" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "relative_path",
    (
        "math/aime/_aime26_common.sh",
        "basic/deep_research/run_research.sh",
    ),
)
def test_relocated_launcher_resolves_repository_root(relative_path, tmp_path) -> None:
    launcher = _EXAMPLES / relative_path
    assignment = next(
        line for line in launcher.read_text().splitlines() if line.startswith("repo_root=")
    )
    # Evaluate only the root assignment: never execute training or preparation.
    result = subprocess.run(
        [
            "bash",
            "-c",
            assignment.replace("${BASH_SOURCE[0]}", "$1") + '; printf "%s" "$repo_root"',
            "launcher-root-contract",
            str(launcher),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert Path(result.stdout) == _ROOT
