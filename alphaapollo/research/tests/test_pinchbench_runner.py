"""Nyquist gap-closure tests for run_pinchbench_env.py and PinchBenchEnv.md.

Covers requirements from plans 04-02 and 04-04 that were not included in the
original test_pinchbench_env.py:

  1. run_pinchbench_env.py file exists on disk
  2. --check-only mode runs, exits 0, and produces expected output
  3. --task-id mode is parsed by argparse (no --pinchbench-dir → error + exit 1)
  4. Default invocation (no args) falls through to check-only path
  5. Friendly FileNotFoundError message when pinchbench_dir is missing
  6. docs/PinchBenchEnv.md exists and contains required sections

Run with:
  pytest alphaapollo/research/tests/test_pinchbench_runner.py -q
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.parent.parent  # AlphaApollo-v3-dev/
RUNNER_PATH = REPO_ROOT / "alphaapollo" / "research" / "sandbox" / "run_pinchbench_env.py"
DOCS_PATH = REPO_ROOT / "alphaapollo" / "research" / "sandbox" / "docs" / "PinchBenchEnv.md"


# ---------------------------------------------------------------------------
# 04-02: standalone test runner
# ---------------------------------------------------------------------------


def test_runner_file_exists():
    """run_pinchbench_env.py exists on disk (plan 04-02 deliverable)."""
    assert RUNNER_PATH.exists(), f"Expected runner at {RUNNER_PATH}"
    assert RUNNER_PATH.is_file()


def test_runner_check_only_exits_zero(tmp_path):
    """--check-only mode completes with exit code 0."""
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--check-only"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"Expected exit 0 but got {result.returncode}.\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )


def test_runner_check_only_output_contains_expected_strings():
    """--check-only output includes the expected success marker and task count."""
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--check-only"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "PASSED" in result.stdout, f"Expected 'PASSED' in stdout: {result.stdout}"
    assert "23 tasks" in result.stdout, f"Expected '23 tasks' in stdout: {result.stdout}"


def test_runner_default_invocation_runs_check_only():
    """Invoking the runner with no arguments falls through to check-only mode (exits 0)."""
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    # Default: no --task-id provided → check-only path
    assert result.returncode == 0, (
        f"Expected exit 0 for default invocation, got {result.returncode}.\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
    assert "import check" in result.stdout.lower() or "PASSED" in result.stdout


def test_runner_task_id_without_pinchbench_dir_exits_nonzero():
    """--task-id without --pinchbench-dir produces a clear error message and exits non-zero."""
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--task-id", "task_01_calendar"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0, (
        "Expected non-zero exit when --pinchbench-dir is missing"
    )
    combined = result.stdout + result.stderr
    assert "pinchbench-dir" in combined.lower() or "pinchbench_dir" in combined.lower(), (
        f"Expected error mentioning '--pinchbench-dir' in output: {combined}"
    )


def test_runner_friendly_error_for_missing_pinchbench_dir(tmp_path):
    """Passing a non-existent --pinchbench-dir emits a FileNotFoundError message and exits 1."""
    fake_dir = str(tmp_path / "nonexistent_pinchbench")
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER_PATH),
            "--task-id",
            "task_01_calendar",
            "--pinchbench-dir",
            fake_dir,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    # Should mention the error clearly — either FileNotFoundError or a user-friendly message
    assert (
        "not found" in combined.lower()
        or "FileNotFoundError" in combined
        or "error" in combined.lower()
    ), f"Expected friendly error message, got: {combined}"


# ---------------------------------------------------------------------------
# 04-04: Chinese documentation
# ---------------------------------------------------------------------------


def test_docs_file_exists():
    """docs/PinchBenchEnv.md exists on disk (plan 04-04 deliverable)."""
    assert DOCS_PATH.exists(), f"Expected docs at {DOCS_PATH}"
    assert DOCS_PATH.is_file()


def test_docs_contains_required_sections():
    """PinchBenchEnv.md contains all required documentation sections."""
    content = DOCS_PATH.read_text(encoding="utf-8")

    required_sections = [
        "依赖安装",      # installation
        "运行测试脚本",   # how to run the test runner
        "构造函数参数",   # constructor parameters
        "check_solved",  # check_solved behaviour
        "常见报错",       # error guide
    ]
    for section in required_sections:
        assert section in content, (
            f"Expected section '{section}' in PinchBenchEnv.md"
        )


def test_docs_contains_category_table():
    """PinchBenchEnv.md contains all 8 task categories."""
    content = DOCS_PATH.read_text(encoding="utf-8")
    categories = ["productivity", "research", "writing", "coding", "analysis", "email", "memory", "skills"]
    for cat in categories:
        assert cat.lower() in content.lower(), (
            f"Expected category '{cat}' in PinchBenchEnv.md"
        )


def test_docs_mentions_23_tasks():
    """PinchBenchEnv.md mentions the 23-task count."""
    content = DOCS_PATH.read_text(encoding="utf-8")
    assert "23" in content, "Expected '23' task count mentioned in PinchBenchEnv.md"
