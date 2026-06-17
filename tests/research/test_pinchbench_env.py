"""Pytest test stubs for PinchBenchEnv and PinchBenchLoader.

These are import-level and mock-based unit tests. Tests that create
PinchBenchEnv instances require Docker (they are skipped automatically
if Docker is unavailable).

Run with:
  pytest tests/research/test_pinchbench_env.py -q
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest


def _docker_available() -> bool:
    """Check if Docker daemon is reachable."""
    try:
        import docker
        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        return False


requires_docker = pytest.mark.skipif(
    not _docker_available(),
    reason="Docker daemon not available",
)


# ---------------------------------------------------------------------------
# Import tests
# ---------------------------------------------------------------------------

def test_pinchbench_env_importable():
    """PinchBenchEnv is importable from the sandbox package."""
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv  # noqa: F401

    assert PinchBenchEnv is not None


def test_pinchbench_loader_importable():
    """PinchBenchLoader is importable from the benchmarks package."""
    from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader  # noqa: F401

    assert PinchBenchLoader is not None


def test_pinchbench_tasks_catalog_importable():
    """PINCHBENCH_TASKS catalog is importable and has expected count."""
    from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PINCHBENCH_TASKS

    assert isinstance(PINCHBENCH_TASKS, list)
    assert len(PINCHBENCH_TASKS) == 23


# ---------------------------------------------------------------------------
# Class hierarchy tests
# ---------------------------------------------------------------------------

def test_pinchbench_env_inherits_base_env():
    """PinchBenchEnv inherits from BaseEnv."""
    from alphaapollo.core.environments.sandbox.base_env import BaseEnv
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    assert issubclass(PinchBenchEnv, BaseEnv)


def test_pinchbench_env_implements_base_env_interface():
    """PinchBenchEnv implements all required BaseEnv methods."""
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    assert hasattr(PinchBenchEnv, "execute")
    assert hasattr(PinchBenchEnv, "reset")
    assert hasattr(PinchBenchEnv, "get_state")
    assert hasattr(PinchBenchEnv, "check_solved")
    assert hasattr(PinchBenchEnv, "close")


# ---------------------------------------------------------------------------
# PinchBenchLoader tests
# ---------------------------------------------------------------------------

def test_loader_load_returns_task_instances():
    """PinchBenchLoader.load() returns a list of TaskInstance objects."""
    from alphaapollo.core.environments.sandbox.base_env import TaskInstance
    from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader

    loader = PinchBenchLoader()
    instances = loader.load()
    assert isinstance(instances, list)
    assert len(instances) == 23
    for inst in instances:
        assert isinstance(inst, TaskInstance)


def test_loader_load_benchmark_field():
    """PinchBenchLoader.load() sets benchmark='pinchbench' on all instances."""
    from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader

    loader = PinchBenchLoader()
    instances = loader.load()
    for inst in instances:
        assert inst.benchmark == "pinchbench"


def test_loader_get_task_ids_returns_strings():
    """PinchBenchLoader.get_task_ids() returns a list of strings."""
    from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader

    loader = PinchBenchLoader()
    ids = loader.get_task_ids()
    assert isinstance(ids, list)
    assert len(ids) == 23
    for task_id in ids:
        assert isinstance(task_id, str)
        assert len(task_id) > 0


def test_loader_task_ids_filter():
    """PinchBenchLoader with task_ids filter returns only matching tasks."""
    from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader

    loader = PinchBenchLoader(task_ids=["task_01_calendar", "task_02_daily_summary"])
    instances = loader.load()
    assert len(instances) == 2
    ids = {i.task_id for i in instances}
    assert "task_01_calendar" in ids
    assert "task_02_daily_summary" in ids


def test_loader_exclude_task_ids():
    """PinchBenchLoader with exclude_task_ids excludes specified tasks."""
    from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader

    loader = PinchBenchLoader(exclude_task_ids=["task_01_calendar"])
    instances = loader.load()
    assert len(instances) == 22
    ids = [i.task_id for i in instances]
    assert "task_01_calendar" not in ids


def test_loader_category_metadata():
    """PinchBenchLoader.load() includes category in task metadata."""
    from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader

    loader = PinchBenchLoader()
    instances = loader.load()
    categories = {i.metadata["category"] for i in instances}
    expected_categories = {"productivity", "research", "writing", "coding", "analysis", "email", "memory", "skills"}
    assert categories == expected_categories


# ---------------------------------------------------------------------------
# PinchBenchEnv tests (require Docker)
# ---------------------------------------------------------------------------

@requires_docker
def test_env_execute_returns_env_result():
    """PinchBenchEnv.execute() returns EnvResult with correct fields."""
    from alphaapollo.core.environments.sandbox.base_env import EnvResult
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    task = SimpleNamespace(task_id="test_exec")
    with PinchBenchEnv(task=task) as env:
        result = env.execute("echo hello")
        assert isinstance(result, EnvResult)
        assert isinstance(result.stdout, str)
        assert isinstance(result.stderr, str)
        assert isinstance(result.exit_code, int)
        assert result.exit_code == 0
        assert "hello" in result.stdout


@requires_docker
def test_env_reset_clears_cwd():
    """PinchBenchEnv.reset() resets tracked cwd to '/'."""
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    task = SimpleNamespace(task_id="test_reset")
    with PinchBenchEnv(task=task) as env:
        env._cwd = "/tmp/something"
        env.reset()
        assert env._cwd == "/"


@requires_docker
def test_env_get_state_returns_state_snapshot():
    """PinchBenchEnv.get_state() returns StateSnapshot."""
    from alphaapollo.core.environments.sandbox.base_env import StateSnapshot
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    task = SimpleNamespace(task_id="test_state")
    with PinchBenchEnv(task=task) as env:
        state = env.get_state()
        assert isinstance(state, StateSnapshot)
        assert isinstance(state.cwd, str)
        assert isinstance(state.working_dir_contents, str)


@requires_docker
def test_env_check_solved_returns_false_without_pinchbench_dir():
    """PinchBenchEnv.check_solved() returns False when pinchbench_dir is None."""
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    task = SimpleNamespace(task_id="test_solved")
    with PinchBenchEnv(task=task, pinchbench_dir=None) as env:
        result = env.check_solved()
        assert result is False


@requires_docker
def test_env_context_manager():
    """PinchBenchEnv works as a context manager."""
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    task = SimpleNamespace(task_id="test_ctx")
    with PinchBenchEnv(task=task) as env:
        result = env.execute("echo ctx_manager_test")
        assert result.exit_code == 0
        assert "ctx_manager_test" in result.stdout


@requires_docker
def test_env_execute_captures_exit_code():
    """PinchBenchEnv.execute() captures non-zero exit codes."""
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    task = SimpleNamespace(task_id="test_exitcode")
    with PinchBenchEnv(task=task) as env:
        result = env.execute("exit 42")
        assert result.exit_code == 42


@requires_docker
def test_env_fs_diff_always_empty():
    """PinchBenchEnv.execute() always returns empty FsDiff."""
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

    task = SimpleNamespace(task_id="test_fsdiff")
    with PinchBenchEnv(task=task) as env:
        result = env.execute("echo test")
        assert result.fs_diff.created == []
        assert result.fs_diff.deleted == []
        assert result.fs_diff.modified == {}


@requires_docker
def test_env_docker_isolation():
    """PinchBenchEnv executes commands inside Docker, not on host."""
    from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv
    import os
    import tempfile

    task = SimpleNamespace(task_id="test_isolation")
    marker = f"pinchbench_isolation_test_{os.getpid()}"

    with PinchBenchEnv(task=task) as env:
        # Create a file inside the container
        env.execute(f"echo '{marker}' > /tmp/{marker}.txt")
        # Verify it exists inside container
        result = env.execute(f"cat /tmp/{marker}.txt")
        assert marker in result.stdout

    # Verify it does NOT exist on the host
    assert not os.path.exists(f"/tmp/{marker}.txt")
