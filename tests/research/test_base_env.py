"""Tests for BaseEnv ABC, EnvResult, FsDiff, StateSnapshot, TaskInstance."""
import inspect
import pytest
from alphaapollo.core.environments.sandbox.base_env import (
    BaseEnv,
    EnvResult,
    FsDiff,
    StateSnapshot,
    TaskInstance,
)


def test_env_result_construction():
    result = EnvResult(stdout="hello\n", stderr="", exit_code=0)
    assert result.stdout == "hello\n"
    assert result.stderr == ""
    assert result.exit_code == 0
    assert isinstance(result.fs_diff, FsDiff)


def test_fs_diff_construction():
    diff = FsDiff(created=["a.txt"], deleted=["b.txt"], modified={"c.py": {"before": "x", "after": "y"}})
    assert "a.txt" in diff.created
    assert "b.txt" in diff.deleted
    assert diff.modified["c.py"]["before"] == "x"


def test_fs_diff_defaults_empty():
    diff = FsDiff()
    assert diff.created == []
    assert diff.deleted == []
    assert diff.modified == {}


def test_state_snapshot_construction():
    snap = StateSnapshot(cwd="/workspace", working_dir_contents="total 4\ndrwxr-xr-x 2 root root 4096 ...")
    assert snap.cwd == "/workspace"
    assert "total" in snap.working_dir_contents


def test_task_instance_construction():
    task = TaskInstance(task_id="test_001", task_description="Fix the bug", benchmark="swebench")
    assert task.task_id == "test_001"
    assert task.benchmark == "swebench"
    assert task.metadata == {}


def test_task_instance_with_metadata():
    task = TaskInstance(
        task_id="astropy__astropy-1234",
        task_description="Fix import error",
        benchmark="swebench",
        metadata={"repo": "astropy/astropy", "base_commit": "abc123"},
    )
    assert task.metadata["repo"] == "astropy/astropy"


def test_base_env_is_abstract():
    assert inspect.isabstract(BaseEnv)


def test_base_env_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseEnv()


def test_base_env_abstract_methods():
    abstract_methods = BaseEnv.__abstractmethods__
    assert "execute" in abstract_methods
    assert "reset" in abstract_methods
    assert "get_state" in abstract_methods
