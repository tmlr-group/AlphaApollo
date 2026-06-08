"""Tests for TerminalBenchLoader.

Unit tests do not require terminal-bench package or network access.
Integration tests are marked @pytest.mark.terminalbench.
"""
import pytest
from alphaapollo.core.environments.sandbox.benchmarks.terminalbench import TerminalBenchLoader


def test_terminalbench_loader_constructs():
    loader = TerminalBenchLoader()
    assert loader is not None


def test_terminalbench_loader_custom_params():
    loader = TerminalBenchLoader(
        dataset_name="custom/dataset",
        version="v1.0",
        task_ids=["task_001", "task_002"],
        exclude_task_ids=["task_003"],
    )
    assert loader._dataset_name == "custom/dataset"
    assert loader._version == "v1.0"
    assert loader._task_ids == ["task_001", "task_002"]
    assert "task_003" in loader._exclude_task_ids


def test_import_error_without_package(monkeypatch):
    """TerminalBenchLoader raises ImportError with helpful message when terminal-bench missing."""
    import builtins
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if "terminal_bench" in name:
            raise ImportError("No module named 'terminal_bench'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    loader = TerminalBenchLoader()
    with pytest.raises(ImportError, match="terminal-bench"):
        loader.load()


@pytest.mark.terminalbench
def test_loader_returns_task_instances():
    """Loads instances from TerminalBench. Requires terminal-bench + network."""
    pytest.importorskip("terminal_bench")
    loader = TerminalBenchLoader()
    instances = loader.load()
    assert len(instances) > 0


@pytest.mark.terminalbench
def test_task_instance_has_required_fields():
    """Each TaskInstance has required fields. Requires terminal-bench."""
    pytest.importorskip("terminal_bench")
    from alphaapollo.core.environments.sandbox.base_env import TaskInstance
    loader = TerminalBenchLoader()
    instances = loader.load()
    first = instances[0]
    assert isinstance(first, TaskInstance)
    assert first.task_id != ""
    assert first.benchmark == "terminalbench"
    assert "task_dir" in first.metadata
