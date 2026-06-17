"""Shared fixtures for alphaapollo sandbox/context tests."""
import pytest
from dataclasses import dataclass
from typing import Any

@pytest.fixture
def sample_task_instance():
    """A minimal TaskInstance for testing."""
    return {
        "task_id": "test_task_001",
        "task_description": "Run echo hello",
        "benchmark": "swebench",
        "metadata": {"repo": "test/repo", "base_commit": "abc123"},
    }

@pytest.fixture
def mock_env_result():
    """A mock EnvResult dict for testing."""
    return {
        "stdout": "hello\n",
        "stderr": "",
        "exit_code": 0,
        "fs_diff": {"created": [], "deleted": [], "modified": {}},
    }
