"""Canonical agent ownership keeps historical imports, launchers and resources usable."""

import importlib
import importlib.resources
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

LEAVES = (
    "agent_runtime",
    "alphaapollo_agent_runtime",
    "environment_episode",
    "environment_lifecycle",
    "evidence",
    "external_agent_runtime",
    "observability",
    "observation_history",
    "trajectory_slot",
    "external.cli",
    "external.smoke",
    "external.agents._codex_observations",
    "external.agents.claude_code",
    "external.agents.codex",
    "external.agents.codex_app_server",
    "external.agents.fake",
    "external.agents.pi",
    "external.bridge._action_socket",
    "external.bridge.environment_socket",
    "external.bridge.local_tools",
    "external.bridge.mcp_config",
    "external.bridge.mcp_server",
    "external.bridge.tool_socket",
)


@pytest.mark.parametrize("suffix", LEAVES)
def test_historical_leaf_is_the_same_module_as_canonical_owner(suffix):
    old = importlib.import_module(f"alphaapollo.reasoning.runtime.{suffix}")
    new = importlib.import_module(f"alphaapollo.reasoning.agents.{suffix}")
    assert old is new


@pytest.mark.parametrize("first", ["runtime", "agents"])
def test_cold_import_order_preserves_single_class_owner(first):
    second = "agents" if first == "runtime" else "runtime"
    code = f"""
import importlib, pickle
first=importlib.import_module('alphaapollo.reasoning.{first}.agent_runtime')
second=importlib.import_module('alphaapollo.reasoning.{second}.agent_runtime')
assert first is second
assert first.AgentTask is second.AgentTask
assert first.AgentTask.__module__ == 'alphaapollo.reasoning.agents.agent_runtime'
historical=b'calphaapollo.reasoning.runtime.agent_runtime\\nAgentTask\\n.'
assert pickle.loads(historical) is first.AgentTask
assert pickle.loads(b'calphaapollo.reasoning.runtime\\nAgentTask\\n.') is first.AgentTask
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("suffix", ["", ".external", ".external.agents", ".external.bridge"])
def test_package_facade_retains_legacy_search_path_and_public_objects(suffix):
    old = importlib.import_module(f"alphaapollo.reasoning.runtime{suffix}")
    new = importlib.import_module(f"alphaapollo.reasoning.agents{suffix}")
    assert old.__path__ != new.__path__
    assert old.__all__ == new.__all__
    for name in old.__all__:
        assert getattr(old, name) is getattr(new, name)


def test_legacy_leaf_patch_reaches_canonical_callers(monkeypatch):
    old = importlib.import_module("alphaapollo.reasoning.runtime.external.agents.pi")
    new = importlib.import_module("alphaapollo.reasoning.agents.external.agents.pi")
    marker = object()
    monkeypatch.setattr(old, "EXTENSION_PATH", marker)
    assert new.EXTENSION_PATH is marker


def test_historical_pickle_class_lookup_preserves_public_identity():
    from alphaapollo.reasoning.agents.agent_runtime import AgentResult

    assert (
        pickle.loads(b"calphaapollo.reasoning.runtime.agent_runtime\nAgentResult\n.") is AgentResult
    )


def test_cold_contract_import_does_not_acquire_external_integrations():
    code = """
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('alphadiana', 'alphahebe', 'torch', 'transformers',
            'alphaapollo.reasoning.agents.external', 'alphaapollo.reasoning.runtime.external',
            'alphaapollo.workflows', 'alphaapollo.workbench')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.reasoning.runtime import AgentTask as LegacyTask
assert AgentTask is LegacyTask
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("suffix", ["external.smoke", "external.bridge.mcp_server"])
def test_historical_and_canonical_module_launchers_have_same_help(suffix):
    results = [
        subprocess.run(
            [sys.executable, "-I", "-m", f"alphaapollo.reasoning.{owner}.{suffix}", "--help"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        for owner in ("runtime", "agents")
    ]
    assert all(result.returncode == 0 for result in results), results
    assert results[0].stdout == results[1].stdout
    assert "usage:" in results[0].stdout


def test_legacy_pi_resource_forwards_to_packaged_canonical_extension():
    from alphaapollo.reasoning.agents.external.agents.pi import EXTENSION_PATH
    from alphaapollo.reasoning.agents.external.bridge.mcp_config import BRIDGE_MODULE

    old = importlib.resources.files("alphaapollo.reasoning.runtime.external.bridge").joinpath(
        "pi_extension.ts"
    )
    new = importlib.resources.files("alphaapollo.reasoning.agents.external.bridge").joinpath(
        "pi_extension.ts"
    )
    assert old.read_text() == (
        "// Legacy resource entry point; keep one canonical extension implementation.\n"
        'export { default } from "../../../agents/external/bridge/pi_extension.ts";\n'
    )
    assert (
        Path(str(old)).parent.joinpath("../../../agents/external/bridge/pi_extension.ts").resolve()
        == Path(str(new)).resolve()
        == EXTENSION_PATH.resolve()
    )
    assert "export default" in new.read_text()
    # Persisted MCP configurations remain a stable public launch contract.
    assert BRIDGE_MODULE == "alphaapollo.reasoning.runtime.external.bridge.mcp_server"


@pytest.mark.parametrize(
    ("suffix", "name"),
    [
        ("", "AgentTask"),
        (".external", "session_factory"),
        (".external.agents", "PiSession"),
        (".external.bridge", "alphaapollo_bridge"),
    ],
)
def test_legacy_package_patch_and_deletion_reach_canonical_consumers(monkeypatch, suffix, name):
    old = importlib.import_module(f"alphaapollo.reasoning.runtime{suffix}")
    new = importlib.import_module(f"alphaapollo.reasoning.agents{suffix}")
    original = getattr(new, name)
    marker = object()
    monkeypatch.setattr(old, name, marker)
    assert getattr(new, name) is marker
    assert getattr(old, name) is marker
    monkeypatch.delattr(old, name)
    assert not hasattr(new, name)
    monkeypatch.undo()
    assert getattr(old, name) is getattr(new, name) is original
