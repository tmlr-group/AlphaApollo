"""Canonical agent contracts, shared records, launchers and packaged resources."""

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
    "observation_history",
    "trajectory_slot",
    "external.cli",
    "external.smoke",
    "external.agents.claude_code",
    "external.agents.codex",
    "external.agents.codex_app_server",
    "external.agents.fake",
    "external.agents.pi",
    "external.bridge._action_socket",
    "external.bridge._socket_json",
    "external.bridge.environment_socket",
    "external.bridge.local_tools",
    "external.bridge.mcp_config",
    "external.bridge.mcp_server",
    "external.bridge.tool_socket",
)


@pytest.mark.parametrize("suffix", LEAVES)
def test_agent_leaf_has_canonical_owner(suffix):
    module = importlib.import_module(f"alphaapollo.reasoning.agents.{suffix}")
    assert module.__name__ == f"alphaapollo.reasoning.agents.{suffix}"


def test_canonical_contract_pickle_has_one_class_owner():
    from alphaapollo.reasoning.agents.agent_runtime import AgentTask

    assert AgentTask.__module__ == "alphaapollo.reasoning.agents.agent_runtime"
    assert pickle.loads(pickle.dumps(AgentTask)) is AgentTask


@pytest.mark.parametrize("suffix", ["", ".external", ".external.agents", ".external.bridge"])
def test_agent_package_exports_resolve_owned_objects(suffix):
    module = importlib.import_module(f"alphaapollo.reasoning.agents{suffix}")
    for name in module.__all__:
        value = getattr(module, name)
        if name in {"RuntimeObserver", "RuntimeStage", "RuntimeStageEvent"}:
            owner = importlib.import_module("alphaapollo.reasoning.agents.events")
            assert value is getattr(owner, name)
        elif name in {"BRIDGE_MODULE", "BRIDGE_SERVER_NAME"}:
            owner = importlib.import_module(
                "alphaapollo.reasoning.agents.external.bridge.mcp_config"
            )
            assert value is getattr(owner, name)
            assert isinstance(value, str) and value
            if name == "BRIDGE_MODULE":
                assert value == "alphaapollo.reasoning.agents.external.bridge.mcp_server"
        else:
            assert value.__module__.startswith("alphaapollo.reasoning.agents.")


@pytest.mark.parametrize(
    "historical",
    [
        b"calphaapollo.reasoning.runtime.agent_runtime\nAgentResult\n.",
        b"calphaapollo.reasoning.runtime.agent_runtime\nAgentTask\n.",
        b"calphaapollo.reasoning.runtime\nAgentTask\n.",
    ],
)
def test_historical_agent_pickle_requires_preserved_old_environment(historical):
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(historical)


def test_cold_contract_import_does_not_acquire_external_integrations():
    code = """
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('alphadiana', 'alphahebe', 'torch', 'transformers',
            'alphaapollo.reasoning.agents.external',
            'alphaapollo.workflows', 'alphaapollo.task_service', 'alphacore_gui')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from alphaapollo.reasoning.agents import AgentTask
assert AgentTask.__module__ == "alphaapollo.reasoning.agents.agent_runtime"
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("suffix", ["external.smoke", "external.bridge.mcp_server"])
def test_canonical_agent_module_launchers_have_help(suffix):
    result = subprocess.run(
        [sys.executable, "-I", "-m", f"alphaapollo.reasoning.agents.{suffix}", "--help"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_pi_uses_packaged_canonical_extension_and_bridge():
    from alphaapollo.reasoning.agents.external.agents.pi import EXTENSION_PATH
    from alphaapollo.reasoning.agents.external.bridge.mcp_config import BRIDGE_MODULE

    resource = importlib.resources.files("alphaapollo.reasoning.agents.external.bridge").joinpath(
        "pi_extension.ts"
    )
    assert Path(str(resource)).resolve() == EXTENSION_PATH.resolve()
    assert "export default" in resource.read_text()
    assert BRIDGE_MODULE == "alphaapollo.reasoning.agents.external.bridge.mcp_server"
