"""Optional composition exports canonical contracts and rejects retired paths."""

import importlib
import pickle
import subprocess
import sys

import pytest

LEAVES = (
    "config",
    "generation_sampling",
    "main",
    "adapters.prompt",
    "adapters.workflow.deadline",
    "adapters.workflow.mutation",
    "adapters.workflow.runtime",
    "adapters.workflow.serialization",
)


@pytest.mark.parametrize("leaf", LEAVES)
def test_integration_module_has_canonical_ownership(leaf):
    module = importlib.import_module(f"alphaapollo.integrations.hebe.{leaf}")
    assert module.__name__ == f"alphaapollo.integrations.hebe.{leaf}"


@pytest.mark.parametrize("suffix", ["", ".adapters", ".adapters.workflow"])
def test_integration_package_exports_owned_public_objects(suffix):
    module = importlib.import_module(f"alphaapollo.integrations.hebe{suffix}")
    assert module.__all__
    for name in module.__all__:
        value = getattr(module, name)
        if name == "AVAILABLE_ARTIFACT_ADAPTER_KINDS":
            from alphaapollo.integrations.hebe.adapters import AVAILABLE_ARTIFACT_ADAPTER_KINDS

            assert value is AVAILABLE_ARTIFACT_ADAPTER_KINDS
            assert type(value) is frozenset
            assert value == {"prompt", "workflow"}
        else:
            assert value.__module__.startswith("alphaapollo.integrations.hebe.")


def test_historical_configuration_pickle_requires_old_environment():
    from alphaapollo.integrations.hebe.config import EvidenceBinding

    with pytest.raises(ModuleNotFoundError):
        pickle.loads(b"calphaapollo.applications.optimization.config\nEvidenceBinding\n.")
    assert pickle.loads(pickle.dumps(EvidenceBinding)) is EvidenceBinding


@pytest.mark.parametrize(
    "entry",
    [
        "alphaapollo.integrations",
        "alphaapollo.integrations.hebe",
        "alphaapollo.integrations.diana",
        "alphaapollo.integrations.hebe",
    ],
)
def test_integration_package_import_is_cold(entry):
    code = f"""
import importlib, importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'alphacore', 'alphahebe', 'alphadiana', 'torch'}}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
importlib.import_module({entry!r})
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_native_runtime_port_keeps_exact_objects_and_version():
    from alphacore.artifacts.store import ArtifactStore
    from alphacore.generation.base import GenerationResponse

    from alphaapollo import native_runtime
    from alphaapollo.reasoning import agents

    assert native_runtime.NATIVE_RUNTIME_API_VERSION == 1
    assert native_runtime.AgentTask is agents.AgentTask
    assert native_runtime.AlphaApolloAgentRuntime is agents.AlphaApolloAgentRuntime
    assert native_runtime.GenerationResponse is GenerationResponse
    assert native_runtime.ArtifactStore is ArtifactStore


def test_canonical_optimization_module_has_cli_help():
    result = subprocess.run(
        [sys.executable, "-I", "-m", "alphaapollo.integrations.hebe.main", "--help"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
