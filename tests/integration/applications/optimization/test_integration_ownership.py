"""Optional composition has one owner and keeps supported legacy objects."""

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
def test_legacy_integration_module_is_canonical(leaf):
    assert importlib.import_module(
        f"alphaapollo.applications.optimization.{leaf}"
    ) is importlib.import_module(f"alphaapollo.integrations.hebe.{leaf}")


@pytest.mark.parametrize("suffix", ["", ".adapters", ".adapters.workflow"])
def test_legacy_package_exports_and_patches_reach_canonical_owner(monkeypatch, suffix):
    old = importlib.import_module(f"alphaapollo.applications.optimization{suffix}")
    new = importlib.import_module(f"alphaapollo.integrations.hebe{suffix}")
    assert old.__all__ == new.__all__
    for name in old.__all__:
        assert getattr(old, name) is getattr(new, name)
    name = old.__all__[0]
    original = getattr(new, name)
    marker = object()
    with monkeypatch.context() as patch:
        patch.setattr(old, name, marker)
        assert getattr(new, name) is marker
    assert getattr(new, name) is original


def test_historical_configuration_pickle_class_still_resolves():
    from alphaapollo.integrations.hebe.config import EvidenceBinding

    assert (
        pickle.loads(b"calphaapollo.applications.optimization.config\nEvidenceBinding\n.")
        is EvidenceBinding
    )


@pytest.mark.parametrize(
    "entry",
    [
        "alphaapollo.integrations",
        "alphaapollo.integrations.hebe",
        "alphaapollo.integrations.diana",
        "alphaapollo.applications.optimization",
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


def test_legacy_optimization_module_keeps_cli_help():
    results = [
        subprocess.run(
            [sys.executable, "-I", "-m", f"alphaapollo.{owner}.main", "--help"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        for owner in ("applications.optimization", "integrations.hebe")
    ]
    for result in results:
        assert result.returncode == 0, result.stderr
    assert results[0].stdout == results[1].stdout
