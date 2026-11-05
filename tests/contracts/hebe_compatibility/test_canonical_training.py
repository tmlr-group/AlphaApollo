"""Canonical training ownership without Apollo learning-module aliases."""

from __future__ import annotations

import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "suffix",
    [
        "rollout_contract",
        "adapters.schemas",
        "on_policy.metrics",
        "on_policy.environment_providers",
    ],
)
def test_training_modules_have_one_hebe_owner(suffix: str) -> None:
    name = f"alphahebe.integrations.apollo.{suffix}"
    owner = import_module(name)
    assert owner.__name__ == name
    assert "alphahebe/integrations/apollo/" in Path(owner.__file__).as_posix()
    assert f"alphaapollo.learning.{suffix}" not in sys.modules


def test_adapter_package_exports_the_canonical_record() -> None:
    from alphahebe.integrations.apollo import adapters
    from alphahebe.integrations.apollo.adapters.schemas import InferenceCaptureRecord

    assert adapters.InferenceCaptureRecord is InferenceCaptureRecord
    assert "alphahebe/integrations/apollo/adapters" in Path(adapters.__file__).as_posix()


def test_apollo_runtime_keeps_execution_ownership() -> None:
    from alphahebe.integrations.apollo import runtime

    from alphaapollo import native_runtime
    from alphaapollo.reasoning.agents.model import GenerationBackend

    assert runtime.require_runtime() is native_runtime
    assert native_runtime.GenerationBackend is GenerationBackend


def test_canonical_architecture_registry_builders_stay_cold() -> None:
    script = """
import importlib.abc
import sys
class RejectTrainingRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'megatron', 'torch', 'verl', 'ray'}:
            raise AssertionError('architecture registry loaded optional runtime: ' + fullname)
        if fullname.startswith('alphaapollo.learning'):
            raise AssertionError('removed training alias imported: ' + fullname)
sys.meta_path.insert(0, RejectTrainingRuntime())
from alphahebe.backends.megatron.archs import ARCHS, get_model_builder
from alphahebe.backends.megatron.archs.causal_mlp import CausalMLPArch
assert isinstance(get_model_builder('causal_mlp'), CausalMLPArch)
assert ARCHS.get_or_custom('causal_mlp').name == 'causal_mlp'
assert 'alphahebe.backends.megatron.archs.causal_mlp_model' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
