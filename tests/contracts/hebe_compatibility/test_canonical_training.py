"""Compatibility and ownership checks for the external training provider."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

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
def test_legacy_training_module_is_canonical_owner(suffix: str) -> None:
    legacy = import_module(f"alphaapollo.learning.{suffix}")
    owner = import_module(f"alphahebe.integrations.apollo.{suffix}")
    assert legacy is owner
    assert legacy.__name__.startswith("alphahebe.")


def test_adapter_package_keeps_legacy_children_as_aliases() -> None:
    from alphahebe.integrations.apollo.adapters.schemas import InferenceCaptureRecord

    from alphaapollo.learning import adapters

    assert adapters.InferenceCaptureRecord is InferenceCaptureRecord
    assert "alphaapollo/learning/adapters" in Path(adapters.__file__).as_posix()


def test_apollo_runtime_keeps_execution_ownership() -> None:
    from alphahebe.integrations.apollo import runtime

    from alphaapollo import native_runtime
    from alphaapollo.reasoning.agents.model import GenerationBackend

    assert runtime.require_runtime() is native_runtime
    assert native_runtime.GenerationBackend is GenerationBackend


def test_legacy_architecture_wildcard_preserves_registry_alias() -> None:
    owner = import_module("alphahebe.integrations.megatron.archs")
    owner_exports = list(owner.__all__)
    legacy = import_module("alphaapollo.learning.off_policy.pretrain.archs")
    namespace = {}

    exec("from alphaapollo.learning.off_policy.pretrain.archs import *", namespace)

    assert namespace["ARCH_REGISTRY"] is namespace["ARCHS"] is owner.ARCHS
    assert namespace["get_model_builder"] is owner.get_model_builder
    assert legacy.__all__ is not owner.__all__
    assert owner.__all__ == owner_exports


def test_canonical_import_order_does_not_bypass_legacy_entry_children(monkeypatch) -> None:
    import_module("alphahebe.integrations.megatron.archs")
    import_module("alphahebe.integrations.megatron.main_pretrain")
    legacy = import_module("alphaapollo.learning.off_policy.pretrain")
    for name in ("archs", "main_pretrain"):
        monkeypatch.delitem(legacy.__dict__, name, raising=False)
    namespace = {}

    exec("from alphaapollo.learning.off_policy.pretrain import archs, main_pretrain", namespace)

    assert namespace["archs"] is import_module(f"{legacy.__name__}.archs")
    assert namespace["main_pretrain"] is import_module(f"{legacy.__name__}.main_pretrain")
    assert namespace["archs"].ARCH_REGISTRY is namespace["archs"].ARCHS


def test_legacy_causal_model_exports_delegate_to_the_native_owner(monkeypatch) -> None:
    """Check lazy export routing without substituting a native model implementation."""
    owner = import_module("alphahebe.integrations.megatron.archs.causal_mlp")
    package = import_module("alphaapollo.learning.off_policy.pretrain.archs")
    leaf = import_module(f"{package.__name__}.causal_mlp")
    monkeypatch.delitem(package.__dict__, "causal_mlp", raising=False)
    model_types = ("CausalDepthwiseConv", "GLUMLP", "CausalMLPLayer", "CausalMLPModel")
    exported = SimpleNamespace(**{name: object() for name in model_types})
    requested = []

    def resolve(name):
        if name == "alphahebe.integrations.megatron.archs.causal_mlp_model":
            requested.append(name)
            return exported
        return import_module(name)

    monkeypatch.setattr(leaf, "import_module", resolve)
    namespace = {}
    exec("from alphaapollo.learning.off_policy.pretrain.archs import causal_mlp", namespace)
    assert namespace["causal_mlp"] is leaf
    assert leaf.CausalMLPArch is owner.CausalMLPArch
    exec("from alphaapollo.learning.off_policy.pretrain.archs.causal_mlp import *", namespace)
    for name in model_types:
        assert namespace[name] is getattr(exported, name)
        assert getattr(leaf, name) is getattr(exported, name)
    assert len(requested) == 2 * len(model_types)
