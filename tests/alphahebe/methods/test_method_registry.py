from __future__ import annotations

import sys

import pytest

from alphahebe.methods import (
    OptimizeAnythingRequest,
    OptimizerCapabilities,
    OptimizerRegistry,
    OptimizerSpec,
    builtin_optimizer_specs,
)


def test_capabilities_reject_before_optional_import(monkeypatch) -> None:
    registry = OptimizerRegistry(builtin_optimizer_specs())
    imported: list[str] = []

    monkeypatch.setattr(
        "alphahebe.methods.registry.import_module",
        lambda name: imported.append(name),
    )

    with pytest.raises(ValueError, match="artifact kind"):
        registry.resolve("textgrad", artifact_kind="workflow", media_type="text/plain")
    assert imported == []


def test_registry_keeps_optional_dependencies_lazy_and_refuses_unknown_frontends() -> None:
    registry = OptimizerRegistry(builtin_optimizer_specs())
    optional_modules_before = {
        name for name in sys.modules if name == "textgrad" or name.startswith("skillopt")
    }

    with pytest.raises(ValueError, match="unknown optimizer"):
        registry.resolve("optimize_anything", artifact_kind="prompt", media_type="text/plain")
    assert OptimizeAnythingRequest.__module__ == ("alphahebe.methods.frontends.optimize_anything")
    optional_modules_after = {
        name for name in sys.modules if name == "textgrad" or name.startswith("skillopt")
    }
    assert optional_modules_after == optional_modules_before


def test_skillopt_declares_only_the_supported_prompt_artifact() -> None:
    specs = {spec.name: spec for spec in builtin_optimizer_specs()}

    assert specs["skillopt"].capabilities.artifact_kinds == frozenset({"prompt"})


def test_aflow_declares_only_the_provider_neutral_workflow_contract() -> None:
    specs = {spec.name: spec for spec in builtin_optimizer_specs()}

    assert specs["aflow"].capabilities.artifact_kinds == frozenset({"workflow"})
    assert specs["aflow"].capabilities.media_types == frozenset({"application/json"})


def test_aflow_resolves_without_importing_an_upstream_checkout() -> None:
    registry = OptimizerRegistry(builtin_optimizer_specs())
    upstream_modules_before = {name for name in sys.modules if name.startswith("scripts")}

    resolved = registry.resolve(
        "aflow",
        artifact_kind="workflow",
        media_type="application/json",
    )

    assert resolved.__name__ == "AFlowWorkflowOptimizer"
    assert {name for name in sys.modules if name.startswith("scripts")} == upstream_modules_before


def test_skillopt_rejects_an_unimplemented_skill_artifact_pipeline() -> None:
    registry = OptimizerRegistry(builtin_optimizer_specs())

    with pytest.raises(ValueError, match="does not support artifact kind 'skill'"):
        registry.resolve("skillopt", artifact_kind="skill", media_type="text/plain")


@pytest.mark.parametrize("loader", [None, "module", "module:attribute:extra", " module:attr"])
def test_optimizer_spec_rejects_malformed_loader_before_import(loader: object) -> None:
    capabilities = OptimizerCapabilities(frozenset({"prompt"}), frozenset({"text/plain"}))
    error = TypeError if loader is None else ValueError
    with pytest.raises(error, match="loader"):
        OptimizerSpec("bad", loader, capabilities)  # type: ignore[arg-type]


def test_optimizer_spec_requires_typed_capabilities() -> None:
    with pytest.raises(TypeError, match="capabilities"):
        OptimizerSpec("bad", "module:attribute", object())  # type: ignore[arg-type]


def test_optimizer_capability_flags_must_be_booleans() -> None:
    with pytest.raises(TypeError, match="supports_multi_component"):
        OptimizerCapabilities(
            frozenset({"prompt"}),
            frozenset({"text/plain"}),
            supports_multi_component="yes",  # type: ignore[arg-type]
        )
