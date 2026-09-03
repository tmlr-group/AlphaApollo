from __future__ import annotations

import sys

import pytest

from alphahebe.methods import (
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


def test_registry_keeps_optional_dependencies_lazy_and_refuses_tools() -> None:
    registry = OptimizerRegistry(builtin_optimizer_specs())
    optional_modules_before = {
        name for name in sys.modules if name == "textgrad" or name.startswith("skillopt")
    }

    with pytest.raises(ValueError, match="artifact kind"):
        registry.resolve("optimize_anything", artifact_kind="tool", media_type="text/plain")
    assert (
        registry.resolve(
            "optimize_anything", artifact_kind="prompt", media_type="text/plain"
        ).__name__
        == "optimize_anything"
    )
    optional_modules_after = {
        name for name in sys.modules if name == "textgrad" or name.startswith("skillopt")
    }
    assert optional_modules_after == optional_modules_before


def test_skillopt_declares_the_prompt_and_skill_artifacts_it_optimizes() -> None:
    specs = {spec.name: spec for spec in builtin_optimizer_specs()}

    assert specs["skillopt"].capabilities.artifact_kinds == frozenset({"prompt", "skill"})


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
