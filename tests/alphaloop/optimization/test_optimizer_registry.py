from __future__ import annotations

import sys

import pytest

from alphaloop.optimizers import OptimizerRegistry, builtin_optimizer_specs


def test_capabilities_reject_before_optional_import(monkeypatch) -> None:
    registry = OptimizerRegistry(builtin_optimizer_specs())
    imported: list[str] = []

    monkeypatch.setattr(
        "alphaloop.optimizers.registry.import_module",
        lambda name: imported.append(name),
    )

    with pytest.raises(ValueError, match="artifact kind"):
        registry.resolve("textgrad", artifact_kind="workflow", media_type="text/plain")
    assert imported == []


def test_registry_keeps_optional_dependencies_lazy() -> None:
    registry = OptimizerRegistry(builtin_optimizer_specs())
    optional_modules_before = {
        name for name in sys.modules if name == "textgrad" or name.startswith("skillopt")
    }

    assert (
        registry.resolve(
            "optimize_anything",
            artifact_kind="tool",
            media_type="text/plain",
        ).__name__
        == "optimize_anything"
    )
    optional_modules_after = {
        name for name in sys.modules if name == "textgrad" or name.startswith("skillopt")
    }
    assert optional_modules_after == optional_modules_before
