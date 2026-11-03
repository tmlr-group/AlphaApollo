"""Compatibility and ownership checks for the external training provider."""

from __future__ import annotations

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
    from alphaapollo.common.generation import GenerationBackend

    assert runtime.require_runtime() is native_runtime
    assert native_runtime.GenerationBackend is GenerationBackend
