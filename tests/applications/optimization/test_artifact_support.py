from __future__ import annotations

import importlib.util

from alphaapollo.applications.optimization.adapters import SUPPORTED_ARTIFACT_KINDS


def test_application_advertises_only_complete_artifact_adapters() -> None:
    assert SUPPORTED_ARTIFACT_KINDS == frozenset({"prompt", "workflow"})
    assert importlib.util.find_spec("alphaapollo.applications.optimization.adapters.tool") is None
