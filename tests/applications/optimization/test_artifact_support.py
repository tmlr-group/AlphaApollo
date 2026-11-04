from __future__ import annotations

import importlib.metadata
import importlib.util
from pathlib import Path

from alphaapollo.applications.optimization.adapters import AVAILABLE_ARTIFACT_ADAPTER_KINDS


def test_application_advertises_only_complete_artifact_adapters() -> None:
    assert AVAILABLE_ARTIFACT_ADAPTER_KINDS == frozenset({"prompt", "workflow"})
    assert importlib.util.find_spec("alphaapollo.applications.optimization.adapters.tool") is None


def test_apollo_does_not_bundle_or_own_the_hebe_namespace() -> None:
    root = Path(__file__).resolve().parents[3]
    assert not (root / "alphahebe").exists()
    spec = importlib.util.find_spec("alphahebe")
    assert spec is not None and spec.origin is not None
    assert not Path(spec.origin).resolve().is_relative_to(root)
    owners = set(importlib.metadata.packages_distributions().get("alphahebe", ()))
    assert owners == {"alphahebe"}
    assert all(
        not str(entry).startswith("alphahebe/")
        for entry in importlib.metadata.files("alphaapollo") or ()
    )
