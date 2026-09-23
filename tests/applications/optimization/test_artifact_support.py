from __future__ import annotations

import importlib.util
from pathlib import Path

from alphaapollo.applications.optimization.adapters import AVAILABLE_ARTIFACT_ADAPTER_KINDS


def test_application_advertises_only_complete_artifact_adapters() -> None:
    assert AVAILABLE_ARTIFACT_ADAPTER_KINDS == frozenset({"prompt", "workflow"})
    assert importlib.util.find_spec("alphaapollo.applications.optimization.adapters.tool") is None


def test_alphahebe_and_alphaapollo_core_have_no_cross_imports() -> None:
    for source in Path("alphahebe").rglob("*.py"):
        assert "alphaapollo" not in source.read_text(encoding="utf-8"), source

    application = Path("alphaapollo/applications/optimization")
    for source in Path("alphaapollo").rglob("*.py"):
        if source.is_relative_to(application):
            continue
        text = source.read_text(encoding="utf-8")
        assert "from alphahebe" not in text and "import alphahebe" not in text, source
