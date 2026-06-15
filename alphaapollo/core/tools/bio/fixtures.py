"""Deterministic local fixture loading for offline biology tool tests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

__all__ = ["BIO_FIXTURE_ROOT", "load_bio_fixture", "resolve_bio_fixture"]

BIO_FIXTURE_ROOT = Path(__file__).resolve().parents[3] / "research" / "tests" / "fixtures" / "bio"


def resolve_bio_fixture(fixture: str | Path) -> Path:
    """Resolve a relative fixture name under the local biology fixture root."""

    fixture_path = Path(fixture)
    path = fixture_path if fixture_path.is_absolute() else BIO_FIXTURE_ROOT / fixture_path
    if not path.exists():
        raise FileNotFoundError(f"Biology fixture not found: {path}")
    return path


def load_bio_fixture(fixture: str | Path) -> Mapping[str, Any]:
    """Load a UTF-8 JSON object fixture from the deterministic local root."""

    path = resolve_bio_fixture(fixture)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Biology fixture must be a JSON object")
    return payload
