"""Regression tests for offline-first biology fixture infrastructure."""
from __future__ import annotations

from pathlib import Path

from alphaapollo.core.tools.bio import (
    BIO_FIXTURE_ROOT,
    StdlibBioTransport,
    load_bio_fixture,
    resolve_bio_fixture,
)


def test_resolve_bio_fixture_uses_local_bio_fixture_root() -> None:
    path = resolve_bio_fixture("pubmed_egfr_resistance.json")

    assert path == BIO_FIXTURE_ROOT / "pubmed_egfr_resistance.json"
    assert "alphaapollo/research/tests/fixtures/bio" in path.as_posix()


def test_load_bio_fixture_preserves_metadata_keys() -> None:
    payload = load_bio_fixture("pubmed_egfr_resistance.json")

    assert payload["fixture_version"] == "2026-06-05"
    assert payload["provider"] == "pubmed"
    assert payload["query"] == "EGFR resistance"
    assert isinstance(payload["records"], list)


def test_absolute_fixture_paths_pass_through() -> None:
    absolute = Path(BIO_FIXTURE_ROOT / "empty_result.json").resolve()

    assert resolve_bio_fixture(absolute) == absolute
    assert load_bio_fixture(absolute)["records"] == []


def test_stdlib_bio_transport_is_importable_without_default_fixture_use() -> None:
    transport = StdlibBioTransport(timeout=1.0)

    assert transport.timeout == 1.0
