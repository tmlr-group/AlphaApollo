"""JSON-Schema drift guard — SCHEMA-02 + XCUT-03 (contract-freeze mechanism).

The committed ``alphaapollo/schema/json/*.json`` snapshots ARE the frozen §3 bus
baseline (D-05). These tests re-derive every schema in-memory from the live models
and diff against the committed files, so ANY §3 field change fails until the
snapshots are regenerated via the explicit command, after explicit review (D-06).

Covers:
  (a) test_json_schema_no_drift: every live stem has a committed file that equals it;
      on mismatch the failure message names ``python -m alphaapollo.schema.export --write``.
  (b) test_no_orphan_snapshots: every committed *.json maps to a live model (no orphans).
  (c) test_drift_detected_on_synthetic_mismatch: a transient edit to a committed
      snapshot makes the diff fail (the guard has teeth) — edit is reverted in-test.
  (d) test_failure_message_names_regen_command: the regen command string is surfaced.

No GPU required. All assertions are CPU-only / pure-Python.

Run:  pytest tests/schema/test_json_schema_drift.py -q -p no:cacheprovider
"""

from __future__ import annotations

import json

import pytest

from alphaapollo.schema.export import REGEN_COMMAND, SCHEMA_DIR, export_schemas

_REGEN_HINT = f"{REGEN_COMMAND}  (after explicit review)"


def test_json_schema_no_drift() -> None:
    """Re-exported schemas must equal the committed snapshots (XCUT-03 / SCHEMA-02)."""
    live = export_schemas(write=False)
    assert live, "export_schemas returned no schemas"
    for stem, live_schema in live.items():
        committed_path = SCHEMA_DIR / f"{stem}.json"
        assert committed_path.exists(), (
            f"Missing committed schema for {stem!r}: {committed_path}. "
            f"Regenerate snapshots: {_REGEN_HINT}"
        )
        committed = json.loads(committed_path.read_text())
        assert live_schema == committed, (
            f"Schema drift detected for {stem!r}: the live model no longer matches the "
            f"committed snapshot. If this change to the frozen §3 contract is intended, "
            f"regenerate: {_REGEN_HINT}"
        )


def test_no_orphan_snapshots() -> None:
    """Every committed *.json must map to a live model — no orphan snapshots."""
    live_stems = set(export_schemas(write=False).keys())
    for committed in SCHEMA_DIR.glob("*.json"):
        assert committed.stem in live_stems, (
            f"Orphan snapshot with no live model: {committed.name}. "
            f"Remove it or regenerate: {_REGEN_HINT}"
        )


def test_drift_detected_on_synthetic_mismatch() -> None:
    """The guard has teeth: a tampered committed snapshot makes the diff fail (T-02-01)."""
    live = export_schemas(write=False)
    stem = "solution_package"
    assert stem in live, f"expected {stem!r} in live schemas"
    target = SCHEMA_DIR / f"{stem}.json"
    original = target.read_text()
    try:
        tampered = json.loads(original)
        tampered["__injected_drift__"] = True
        target.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")
        with pytest.raises(AssertionError, match="Schema drift detected"):
            test_json_schema_no_drift()
    finally:
        target.write_text(original)
    # Sanity: after revert the guard passes again.
    test_json_schema_no_drift()


def test_failure_message_names_regen_command() -> None:
    """The regen command literal is surfaced for operators (D-06)."""
    assert REGEN_COMMAND == "python -m alphaapollo.schema.export --write"
    assert "python -m alphaapollo.schema.export --write" in _REGEN_HINT
    assert "after explicit review" in _REGEN_HINT


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
