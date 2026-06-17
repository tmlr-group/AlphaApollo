"""JSON-Schema drift guard — SCHEMA-02 + XCUT-03 (contract-freeze mechanism).

The committed ``alphaapollo/schema/json/*.json`` snapshots ARE the frozen §3 bus
baseline (D-05). These tests re-derive every schema in-memory from the live models
and diff against the committed files, so ANY §3 field change fails until the
snapshots are regenerated via the explicit command, after explicit review (D-06).

Covers:
  (a) test_json_schema_no_drift: every live stem has a committed file that equals it;
      on mismatch the failure message names ``python -m alphaapollo.schema.export --write``.
  (b) test_no_orphan_snapshots: every committed *.json maps to a live model (no orphans).
  (c) test_drift_detected_on_synthetic_mismatch: an in-memory tampered snapshot
      exercises the real drift-guard comparison path via a temp directory —
      NEVER writes to a committed file on disk (WR-05 fix).
  (d) test_failure_message_names_regen_command: the regen command string is surfaced.

No GPU required. All assertions are CPU-only / pure-Python.

Run:  pytest tests/schema/test_json_schema_drift.py -q -p no:cacheprovider
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from alphaapollo.schema.export import REGEN_COMMAND, SCHEMA_DIR, export_schemas

_REGEN_HINT = f"{REGEN_COMMAND}  (after explicit review)"


# ---------------------------------------------------------------------------
# Core drift-comparison helper (shared by both the real check and the
# synthetic-mismatch test so the latter exercises the exact same code path).
# ---------------------------------------------------------------------------
def _check_drift(live: dict[str, dict], committed_dir: Path) -> None:
    """Compare *live* schemas against the JSON files in *committed_dir*.

    Raises ``AssertionError`` with "Schema drift detected" on mismatch (the
    canonical failure message the regen command instructions reference).
    """
    for stem, live_schema in live.items():
        committed_path = committed_dir / f"{stem}.json"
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


# ---------------------------------------------------------------------------
# (a) No-drift check
# ---------------------------------------------------------------------------
def test_json_schema_no_drift() -> None:
    """Re-exported schemas must equal the committed snapshots (XCUT-03 / SCHEMA-02)."""
    live = export_schemas(write=False)
    assert live, "export_schemas returned no schemas"
    _check_drift(live, SCHEMA_DIR)


# ---------------------------------------------------------------------------
# (b) No orphan snapshots
# ---------------------------------------------------------------------------
def test_no_orphan_snapshots() -> None:
    """Every committed *.json must map to a live model — no orphan snapshots."""
    live_stems = set(export_schemas(write=False).keys())
    for committed in SCHEMA_DIR.glob("*.json"):
        assert committed.stem in live_stems, (
            f"Orphan snapshot with no live model: {committed.name}. "
            f"Remove it or regenerate: {_REGEN_HINT}"
        )


# ---------------------------------------------------------------------------
# (c) Synthetic mismatch — the "guard has teeth" test (WR-05 fix)
# ---------------------------------------------------------------------------
def test_drift_detected_on_synthetic_mismatch() -> None:
    """The guard has teeth: a tampered snapshot is detected as drift (WR-05 fix).

    Uses ONLY a temp directory for the tampered data — never writes to a
    committed snapshot file on disk, so a SIGKILL / OOM / CI timeout cannot
    corrupt the repository.  The previous version wrote
    ``"__injected_drift__": true`` directly into
    ``alphaapollo/schema/json/solution_package.json`` and relied on a
    ``finally`` block to restore it; a kill between the write and the restore
    would leave the repo permanently corrupted (threat T-02-01).

    This test exercises the **exact same** ``_check_drift`` code path that
    ``test_json_schema_no_drift`` uses, by pointing it at a temporary directory
    that contains the tampered snapshot alongside clean copies of the others.
    """
    live = export_schemas(write=False)
    stem = "solution_package"
    assert stem in live, f"expected {stem!r} in live schemas"

    # Read the committed snapshot into memory (NEVER modify it on disk).
    committed_path = SCHEMA_DIR / f"{stem}.json"
    assert committed_path.exists()
    committed = json.loads(committed_path.read_text())

    # Tamper the in-memory copy — this simulates what would happen if someone
    # hand-edited (or a bug corrupted) the committed file on disk.
    tampered = dict(committed)
    tampered["__injected_drift__"] = True

    # Build a temp directory mirroring the real SCHEMA_DIR but with the
    # tampered file injected, then run the REAL drift-check helper against it.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for p in SCHEMA_DIR.glob("*.json"):
            if p.stem == stem:
                tmp.joinpath(p.name).write_text(
                    json.dumps(tampered, indent=2, sort_keys=True) + "\n"
                )
            else:
                tmp.joinpath(p.name).write_text(p.read_text())

        with pytest.raises(AssertionError, match="Schema drift detected"):
            _check_drift(live, tmp)

    # Verify the committed file on disk was NEVER touched.
    committed_on_disk = json.loads(committed_path.read_text())
    assert "__injected_drift__" not in committed_on_disk, (
        "Committed snapshot was modified on disk — this must never happen (WR-05)."
    )

    # Sanity: drift guard still passes against the real committed files.
    test_json_schema_no_drift()


# ---------------------------------------------------------------------------
# (d) Regen command surfaced in failure message
# ---------------------------------------------------------------------------
def test_failure_message_names_regen_command() -> None:
    """The regen command literal is surfaced for operators (D-06)."""
    assert REGEN_COMMAND == "python -m alphaapollo.schema.export --write"
    assert "python -m alphaapollo.schema.export --write" in _REGEN_HINT
    assert "after explicit review" in _REGEN_HINT


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
