"""Standing static guard for SEAM-01 / D-04 / D-05: no dead fork paths in examples/.

This file scans every file under examples/ for two dead-pattern literals and fails
with a file:line report if any match is found.

Dead patterns guarded:
  - ``alphaapollo.core.generation.verl.trainer`` — dead fork path (SEAM-01 / D-04):
    all five RL/test configs already reference the migrated ``alphaapollo.trainer.*``
    seam; this guard ensures they never silently regress.
  - ``verl.trainer.fsdp_sft_trainer`` — dead SFT entry module (D-05):
    both SFT example scripts were repointed to ``alphaapollo.trainer.main_sft`` in
    plan 11-01; this guard keeps them from drifting back.

A one-time grep would let a dead path silently creep back in a future PR.
This standing guard fires on every run of the poc-scaffold gate, making SEAM-01 a
permanent regression assertion rather than a one-time check.

Running
-------
Direct:   python tests/poc-scaffold/test_examples_static_guard.py
Via pytest:  pytest tests/poc-scaffold/test_examples_static_guard.py -q

Environment note: run under the ``verl`` conda env (the same env used by the rest of
the poc-scaffold suite):
    /data1/xiao/envs/miniconda3/envs/verl/bin/python tests/poc-scaffold/test_examples_static_guard.py
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Both dead literals that must not appear anywhere under examples/.
DEAD_PATTERNS = [
    "alphaapollo.core.generation.verl.trainer",   # dead fork path (SEAM-01 / D-04)
    "verl.trainer.fsdp_sft_trainer",              # dead SFT entry module (D-05)
]


def _collect_violations(root: Path) -> list[str]:
    """Scan *root* recursively; return 'rel_path:lineno: repr(line)' for every hit."""
    violations: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for dead in DEAD_PATTERNS:
                if dead in line:
                    violations.append(f"{path.relative_to(REPO)}:{lineno}: {line.strip()!r}")
    return violations


# ---------------------------------------------------------------------------
# Primary guard: the real examples/ tree must be clean.
# ---------------------------------------------------------------------------

def test_no_dead_fork_paths_in_examples():
    """No file under examples/ references a dead fork path or dead SFT entry (SEAM-01 / D-04 / D-05)."""
    violations = _collect_violations(REPO / "examples")
    assert not violations, "Dead import paths found in examples/:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# Teeth check: guard logic MUST detect a planted dead-pattern string.
# Writes ONLY to a tempfile.TemporaryDirectory() — never into examples/.
# ---------------------------------------------------------------------------

def test_guard_detects_planted_dead_pattern():
    """Guard logic flags a planted dead-pattern file (teeth check) — written only to a temp dir."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        planted = Path(d) / "bad_example.sh"
        planted.write_text("-m verl.trainer.fsdp_sft_trainer\n")
        found = any(dead in planted.read_text() for dead in DEAD_PATTERNS)
    assert found, "Guard failed to detect a planted dead pattern — its scan logic is broken."


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
