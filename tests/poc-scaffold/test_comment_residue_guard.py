"""Standing static guard for #11 (maintainability): no dev/migration comment
residue in the AlphaApollo trainer + rollout + reward-manager source.

Plan 18-05 swept ~180 process markers ([MINE]/[PRIV]/[PUB]/D-0x/CODA-0x/R-0x/
T-xx/RESEARCH/Wave x/LOCKED/DEVIATION/oracle/VERBATIM/ref/AlphaApollo-v2-dev
paths) out of the 12 files listed in TARGET_FILES, rewording the load-bearing
technical notes into plain reader-facing comments. This guard fails if any of
those forbidden patterns reappear in those files, preventing future PRs from
silently reintroducing migration scaffolding.

Running
-------
Direct:      python tests/poc-scaffold/test_comment_residue_guard.py
Via pytest:  pytest tests/poc-scaffold/test_comment_residue_guard.py -q

Environment note: run under the ``verl`` conda env (the same env used by the
rest of the poc-scaffold suite):
    /data1/xiao/envs/miniconda3/envs/verl/bin/python tests/poc-scaffold/test_comment_residue_guard.py
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Target files swept by Plan 18-05 (#11 cleanup).
# ---------------------------------------------------------------------------

TARGET_FILES: list[Path] = [
    REPO / "alphaapollo" / "trainer" / "trainer.py",
    REPO / "alphaapollo" / "trainer" / "codapo.py",
    REPO / "alphaapollo" / "trainer" / "task_runner.py",
    REPO / "alphaapollo" / "trainer" / "metrics.py",
    REPO / "alphaapollo" / "trainer" / "baseline_capture.py",
    REPO / "alphaapollo" / "trainer" / "main_sft.py",
    REPO / "alphaapollo" / "trainer" / "main_generation.py",
    REPO / "alphaapollo" / "trainer" / "main_ppo.py",
    REPO / "alphaapollo" / "trainer" / "drift_check.py",
    REPO / "alphaapollo" / "trainer" / "algos.py",
    REPO / "alphaapollo" / "core" / "generation" / "multi_turn_rollout" / "rollout_loop.py",
    REPO / "alphaapollo" / "core" / "reward_manager" / "episode.py",
]

# ---------------------------------------------------------------------------
# Forbidden patterns (#11 marker inventory, Plan 18-05).
# ---------------------------------------------------------------------------

FORBIDDEN_SUBSTRINGS: list[str] = [
    "[MINE]",
    "[PRIV]",
    "[PUB]",
    "RESEARCH",
    "VERBATIM",
    "DEVIATION",
    "LOCKED",
    "ref/AlphaApollo-v2",
    "oracle",
]

# Numeric process-ID forms: D-0x, CODA-0x, R-0x, T-xx, Wave x.
FORBIDDEN_REGEX = re.compile(
    r"\bD-0[0-9]|\bCODA-0[0-9]|\bR-0[0-9]|\bT-[0-9]{2}|\bWave [0-9]"
)


# ---------------------------------------------------------------------------
# Shared collector (mirrors test_docs_static_guard.py's _collect_violations).
# ---------------------------------------------------------------------------

def _collect_violations(
    roots: list[Path],
    substrings: list[str],
    regex: re.Pattern | None = None,
) -> list[str]:
    """Scan *roots* for forbidden tokens; return 'rel_path:lineno: repr(line)' for each hit.

    Args:
        roots: List of Path objects. Each may be a file or a directory.
            - Files are scanned directly.
            - Directories are walked with Path.rglob("*").
        substrings: List of literal strings; a line is flagged if any member is ``in line``.
        regex: Optional compiled regex; a line is also flagged if ``regex.search(line)`` matches.

    Returns:
        List of violation strings, one per offending line. For paths inside the repo the
        label is relative to REPO; for paths outside (e.g. a temp dir during the teeth
        check) the absolute path is used instead.
    """
    violations: list[str] = []
    for root in roots:
        if root.is_file():
            candidates = [root]
        elif root.is_dir():
            candidates = list(root.rglob("*"))
        else:
            # Root does not exist — skip silently (guard reports nothing for missing paths).
            continue

        for path in candidates:
            if not path.is_file():
                continue
            try:
                text = path.read_text(errors="replace")
            except OSError:
                continue
            try:
                label = path.relative_to(REPO)
            except ValueError:
                label = path
            for lineno, line in enumerate(text.splitlines(), start=1):
                hit = any(sub in line for sub in substrings)
                if not hit and regex is not None:
                    hit = bool(regex.search(line))
                if hit:
                    violations.append(f"{label}:{lineno}: {line.strip()!r}")
    return violations


# ---------------------------------------------------------------------------
# Primary guard: the cleaned trainer/rollout/reward-manager sources must stay clean.
# ---------------------------------------------------------------------------

def test_no_comment_residue_in_trainer_sources():
    """No #11 dev/migration comment residue in the Plan 18-05 target files."""
    violations = _collect_violations(TARGET_FILES, FORBIDDEN_SUBSTRINGS, regex=FORBIDDEN_REGEX)
    assert not violations, (
        "Dev/migration comment residue found (#11 gate):\n" + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# Teeth check: guard logic MUST detect a planted marker AND must NOT
# false-positive on a benign comment. Writes ONLY to
# tempfile.TemporaryDirectory() — never into the real source tree.
# ---------------------------------------------------------------------------

def test_residue_guard_teeth():
    """Guard detects a planted marker comment and ignores a benign comment."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)

        planted = tmp / "bad_comment.py"
        planted.write_text("# [MINE] D-03 oracle VERBATIM\n")
        planted_hits = _collect_violations([planted], FORBIDDEN_SUBSTRINGS, regex=FORBIDDEN_REGEX)
        assert planted_hits, (
            "Guard failed to detect a planted '[MINE] D-03 oracle VERBATIM' comment."
        )

        benign = tmp / "good_comment.py"
        benign.write_text("# computes the advantage\n")
        benign_hits = _collect_violations([benign], FORBIDDEN_SUBSTRINGS, regex=FORBIDDEN_REGEX)
        assert not benign_hits, (
            "Guard false-positived on a benign comment ('# computes the advantage')."
        )


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
