"""Standing static guard for DOCS-01 / DOCS-04 / D-09: no dead verl-0.3 SFT schema tokens
in docs/, README.md, or the SFT-specific examples surface.

This file gates all SIX D-09 forbidden tokens via a TWO-ROOT scan (checker Option 1):

  GLOBAL tokens — checked across docs/, README.md, examples/sft/. These strings have no
  valid non-SFT use in AlphaApollo documentation, so a global scan is safe:
    - ``verl.trainer.fsdp_sft_trainer``   (dead SFT entry module)
    - ``fsdp_sft_trainer``                (bare-module form; also covered by fully-qualified form above)
    - ``partial_pretrain``                (dead verl-0.3 SFT model key)
    - bare ``micro_batch_size`` NOT followed by ``_per_gpu``  (re.compile lookahead)

  SFT-SCOPED tokens — checked ONLY inside docs/algorithms/sft.md and examples/sft/. These
  tokens are VALID verl-0.9 RL data keys elsewhere (docs/configuration/rl_config.md,
  docs/configuration/generation.md, examples/test/*.sh), so a global gate would
  false-positive on those RL docs. Scoping the scan to the SFT-specific surface gates the
  dead dual-column schema exactly where it is forbidden, with zero RL-doc false positives:
    - ``prompt_key``
    - ``response_key``

Plans 13-01/02/03 swept the tree clean; this guard enforces that no future PR silently
reintroduces the dead 0.3 SFT schema.

Running
-------
Direct:   python tests/poc-scaffold/test_docs_static_guard.py
Via pytest:  pytest tests/poc-scaffold/test_docs_static_guard.py -q

Environment note: run under the ``verl`` conda env (the same env used by the rest of
the poc-scaffold suite):
    /data1/xiao/envs/miniconda3/envs/verl/bin/python tests/poc-scaffold/test_docs_static_guard.py
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# GLOBAL tokens — no valid non-SFT use; scanned across docs/, README.md, examples/sft/
# ---------------------------------------------------------------------------

GLOBAL_DEAD_SUBSTRINGS = [
    "verl.trainer.fsdp_sft_trainer",   # dead SFT entry module (fully-qualified)
    "fsdp_sft_trainer",                # dead SFT entry module (bare; also catches fq form above)
    "partial_pretrain",                # dead verl-0.3 SFT model key
]

# Bare micro_batch_size NOT followed by _per_gpu (negative lookahead).
BARE_MICRO_BATCH = re.compile(r"micro_batch_size(?!_per_gpu)")

# Scan roots for GLOBAL tokens.
GLOBAL_ROOTS = [
    REPO / "docs",
    REPO / "examples" / "sft",
]
# README.md is a single file, not a dir — collector handles both.
GLOBAL_SINGLE_FILES = [REPO / "README.md"]

# ---------------------------------------------------------------------------
# SFT-SCOPED tokens — valid in RL docs; only forbidden in the SFT surface
# ---------------------------------------------------------------------------

SFT_DEAD_SUBSTRINGS = [
    "prompt_key",
    "response_key",
]

# SFT-scoped scan roots.  sft.md is a single file; examples/sft is a dir.
SFT_ROOTS = [
    REPO / "docs" / "algorithms" / "sft.md",
    REPO / "examples" / "sft",
]


# ---------------------------------------------------------------------------
# Shared collector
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
        List of violation strings, one per offending line.  For paths inside the repo the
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
            # Use a repo-relative label when possible; fall back to absolute path.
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
# Primary guard: the real docs/README/examples-sft tree must be clean.
# ---------------------------------------------------------------------------

def test_no_dead_sft_schema_in_docs():
    """No dead verl-0.3 SFT schema found in docs/, README.md, or examples/sft/ (D-09 gate)."""
    global_violations = _collect_violations(
        GLOBAL_ROOTS + GLOBAL_SINGLE_FILES,
        GLOBAL_DEAD_SUBSTRINGS,
        regex=BARE_MICRO_BATCH,
    )
    sft_violations = _collect_violations(
        SFT_ROOTS,
        SFT_DEAD_SUBSTRINGS,
    )
    combined = global_violations + sft_violations
    assert not combined, (
        "Dead verl-0.3 SFT schema found (D-09 gate):\n" + "\n".join(combined)
    )


# ---------------------------------------------------------------------------
# Teeth check: guard logic MUST detect planted tokens AND must NOT false-positive
# on RL-doc-scope prompt_key.  Writes ONLY to tempfile.TemporaryDirectory() —
# never into docs/ or examples/.
# ---------------------------------------------------------------------------

def test_guard_detects_planted_dead_token():
    """Guard logic detects planted global tokens and SFT-scoped prompt_key; ignores RL-doc prompt_key."""
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)

        # ----------------------------------------------------------------
        # (a) GLOBAL fires — plant fsdp_sft_trainer + bare micro_batch_size.
        # ----------------------------------------------------------------
        global_dir = tmp / "global_planted"
        global_dir.mkdir()
        planted_global = global_dir / "bad_script.sh"
        planted_global.write_text(
            "-m verl.trainer.fsdp_sft_trainer\n"
            "data.micro_batch_size=4\n"
        )
        global_hits = _collect_violations(
            [global_dir],
            GLOBAL_DEAD_SUBSTRINGS,
            regex=BARE_MICRO_BATCH,
        )
        assert global_hits, (
            "Guard failed to detect planted fsdp_sft_trainer / micro_batch_size "
            "— global substring + regex branch is broken."
        )

        # Control: micro_batch_size_per_gpu must NOT trigger the regex.
        safe_file = global_dir / "safe_script.sh"
        safe_file.write_text("data.micro_batch_size_per_gpu=4\n")
        control_hits = _collect_violations(
            [safe_file],
            [],  # no substrings
            regex=BARE_MICRO_BATCH,
        )
        assert not control_hits, (
            "Guard falsely flagged micro_batch_size_per_gpu — negative lookahead is broken."
        )

        # ----------------------------------------------------------------
        # (b) SFT-scope FIRES on prompt_key — plant in a sft.md-like path.
        # ----------------------------------------------------------------
        sft_doc_dir = tmp / "docs" / "algorithms"
        sft_doc_dir.mkdir(parents=True)
        planted_sft = sft_doc_dir / "sft.md"
        planted_sft.write_text("data.prompt_key=question\n")

        sft_hits = _collect_violations([planted_sft], SFT_DEAD_SUBSTRINGS)
        assert sft_hits, (
            "Guard failed to detect prompt_key inside an SFT-scope path "
            "— SFT-scoped token scan is broken."
        )

        # ----------------------------------------------------------------
        # (c) RL-doc-scope does NOT fire on prompt_key — the SCOPE protects it.
        # Plant prompt_key in an RL-config path; confirm it is NOT flagged when
        # scanned via SFT_ROOTS (which do not include the RL path).
        # ----------------------------------------------------------------
        rl_doc_dir = tmp / "docs" / "configuration"
        rl_doc_dir.mkdir(parents=True)
        planted_rl = rl_doc_dir / "rl_config.md"
        planted_rl.write_text("  prompt_key: prompt\n")

        # Scanning the RL doc file directly with SFT_DEAD_SUBSTRINGS would
        # flag it — the token IS there.  The protection comes from the scope:
        # SFT_ROOTS does not include docs/configuration/.
        # Verify that the RL path is outside SFT_ROOTS scope.
        rl_hits_direct = _collect_violations([planted_rl], SFT_DEAD_SUBSTRINGS)
        assert rl_hits_direct, (
            "Sanity check: prompt_key should be detectable in the RL file when scanned directly."
        )

        # Now verify that scanning ONLY via the planted SFT_ROOTS equivalent
        # (the sft.md from step (b) above) does not include the RL path.
        # The SFT_ROOTS scope only covers sft.md + examples/sft.
        # Confirm that the RL doc path is NOT reached when we enumerate the SFT roots.
        sft_root_paths_seen = set()
        for root in [planted_sft]:  # mirrors SFT_ROOTS scope
            if root.is_file():
                sft_root_paths_seen.add(root)
            elif root.is_dir():
                sft_root_paths_seen.update(p for p in root.rglob("*") if p.is_file())

        assert planted_rl not in sft_root_paths_seen, (
            "RL-doc path is reachable from the SFT-scoped roots — scope leak."
        )


# ---------------------------------------------------------------------------
# Schema-drift guard (13-05): catch the five verl-0.9 factual-accuracy error
# classes discovered in Phase 13 gap-closure.
# ---------------------------------------------------------------------------

# Rule 1: verl.trainer.main_generation in docs/configuration/index.md (the table row we
# fixed).  Scoped to docs/configuration/index.md only — other doc files (generation.md,
# new-algorithm.md) reference the verl upstream concept and are intentionally out of scope
# for this guard.  Using a literal substring is safe: "alphaapollo.trainer.main_generation"
# does NOT contain the literal "verl.trainer.main_generation" (the prefix is "alphaapollo."
# not "verl."), so there are zero false positives on the corrected token.
SCHEMA_DRIFT_SCOPED_FILES: list[Path] = [
    REPO / "docs" / "configuration" / "index.md",
]
SCHEMA_DRIFT_SCOPED_SUBSTRINGS: list[str] = [
    "verl.trainer.main_generation",  # dead non-existent module reference in the entry-point table
]

# Rule 2: VLLM_ATTENTION_BACKEND=XFORMERS in docs/ (xFormers dropped in vLLM 0.12).
# Scoped to docs/ only — examples/ has a comment that mentions the literal as a historical
# note, which is harmless and out of scope.
# Rules 3-5: scanned across docs/ (no false positives confirmed before adding).
SCHEMA_DRIFT_DOCS_ROOTS: list[Path] = [
    REPO / "docs",
]
SCHEMA_DRIFT_DOCS_SUBSTRINGS: list[str] = [
    "VLLM_ATTENTION_BACKEND=XFORMERS",  # Rule 2: dead vLLM backend (dropped in vLLM 0.12)
    "model.strategy",                    # Rule 5a: model-scoped FSDP key (lives under engine: in verl-0.9)
    "model.fsdp_config",                 # Rule 5b: model-scoped FSDP key (does not exist in verl-0.9)
]

# Rule 3: bare warmup_steps_ratio NOT preceded by lr_ (negative lookbehind).
BARE_WARMUP_STEPS_RATIO = re.compile(r"(?<!lr_)warmup_steps_ratio")

# Rule 4: lr_scheduler as a key WITHOUT the _type suffix (negative lookahead).
LR_SCHEDULER_NO_TYPE = re.compile(r"lr_scheduler(?!_type)")


def test_no_verl09_schema_drift_in_docs():
    """No verl-0.9 schema-drift errors found in docs/ (D-09 gap-closure gate, 13-05).

    Checks five error classes introduced in Phase 13 gap-closure:
      1. dead verl.trainer.main_generation in docs/configuration/index.md
      2. VLLM_ATTENTION_BACKEND=XFORMERS in docs/ (dropped in vLLM 0.12)
      3. bare warmup_steps_ratio (must be lr_warmup_steps_ratio) in docs/
      4. lr_scheduler key without _type suffix in docs/
      5. model.strategy / model.fsdp_config in docs/ (these keys live under engine: in verl-0.9)
    """
    scoped_violations = _collect_violations(
        SCHEMA_DRIFT_SCOPED_FILES,
        SCHEMA_DRIFT_SCOPED_SUBSTRINGS,
    )
    docs_violations = _collect_violations(
        SCHEMA_DRIFT_DOCS_ROOTS,
        SCHEMA_DRIFT_DOCS_SUBSTRINGS,
        regex=BARE_WARMUP_STEPS_RATIO,
    )
    # Rule 4 scanned separately (regex only, no substring list)
    docs_lr_scheduler_violations = _collect_violations(
        SCHEMA_DRIFT_DOCS_ROOTS,
        [],
        regex=LR_SCHEDULER_NO_TYPE,
    )
    combined = scoped_violations + docs_violations + docs_lr_scheduler_violations
    assert not combined, (
        "verl-0.9 schema-drift found in docs/ (D-09 gap-closure gate):\n" + "\n".join(combined)
    )


def test_schema_drift_guard_teeth_and_controls():
    """Teeth: guard fires on planted forbidden tokens; controls confirm no false positives.

    Planted tokens ONLY in tempfile.TemporaryDirectory() — never in docs/ or examples/.
    """
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)

        # ------------------------------------------------------------------
        # Setup: create a fake docs/configuration/index.md in the temp dir.
        # ------------------------------------------------------------------
        cfg_dir = tmp / "docs" / "configuration"
        cfg_dir.mkdir(parents=True)
        planted_index = cfg_dir / "index.md"

        sft_dir = tmp / "docs" / "algorithms"
        sft_dir.mkdir(parents=True)
        planted_sft = sft_dir / "sft.md"

        # ==================================================================
        # TEETH: each forbidden token must trigger its rule.
        # ==================================================================

        # Rule 1: verl.trainer.main_generation in index.md
        planted_index.write_text("| `verl.trainer.main_generation` | `verl/trainer/config/generation.yaml` |\n")
        r1_hits = _collect_violations([planted_index], SCHEMA_DRIFT_SCOPED_SUBSTRINGS)
        assert r1_hits, "Rule 1 teeth failed: verl.trainer.main_generation not detected."

        # Rule 2: VLLM_ATTENTION_BACKEND=XFORMERS in a docs file
        planted_sft.write_text("export VLLM_ATTENTION_BACKEND=XFORMERS  # Attention backend\n")
        r2_hits = _collect_violations([tmp / "docs"], SCHEMA_DRIFT_DOCS_SUBSTRINGS)
        assert r2_hits, "Rule 2 teeth failed: VLLM_ATTENTION_BACKEND=XFORMERS not detected."

        # Rule 3: bare warmup_steps_ratio (no lr_ prefix) in a docs file
        planted_sft.write_text("  warmup_steps_ratio: 0.1\n")
        r3_hits = _collect_violations([tmp / "docs"], [], regex=BARE_WARMUP_STEPS_RATIO)
        assert r3_hits, "Rule 3 teeth failed: bare warmup_steps_ratio not detected."

        # Rule 4: lr_scheduler without _type in a docs file
        planted_sft.write_text("  lr_scheduler: cosine\n")
        r4_hits = _collect_violations([tmp / "docs"], [], regex=LR_SCHEDULER_NO_TYPE)
        assert r4_hits, "Rule 4 teeth failed: lr_scheduler (no _type) not detected."

        # Rule 5: model.fsdp_config in a docs file
        planted_sft.write_text("model.fsdp_config.cpu_offload=False\n")
        r5a_hits = _collect_violations([tmp / "docs"], SCHEMA_DRIFT_DOCS_SUBSTRINGS)
        assert r5a_hits, "Rule 5 teeth failed: model.fsdp_config not detected."

        # Rule 5b: model.strategy in a docs file
        planted_sft.write_text("model.strategy=fsdp2\n")
        r5b_hits = _collect_violations([tmp / "docs"], SCHEMA_DRIFT_DOCS_SUBSTRINGS)
        assert r5b_hits, "Rule 5b teeth failed: model.strategy not detected."

        # ==================================================================
        # CONTROLS: corrected tokens must NOT fire any rule.
        # ==================================================================

        # Control for Rule 1: alphaapollo.trainer.main_generation must NOT fire.
        planted_index.write_text("| `alphaapollo.trainer.main_generation` | — |\n")
        ctrl1_hits = _collect_violations([planted_index], SCHEMA_DRIFT_SCOPED_SUBSTRINGS)
        assert not ctrl1_hits, (
            "Rule 1 false positive: alphaapollo.trainer.main_generation triggered the guard."
        )

        # Control for Rule 2: FLASH_ATTN must NOT fire.
        planted_sft.write_text("export VLLM_ATTENTION_BACKEND=FLASH_ATTN  # Attention backend\n")
        ctrl2_hits = _collect_violations([tmp / "docs"], SCHEMA_DRIFT_DOCS_SUBSTRINGS)
        assert not ctrl2_hits, (
            "Rule 2 false positive: VLLM_ATTENTION_BACKEND=FLASH_ATTN triggered the guard."
        )

        # Control for Rule 3: lr_warmup_steps_ratio must NOT fire the bare regex.
        planted_sft.write_text("  lr_warmup_steps_ratio: 0.0\n")
        ctrl3_hits = _collect_violations([tmp / "docs"], [], regex=BARE_WARMUP_STEPS_RATIO)
        assert not ctrl3_hits, (
            "Rule 3 false positive: lr_warmup_steps_ratio triggered the bare-warmup guard."
        )

        # Control for Rule 4: lr_scheduler_type must NOT fire.
        planted_sft.write_text("  lr_scheduler_type: constant\n")
        ctrl4_hits = _collect_violations([tmp / "docs"], [], regex=LR_SCHEDULER_NO_TYPE)
        assert not ctrl4_hits, (
            "Rule 4 false positive: lr_scheduler_type triggered the lr_scheduler guard."
        )


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
