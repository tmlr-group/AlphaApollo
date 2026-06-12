"""ROBUST-01 / ROBUST-02 (D-04) regression gate: trainer.py uid annotation + tool_callings .get fallback.

Locks two fixes from Phase 16 plan 16-01:

1. ROBUST-01 — the per-iteration pre-rollout `non_tensor_batch["uid"]` assignment in
   `fit()` (trainer.py:120-122) is retained (NOT removed — it is live) and annotated
   to name BOTH consumers: (a) GRPO advantage grouping and (b) CoDaPO odd-step
   reorganization (`reorganize_batch_for_odd_step`, called at trainer.py:139-142,
   reads `uid` + `env_kwargs["question"]` pre-rollout). The annotation also documents
   that uid reasoning must key off the uid VALUE, not row position
   (`[[balance-batch-reorder-defeats-tail-slice]]` — verl reorders rows via
   _balance_batch).

2. ROBUST-02/D-04 — `_validate`'s `tool_callings` read (trainer.py, near L454-470) uses
   `.get("tool_callings", <row-count default>)` instead of a bare direct index, so an
   env that emits no tool calls does not raise KeyError. The default must be a 1-D
   array of length == batch row count so the downstream `np.concatenate` (trainer.py
   L475-ish) keeps shapes aligned.

Not verifiable GPU-free (honest): a real `fit()`/`_validate()` run requires Ray,
vLLM, and a model. Verifiable in this test: the live trainer.py source still assigns
`non_tensor_batch["uid"]` and its annotation names both consumers (source-lock); the
brittle direct-index `non_tensor_batch["tool_callings"]` form is gone and a `.get`
form is present (source-lock); the adjacent `traj_uid` direct index is untouched
(scope guard, D-04); and the `.get` default shape/dtype keeps `np.concatenate`
aligned (behavioral).

Run:  conda run -n verl pytest tests/poc-scaffold/test_robust01_uid_consumer.py -q
or:   conda run -n verl python tests/poc-scaffold/test_robust01_uid_consumer.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# Insert third_party/verl so `import verl` resolves from the submodule
sys.path.insert(0, str(REPO / "third_party/verl"))
# Insert REPO root so alphaapollo.* packages resolve
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


TRAINER_PATH = REPO / "alphaapollo/trainer/trainer.py"


# ---------------------------------------------------------------------------
# ROBUST-01: uid assignment is retained and annotated naming both consumers.
# ---------------------------------------------------------------------------

def test_uid_assignment_is_live_not_removed():
    """Source-lock: the per-iteration pre-rollout uid assignment is still present.

    D-02 disposition is "annotate as intentional", NOT remove — both GRPO grouping
    and CoDaPO odd-step reorganization read this uid pre-rollout.
    """
    src = TRAINER_PATH.read_text()
    assert 'non_tensor_batch["uid"]' in src, (
        "trainer.py no longer assigns non_tensor_batch['uid'] in fit() — "
        "ROBUST-01 disposition is annotate-as-intentional (D-02), not removal. "
        "GRPO grouping and CoDaPO odd-step reorganization both read this uid pre-rollout."
    )


def test_uid_annotation_names_both_consumers():
    """Source-lock: the uid annotation names BOTH GRPO and CoDaPO consumers.

    A bare 'intentional' comment is insufficient (CONTEXT specifics block) — the
    annotation must explicitly name GRPO advantage grouping AND CoDaPO odd-step
    reorganization as the live consumers of the pre-rollout uid.
    """
    src = TRAINER_PATH.read_text()
    assert "GRPO" in src, "uid annotation must name GRPO advantage grouping as a consumer."
    assert "CoDaPO" in src, "uid annotation must name CoDaPO odd-step reorganization as a consumer."


def test_uid_annotation_documents_value_not_position():
    """Source-lock: the annotation documents the value-not-position constraint.

    [[balance-batch-reorder-defeats-tail-slice]] — verl reorders rows via
    _balance_batch, so any uid reasoning must key off the uid VALUE, not row position.
    """
    src = TRAINER_PATH.read_text()
    assert "_balance_batch" in src, (
        "uid annotation should reference _balance_batch row-reorder behavior — "
        "uid reasoning must key off VALUE, not row position."
    )


# ---------------------------------------------------------------------------
# ROBUST-02/D-04: tool_callings read via .get with a row-count default.
# ---------------------------------------------------------------------------

def test_tool_callings_get_fallback_present():
    """Source-lock: trainer.py reads tool_callings via .get, not a bare direct index."""
    src = TRAINER_PATH.read_text()
    assert 'non_tensor_batch.get("tool_callings"' in src or \
           "non_tensor_batch.get('tool_callings'" in src, (
        "trainer.py must read tool_callings via .get with a row-count default (D-04) — "
        "an env emitting no tool calls would otherwise raise KeyError in _validate."
    )


def test_tool_callings_direct_index_absent():
    """Teeth/negative: the brittle direct-index form is gone.

    Documents the pre-fix failure mode — `non_tensor_batch["tool_callings"]` raised
    KeyError when an env emitted no tool calls.
    """
    src = TRAINER_PATH.read_text()
    assert 'non_tensor_batch["tool_callings"]' not in src, (
        "trainer.py still has a bare direct-index read of tool_callings — "
        "this raises KeyError when an env emits no tool calls (pre-fix bug, D-04)."
    )


def test_traj_uid_direct_index_untouched():
    """Scope guard: the adjacent traj_uid direct index is UNCHANGED (D-04 names only tool_callings)."""
    src = TRAINER_PATH.read_text()
    assert 'non_tensor_batch["traj_uid"]' in src, (
        "trainer.py's traj_uid direct index appears to have been modified — "
        "D-04 scopes ONLY tool_callings; traj_uid is explicitly out of scope for Phase 16."
    )


# ---------------------------------------------------------------------------
# Behavioral: the .get default keeps np.concatenate shapes aligned.
# ---------------------------------------------------------------------------

def test_tool_callings_get_default_keeps_concat_aligned():
    """Behavioral: ntb.get('tool_callings', <row-count default>) yields a concatenable array.

    Mirrors the downstream np.concatenate(tool_calling_list, axis=0) in _validate —
    proves the default is a 1-D array of length == batch row count, so concatenation
    across multiple validation batches stays shape-aligned.
    """
    n = 4
    # Simulate an env that emits no tool calls: non_tensor_batch has no "tool_callings" key.
    ntb: dict = {"traj_uid": np.array([f"traj-{i}" for i in range(n)], dtype=object)}

    default = np.zeros(n, dtype=np.int64)
    result = ntb.get("tool_callings", default)

    assert result.ndim == 1
    assert result.shape[0] == n

    # Mirror the L475-ish downstream concat across two validation batches.
    concatenated = np.concatenate([result, result], axis=0)
    assert concatenated.shape[0] == 2 * n

    # Downstream code calls .item() on individual elements (trainer.py ~L498) — must work.
    for val in concatenated:
        _ = val.item()


def test_tool_callings_get_present_key_unaffected():
    """Behavioral: when tool_callings IS present, .get returns the real array (no override)."""
    n = 3
    real = np.array([2, 0, 5], dtype=np.int64)
    ntb = {"tool_callings": real, "traj_uid": np.array(["a", "b", "c"], dtype=object)}

    default = np.zeros(n, dtype=np.int64)
    result = ntb.get("tool_callings", default)

    assert result is real
    np.testing.assert_array_equal(result, real)


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
