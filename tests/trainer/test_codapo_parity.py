# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CoDaPO numeric parity gate — D-01 (advantage/weights allclose vs v2 oracle).

Covers:
  (a) test_codapo_advantage_parity: advantages match the v2 oracle element-wise
      (torch.allclose atol=1e-5) on a fixed synthetic batch.
  (b) test_codapo_weights_parity: per-question weights (read back from
      batch["codapo_weights"] after the v3 call) match the oracle's 3rd return
      element element-wise (torch.allclose atol=1e-5).
  (c) test_codapo_weights_sideband: calling compute_codapo_advantage_v3 with
      batch={"old_log_probs": ...} mutates that same dict to contain key
      "codapo_weights" (R-02 dict-reference write).
  (d) test_codapo_registered: importing
      alphaapollo.learning.on_policy.algorithms.codapo registers "codapo" in
      ADV_ESTIMATOR_REGISTRY; get_adv_estimator_fn("codapo") returns the registered fn.
  (e) test_codapo_topk_parity: top_k_codapo_questions returns the same top_uids
      set as inlining v2's exact selection snippet (D-02 selection-set parity,
      including a tie case to lock >= + dict-insertion-order semantics).
  (f) test_codapo_config_validation: validate_codapo_config raises ValueError on
      out-of-range percentile/repeat_count and emits the [CoDaPO][WARNING] sanity
      message on (percentile, repeat_count) deviation from 1/(1-percentile).
  (g) test_cfg_job_codapo: subprocess --cfg job with the codapo config resolves
      with no ConfigKeyError now that "codapo" is registered (CODA-04 e2e).

The v2 oracle (`compute_codapo_advantage`) lives under `ref/AlphaApollo-v2-dev/`,
a directory name with a hyphen — not importable as a dotted package path. It is
loaded by file path via importlib.util.spec_from_file_location.

No GPU required. All assertions are CPU-only tensor math (subprocess test (g)
spawns a config-resolution-only process — no model load, no GPU).

Run:  python -m pytest tests/trainer/test_codapo_parity.py -x
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]  # tests/trainer -> repo root
sys.path.insert(0, str(REPO / "third_party/verl"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from verl import DataProto  # noqa: E402 — after sys.path setup

CODAPO_CONFIG_PATH = REPO / "alphaapollo" / "learning" / "on_policy" / "configs" / "ppo_trainer_informal_math_codapo.yaml"

_ORACLE_PATH = (
    REPO
    / "ref"
    / "AlphaApollo-v2-dev"
    / "alphaapollo"
    / "core"
    / "generation"
    / "verl"
    / "trainer"
    / "ppo"
    / "core_algos.py"
)


def _oracle_skip_reason(path: Path) -> str | None:
    """Skip reason if the v2 oracle file is absent, else None.

    X1 gate semantics: a missing `ref/AlphaApollo-v2-dev/` fixture must SKIP the
    parity checks (graceful, actionable) rather than hard-error with a bare
    FileNotFoundError — and the skip must read 'NOT verified' so a skipped parity
    is never mistaken for a green/verified parity (no silent false-green).
    """
    if not path.exists():
        return (
            f"v2 oracle not found at {path} — CoDaPO parity NOT verified. "
            "See tests/trainer/README.md to provision ref/AlphaApollo-v2-dev/."
        )
    return None


requires_oracle = pytest.mark.skipif(
    _oracle_skip_reason(_ORACLE_PATH) is not None,
    reason=_oracle_skip_reason(_ORACLE_PATH) or "",
)


def test_missing_oracle_skips_not_errors(tmp_path):
    """X1 regression: an absent oracle path yields a skip reason (graceful skip),
    a present path yields None (parity runs). Guards both against a hard
    FileNotFoundError and against a silent false-green when ref/ is missing."""
    assert _oracle_skip_reason(tmp_path / "nope.py") is not None
    present = tmp_path / "core_algos.py"
    present.write_text("# present\n")
    assert _oracle_skip_reason(present) is None


def _load_oracle():
    """Load the v2 oracle module by file path (dir name has a hyphen — not dotted-importable)."""
    spec = importlib.util.spec_from_file_location("_v2_oracle_core_algos", _ORACLE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_codapo_advantage


def _make_synthetic_batch():
    """Fixed synthetic batch: seed 42, bs=16, seq_len=64, 4 groups of 4."""
    torch.manual_seed(42)
    bs, seq_len = 16, 64
    token_level_rewards = torch.zeros(bs, seq_len)
    token_level_rewards[:, -1] = torch.randint(0, 2, (bs,)).float()
    response_mask = torch.ones(bs, seq_len, dtype=torch.float32)
    old_log_probs = torch.randn(bs, seq_len) * 0.1
    index = [f"q{i // 4}" for i in range(bs)]
    return token_level_rewards, response_mask, old_log_probs, index


# ----------------------------------------------------------------------------- (a)
@requires_oracle
def test_codapo_advantage_parity():
    """(a) advantages match the v2 oracle element-wise (torch.allclose atol=1e-5)."""
    token_level_rewards, response_mask, old_log_probs, index = _make_synthetic_batch()

    oracle = _load_oracle()
    adv_v2, _ret_v2, _w_v2 = oracle(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        log_probs=old_log_probs.clone(),
        index=index,
        weight_offset=0.1,
    )

    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import compute_codapo_advantage_v3

    batch_dict = {"old_log_probs": old_log_probs.clone()}
    adv_v3, _ret_v3 = compute_codapo_advantage_v3(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        index=index,
        batch=batch_dict,
        weight_offset=0.1,
    )

    assert torch.allclose(adv_v3, adv_v2, atol=1e-5), (
        f"advantages mismatch: max_diff={(adv_v3 - adv_v2).abs().max()}"
    )


# ----------------------------------------------------------------------------- (b)
@requires_oracle
def test_codapo_weights_parity():
    """(b) per-question weights (batch["codapo_weights"]) match oracle's 3rd return elem."""
    token_level_rewards, response_mask, old_log_probs, index = _make_synthetic_batch()

    oracle = _load_oracle()
    _adv_v2, _ret_v2, w_v2 = oracle(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        log_probs=old_log_probs.clone(),
        index=index,
        weight_offset=0.1,
    )

    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import compute_codapo_advantage_v3

    batch_dict = {"old_log_probs": old_log_probs.clone()}
    _adv_v3, _ret_v3 = compute_codapo_advantage_v3(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        index=index,
        batch=batch_dict,
        weight_offset=0.1,
    )
    w_v3 = batch_dict["codapo_weights"]

    assert torch.allclose(w_v3, w_v2, atol=1e-5), (
        f"weights mismatch: max_diff={(w_v3 - w_v2).abs().max()}"
    )


# ----------------------------------------------------------------------------- (c)
def test_codapo_weights_sideband():
    """(c) compute_codapo_advantage_v3 mutates batch dict in place to add 'codapo_weights' (R-02)."""
    token_level_rewards, response_mask, old_log_probs, index = _make_synthetic_batch()

    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import compute_codapo_advantage_v3

    batch_dict = {"old_log_probs": old_log_probs.clone()}
    assert "codapo_weights" not in batch_dict

    compute_codapo_advantage_v3(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        index=index,
        batch=batch_dict,
        weight_offset=0.1,
    )

    assert "codapo_weights" in batch_dict, "compute_codapo_advantage_v3 must write batch['codapo_weights'] by reference"
    assert isinstance(batch_dict["codapo_weights"], torch.Tensor)
    assert batch_dict["codapo_weights"].shape[0] == token_level_rewards.shape[0]


# ----------------------------------------------------------------------------- (d)
def test_codapo_registered():
    """(d) importing the codapo package registers 'codapo' in ADV_ESTIMATOR_REGISTRY."""
    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from verl.trainer.ppo.core_algos import ADV_ESTIMATOR_REGISTRY, get_adv_estimator_fn
    from alphaapollo.learning.on_policy.algorithms.codapo import compute_codapo_advantage_v3

    assert "codapo" in ADV_ESTIMATOR_REGISTRY
    assert get_adv_estimator_fn("codapo") is compute_codapo_advantage_v3


# ----------------------------------------------------------------------------- (e)
def _v2_top_uids_inline(weights, index, percentile):
    """Inline the EXACT v2 selection snippet (ray_trainer.py:1361-1374) — the
    independent ground-truth oracle for D-02 (does not call the implementation
    under test, so it is a true parity check, not a tautology)."""
    uid2weights = defaultdict(list)
    for entity_idx in range(len(weights)):
        uid2weights[index[entity_idx]].append(weights[entity_idx].item())

    uid2avg_weight = {}
    for uid, weights_list in uid2weights.items():
        weights_tensor = torch.tensor(weights_list)
        assert torch.allclose(weights_tensor, weights_tensor[0])
        uid2avg_weight[uid] = weights_list[0]

    question_weights = torch.tensor(list(uid2avg_weight.values()))
    weight_threshold = torch.quantile(question_weights, percentile).item()
    top_uids = [uid for uid, w in uid2avg_weight.items() if w >= weight_threshold]
    return top_uids


def _make_topk_synthetic_inputs():
    """8 groups of 2 (bsz=16); group avg weights chosen so percentile=0.75 threshold
    lands exactly ON two groups' weights — forcing the >= tie-inclusion path and
    locking dict-insertion-order parity (q0..q7 in increasing-weight order, with
    q5 and q6 tied at the threshold value)."""
    index = []
    weights_list = []
    # group avg weights, in uid-insertion order q0..q7 (group invariant: both
    # entities in a group share the same weight value, mirroring the oracle's
    # `assert torch.allclose(weights_tensor, weights_tensor[0])`).
    group_weights = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.60, 0.90]
    for g, w in enumerate(group_weights):
        uid = f"q{g}"
        for _ in range(2):
            index.append(uid)
            weights_list.append(w)
    weights = torch.tensor(weights_list, dtype=torch.float32)
    return weights, index


def test_codapo_topk_parity():
    """(e) top_k_codapo_questions selects the same top_uids set (frozenset) as
    inlining v2's exact selection snippet, including a tie case at the
    quantile threshold (>= inclusion + dict-insertion-order parity, D-02)."""
    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import top_k_codapo_questions

    weights, index = _make_topk_synthetic_inputs()
    percentile = 0.75

    expected = _v2_top_uids_inline(weights.clone(), index, percentile)
    actual = top_k_codapo_questions(weights.clone(), index, percentile)

    assert frozenset(actual) == frozenset(expected), (
        f"top_uids set mismatch: expected={expected}, actual={actual}"
    )
    # Tie case: q5 and q6 share the threshold weight (0.60) — both must be
    # included (>= rule, not strict >).
    assert "q5" in actual and "q6" in actual, (
        f"tie case: both q5 and q6 (weight==threshold) must be included via >=, got {actual}"
    )
    # dict-insertion-order parity: actual must equal expected as an ORDERED
    # sequence too (not just as a set) — locks iteration-order semantics.
    assert actual == expected, f"insertion-order mismatch: expected={expected}, actual={actual}"


# ----------------------------------------------------------------------------- (f)
def test_codapo_config_validation():
    """(f) validate_codapo_config raises ValueError on out-of-range knobs and
    emits the v2-literal [CoDaPO][WARNING] sanity message on deviation."""
    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import validate_codapo_config

    import pytest as _pt

    with _pt.raises(ValueError):
        validate_codapo_config(percentile=0.0, repeat_count=4)
    with _pt.raises(ValueError):
        validate_codapo_config(percentile=1.0, repeat_count=4)
    with _pt.raises(ValueError):
        validate_codapo_config(percentile=0.75, repeat_count=0)

    # passes for the LOCKED knobs (0.75, 4) — 1/(1-0.75) == 4, no deviation
    validate_codapo_config(percentile=0.75, repeat_count=4)

    # (0.75, 2): 1/(1-0.75) == 4.0, |2 - 4.0| == 2.0 > 0.5 -> emits [CoDaPO][WARNING]
    caught = []
    import logging

    class _Handler(logging.Handler):
        def emit(self, record):
            caught.append(record.getMessage())

    handler = _Handler()
    logger = logging.getLogger("alphaapollo.learning.on_policy.algorithms.codapo.core")
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        validate_codapo_config(percentile=0.75, repeat_count=2)
    finally:
        logger.removeHandler(handler)

    assert any("[CoDaPO][WARNING]" in msg for msg in caught), (
        f"expected a [CoDaPO][WARNING] sanity message, got: {caught}"
    )


# ----------------------------------------------------------------------------- (g)
def test_cfg_job_codapo():
    """(g) subprocess --cfg job with the codapo config resolves with no
    ConfigKeyError now that "codapo" is registered (CODA-04 closed e2e)."""
    env = {
        **os.environ,
        "AA_MODEL_PATH": "Qwen/Qwen2.5-0.5B-Instruct",
        "AA_TRAIN_FILES": "/tmp/x.parquet",
        "AA_VAL_FILES": "/tmp/y.parquet",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphaapollo.learning.on_policy.main_on_policy",
            "--config-name",
            "ppo_trainer_informal_math_codapo",
            "--cfg",
            "job",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO),
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, (
        f"--cfg job returned {result.returncode}.\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:2000]}"
    )
    assert "ConfigKeyError" not in combined, f"ConfigKeyError found in output.\ncombined: {combined[:2000]}"
    assert "not in struct" not in combined, f"'not in struct' found in output.\ncombined: {combined[:2000]}"


# ----------------------------------------------------------------------------- (h)
def test_duplicate_dataloader():
    """(h) DuplicateBatchDataLoader yields each batch twice consecutively;
    len() == 2N; state_dict/load_state_dict delegate to the wrapped loader
    (CoDaLearning even/odd plumbing — D-03 / CODA-05)."""
    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import DuplicateBatchDataLoader

    class _FakeLoader:
        def __init__(self, batches):
            self._batches = batches
            self._state = {"epoch": 0}

        def __len__(self):
            return len(self._batches)

        def __iter__(self):
            return iter(self._batches)

        def state_dict(self):
            return dict(self._state)

        def load_state_dict(self, state_dict):
            self._state = dict(state_dict)

    batches = [{"id": 1}, {"id": 2}, {"id": 3}, {"id": 4}]
    loader = _FakeLoader(batches)
    dup = DuplicateBatchDataLoader(loader)

    assert len(dup) == len(batches) * 2

    yielded = list(iter(dup))
    assert len(yielded) == len(batches) * 2
    # each original batch appears twice, consecutively, in original order
    assert yielded == [
        {"id": 1}, {"id": 1},
        {"id": 2}, {"id": 2},
        {"id": 3}, {"id": 3},
        {"id": 4}, {"id": 4},
    ]

    # state_dict / load_state_dict delegate to the wrapped dataloader
    assert dup.state_dict() == {"epoch": 0}
    dup.load_state_dict({"epoch": 5})
    assert loader._state == {"epoch": 5}
    assert dup.state_dict() == {"epoch": 5}


# ----------------------------------------------------------------------------- (i)
def _make_reorg_dataproto(questions_per_row):
    """Build a tiny real DataProto for the reorg helper test — CPU-only.

    Each row i gets:
      - batch.batch["dummy"]: a 1-element tensor holding row index i (so the
        post-reorg tensor ordering can be asserted by reading the value back).
      - non_tensor_batch["env_kwargs"]: an object-dtype ndarray of
        {"question": <str>} dicts — mirrors the real pre-rollout structure
        (informal_math_training/env.py:46-49,188; v2 ray_trainer.py:1122-1171
        matches on this exact key — see codapo.reorganize_batch_for_odd_step
        docstring "DEVIATION" note for why raw_prompt_ids was the wrong key).
      - non_tensor_batch["tag"]: a parallel string ndarray (a second non-tensor
        field, to assert non_tensor arrays are reindexed consistently too).
    """
    from tensordict import TensorDict

    n = len(questions_per_row)
    dummy = torch.tensor([[float(i)] for i in range(n)])
    batch = DataProto(
        batch=TensorDict({"dummy": dummy}, batch_size=[n]),
        non_tensor_batch={
            "env_kwargs": np.array([{"question": q} for q in questions_per_row], dtype=object),
            "tag": np.array([f"row{i}" for i in range(n)], dtype=object),
        },
    )
    return batch


def test_reorganize_batch_for_odd_step():
    """(i) reorganize_batch_for_odd_step matches rows by env_kwargs[i]["question"]
    (question-text string — mirrors v2 ray_trainer.py:1122-1171 verbatim; see
    codapo.reorganize_batch_for_odd_step docstring for why raw_prompt_ids
    cannot be the key in v3's env-driven architecture), repeats each matching
    group `repeat_count` times, truncates to original_batch_size, and
    reindexes both batch tensors and non_tensor arrays consistently (CODA-05)."""
    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import reorganize_batch_for_odd_step

    # 4 rows: rows 0,1 share question "q-A"; rows 2,3 share question "q-B".
    questions = ["q-A", "q-A", "q-B", "q-B"]
    batch = _make_reorg_dataproto(questions)

    selected_keys = {"q-A"}
    repeat_count = 2

    out = reorganize_batch_for_odd_step(batch, selected_keys, repeat_count)

    original_batch_size = len(questions)
    assert len(out.batch["dummy"]) == original_batch_size

    # Every selected row must carry the selected key — no row from the
    # non-selected group ("q-B") should appear.
    out_env_kwargs = out.non_tensor_batch["env_kwargs"]
    for row in out_env_kwargs:
        assert row["question"] in selected_keys, f"unexpected row {row} not in selected_keys"

    # non_tensor "tag" must be reindexed consistently with "dummy"
    out_dummy_idx = [int(out.batch["dummy"][i].item()) for i in range(original_batch_size)]
    out_tags = list(out.non_tensor_batch["tag"])
    assert out_tags == [f"row{idx}" for idx in out_dummy_idx], (
        "non_tensor_batch arrays must be indexed identically to batch tensors"
    )


def test_reorganize_batch_for_odd_step_fail_loud_on_missing_env_kwargs():
    """(j) reorganize_batch_for_odd_step RAISES KeyError (does not silently pass
    the batch through unchanged) when env_kwargs is absent — a silent skip
    would invisibly break CODA-05's focused-subset-S requirement."""
    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import reorganize_batch_for_odd_step

    from tensordict import TensorDict

    n = 4
    batch = DataProto(
        batch=TensorDict({"dummy": torch.zeros(n, 1)}, batch_size=[n]),
        non_tensor_batch={"tag": np.array([f"row{i}" for i in range(n)], dtype=object)},
    )

    with __import__("pytest").raises(KeyError):
        reorganize_batch_for_odd_step(batch, {"q-A"}, repeat_count=2)


# ----------------------------------------------------------------------------- (k)
def test_select_codapo_top_questions_excludes_pad_rows():
    """(k) select_codapo_top_questions excludes ``__pad_`` sentinel rows before the
    top-K quantile, matching the fork (selection over real prompts only).

    Regression guard for the parity bug where the trainer passed the full padded
    ``uid`` / ``codapo_weights`` into ``top_k_codapo_questions``. Pad rows are
    singleton GRPO groups whose weights are copied from real rows, so each one
    enters ``torch.quantile`` and drags the difficulty threshold down, inflating
    the selected set. Three pad rows at the minimum weight pull the median from
    0.45 to 0.30, expanding selection from 4 real questions to 6 — so the
    unfiltered call diverges from the fork while the filtered helper does not.
    """
    import alphaapollo.learning.on_policy.algorithms.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo import (
        select_codapo_top_questions,
        top_k_codapo_questions,
    )

    GROUP_SIZE, PERCENTILE = 4, 0.5
    real_uids, real_weights = [], []
    for q, w in enumerate([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]):
        real_uids += [f"q{q}"] * GROUP_SIZE
        real_weights += [w] * GROUP_SIZE

    # 3 pad rows inherit a real weight; uid overwritten with the sentinel the
    # trainer writes (singleton groups that drag the quantile down).
    PAD = 3
    pad_uids = [f"__pad_0_{i}__" for i in range(PAD)]
    pad_weights = [real_weights[0]] * PAD

    padded_w = torch.tensor(real_weights + pad_weights)
    padded_idx = real_uids + pad_uids

    fork = top_k_codapo_questions(torch.tensor(real_weights), list(real_uids), PERCENTILE)
    fixed = select_codapo_top_questions(padded_w.clone(), list(padded_idx), PERCENTILE)
    buggy = [u for u in top_k_codapo_questions(padded_w.clone(), list(padded_idx), PERCENTILE)
             if not str(u).startswith("__pad_")]

    assert frozenset(fixed) == frozenset(fork), (
        f"pad rows leaked into selection: fixed={sorted(set(fixed))} fork={sorted(set(fork))}"
    )
    assert not any(str(u).startswith("__pad_") for u in fixed), (
        f"pad sentinel must never appear in the selected set: {fixed}"
    )
    # Guard integrity: the unfiltered call MUST diverge from the fork, else this
    # test would not actually exercise the bug.
    assert frozenset(buggy) != frozenset(fork), (
        "unfiltered selection unexpectedly matched the fork — pad skew too weak "
        "to exercise the regression"
    )


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
