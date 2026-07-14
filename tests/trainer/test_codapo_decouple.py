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

"""CoDaPO decouple gate (#10, CODA-FIX-01) — id2accuracy must derive from the
unshaped outcome reward, not from the penalty-mutated token_level_rewards.

Background: with `use_invalid_action_penalty: true` (coef 0.1) active, a
correct row's token_level_rewards.sum(-1) is shifted from 1.0 to 0.9 and an
incorrect row's from 0.0 to -0.1. If id2accuracy is keyed off
token_level_rewards.sum(-1), `score == 1.0` is never true, every group's
accuracy collapses to 0.0, d_weight collapses to 0.0, and every CoDaPO weight
pins to the constant weight_offset — the entire difficulty x confidence
reweighting is bypassed.

Covers:
  (a) test_decouple_under_active_penalty: a 2-row group (1 correct + 1
      incorrect by the unshaped outcome) with penalty-mutated scores
      [0.9, -0.1] -> id2accuracy == 0.5 (not 0.0) -> d_weight == 1.0 (not
      0.0) -> weight != weight_offset (and > weight_offset).
  (b) test_backward_compat_no_outcome_channel: calling _compute_codapo_core
      WITHOUT outcome_scores reproduces the prior behavior — accuracy derives
      from token_level_rewards.sum(-1) == 1.0 (the v2 parity test path).
  (c) test_pre_fix_collapse_without_outcome_channel: with the outcome channel
      ABSENT and the same penalty-mutated [0.9, -0.1] scores, accuracy
      collapses to 0.0 and the weight pins to weight_offset for both rows —
      documents the exact bug the fix removes.

No GPU required. All assertions are CPU-only tensor math.

Run:  python -m pytest tests/trainer/test_codapo_decouple.py -x -q
"""

from __future__ import annotations

import torch

WEIGHT_OFFSET = 0.1


def _make_penalty_mutated_group():
    """A single 2-row group ('q0', 'q0'): row 0 correct, row 1 incorrect.

    token_level_rewards.sum(-1) reflects the post-penalty state
    (use_invalid_action_penalty=true, coef=0.1):
      - row 0 (unshaped outcome 1.0) -> penalty-mutated to 0.9
      - row 1 (unshaped outcome 0.0) -> penalty-mutated to -0.1

    old_log_probs are all-zero so exp(prompt_avg_log_prob) == 1.0
    (c_weight == 1.0), keeping the expected weight values simple.
    """
    bsz, seq_len = 2, 8
    token_level_rewards = torch.zeros(bsz, seq_len)
    token_level_rewards[0, -1] = 0.9
    token_level_rewards[1, -1] = -0.1

    response_mask = torch.ones(bsz, seq_len)
    old_log_probs = torch.zeros(bsz, seq_len)
    index = ["q0", "q0"]

    return token_level_rewards, response_mask, old_log_probs, index


# ----------------------------------------------------------------------------- (a)
def test_decouple_under_active_penalty():
    """(a) Under an active penalty, a correct row's weight is NOT pinned to
    weight_offset when id2accuracy derives from the unshaped outcome."""
    import alphaapollo.learning.on_policy.algorithms.codapo.core  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo.core import _compute_codapo_core

    token_level_rewards, response_mask, old_log_probs, index = _make_penalty_mutated_group()

    # Unshaped outcome reward: row 0 correct (1.0), row 1 incorrect (0.0).
    outcome_scores = torch.tensor([1.0, 0.0])

    _advantages, _returns, weights = _compute_codapo_core(
        token_level_rewards.clone(),
        response_mask.clone(),
        old_log_probs.clone(),
        index,
        outcome_scores=outcome_scores,
        weight_offset=WEIGHT_OFFSET,
    )

    # id2accuracy == 1/2 == 0.5 -> d == 0.5 -> d_weight == 1.0
    # -> weight == c_weight * 1.0 + weight_offset == 1.0 + 0.1 == 1.1 (c_weight==1.0)
    for i in range(2):
        assert weights[i].item() != WEIGHT_OFFSET, (
            f"row {i}: weight pinned to weight_offset ({WEIGHT_OFFSET}) — decouple failed"
        )
        assert weights[i].item() > WEIGHT_OFFSET, (
            f"row {i}: expected weight > weight_offset, got {weights[i].item()}"
        )
        assert torch.isclose(weights[i], torch.tensor(1.1), atol=1e-5), (
            f"row {i}: expected weight ~= 1.1 (c_weight=1.0 * d_weight=1.0 + 0.1), got {weights[i].item()}"
        )


# ----------------------------------------------------------------------------- (b)
def test_backward_compat_no_outcome_channel():
    """(b) Without outcome_scores, accuracy derives from
    token_level_rewards.sum(-1) == 1.0 (prior behavior, v2 parity path)."""
    import alphaapollo.learning.on_policy.algorithms.codapo.core  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo.core import _compute_codapo_core

    bsz, seq_len = 2, 8
    token_level_rewards = torch.zeros(bsz, seq_len)
    # No penalty applied: row 0 exactly correct (1.0), row 1 incorrect (0.0).
    token_level_rewards[0, -1] = 1.0
    token_level_rewards[1, -1] = 0.0

    response_mask = torch.ones(bsz, seq_len)
    old_log_probs = torch.zeros(bsz, seq_len)
    index = ["q0", "q0"]

    _advantages, _returns, weights = _compute_codapo_core(
        token_level_rewards.clone(),
        response_mask.clone(),
        old_log_probs.clone(),
        index,
        weight_offset=WEIGHT_OFFSET,
    )

    # id2accuracy == 1/2 == 0.5 (correct_count derived from scores==1.0)
    # -> d == 0.5 -> d_weight == 1.0 -> weight == 1.0 + 0.1 == 1.1
    for i in range(2):
        assert torch.isclose(weights[i], torch.tensor(1.1), atol=1e-5), (
            f"row {i}: expected weight ~= 1.1 (no-outcome-channel fallback), got {weights[i].item()}"
        )


# ----------------------------------------------------------------------------- (c)
def test_pre_fix_collapse_without_outcome_channel():
    """(c) Negative / pre-fix reproduction: with the outcome channel ABSENT
    and the same 0.9/-0.1 penalty-mutated scores, accuracy collapses to 0.0
    and the weight pins to weight_offset for both rows."""
    import alphaapollo.learning.on_policy.algorithms.codapo.core  # noqa: F401 — registration side-effect
    from alphaapollo.learning.on_policy.algorithms.codapo.core import _compute_codapo_core

    token_level_rewards, response_mask, old_log_probs, index = _make_penalty_mutated_group()

    _advantages, _returns, weights = _compute_codapo_core(
        token_level_rewards.clone(),
        response_mask.clone(),
        old_log_probs.clone(),
        index,
        weight_offset=WEIGHT_OFFSET,
    )

    # scores.sum(-1) == [0.9, -0.1] -> neither == 1.0 -> correct_count == 0
    # -> id2accuracy == 0.0 -> d == 1.0 -> d_weight == 0.0
    # -> weight == c_weight * 0.0 + weight_offset == weight_offset
    for i in range(2):
        assert torch.isclose(weights[i], torch.tensor(WEIGHT_OFFSET), atol=1e-5), (
            f"row {i}: expected weight pinned to weight_offset ({WEIGHT_OFFSET}) "
            f"in the pre-fix (no-outcome-channel, penalty-mutated) path, got {weights[i].item()}"
        )


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
