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

"""CPU proof that ADV-01 padding neutralization keeps real-row GRPO advantages unbiased.

Tests operate on synthetic in-memory DataProto (no GPU, no network, no file I/O).
DataProto construction follows the idiom from tests/poc-scaffold/test_dataproto_format.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party/verl"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_grpo_batch(
    n_real: int,
    n_groups: int,
    resp_len: int = 8,
    seed: int = 0,
) -> DataProto:
    """Build a synthetic GRPO batch: n_real rows, n_groups unique uids.

    Each uid group has n_real // n_groups rows. All rows have non-zero
    token_level_scores (so padding-row score corruption is detectable).
    """
    from tensordict import TensorDict

    rng = np.random.default_rng(seed)
    scores = torch.tensor(rng.normal(size=(n_real, resp_len)), dtype=torch.float32)
    response_mask = torch.ones(n_real, resp_len, dtype=torch.float32)
    uid = np.array(
        [f"grp-{i % n_groups}" for i in range(n_real)], dtype=object
    )
    td = TensorDict(
        {"token_level_scores": scores, "response_mask": response_mask},
        batch_size=[n_real],
    )
    return DataProto(
        batch=td,
        non_tensor_batch={"uid": uid},
    )


def _grpo_advantages(batch: DataProto) -> torch.Tensor:
    """Run compute_grpo_outcome_advantage on batch, return advantages tensor."""
    # Mirror trainer.py L212 else-branch: token_level_rewards = token_level_scores
    token_level_rewards = batch.batch["token_level_scores"].clone()
    response_mask = batch.batch["response_mask"].clone()
    uid = batch.non_tensor_batch["uid"]
    advantages, _ = compute_grpo_outcome_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=uid,
        norm_adv_by_std_in_grpo=True,
    )
    return advantages


def _simulate_pad_rows(real_batch: DataProto, n_pad: int) -> DataProto:
    """Simulate pad_dataproto_to_divisor by copying the first n_pad rows to the end.

    This replicates the exact corruption path: trailing rows duplicate a real row's
    uid AND token_level_scores (the root cause ADV-01 fixes).
    """
    from tensordict import TensorDict

    n_real = len(real_batch.batch)
    take_size = n_pad  # copy first n_pad real rows

    real_scores = real_batch.batch["token_level_scores"]
    real_mask = real_batch.batch["response_mask"]
    real_uid = real_batch.non_tensor_batch["uid"]

    pad_scores = real_scores[:take_size].clone()
    pad_mask = real_mask[:take_size].clone()
    pad_uid = real_uid[:take_size].copy()

    combined_scores = torch.cat([real_scores, pad_scores], dim=0)
    combined_mask = torch.cat([real_mask, pad_mask], dim=0)
    combined_uid = np.concatenate([real_uid, pad_uid])

    td = TensorDict(
        {"token_level_scores": combined_scores, "response_mask": combined_mask},
        batch_size=[n_real + n_pad],
    )
    return DataProto(
        batch=td,
        non_tensor_batch={"uid": combined_uid},
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_real_row_advantages_unbiased_by_neutralized_padding():
    """Real rows' GRPO advantages are bit-identical with-vs-without neutralized padding (ADV-01)."""
    n_real = 8
    n_groups = 2
    n_pad = 8   # pads to divisor 16

    real_batch = _build_grpo_batch(n_real, n_groups)

    # 1. Compute GRPO advantages on the real-only batch (ground truth).
    adv_real_only = _grpo_advantages(real_batch)

    # 2. Simulate pad_dataproto_to_divisor: copy first rows into trailing pad rows.
    padded_batch = _simulate_pad_rows(real_batch, n_pad)

    # 3. Apply ADV-01 neutralization (mirrors trainer.py):
    #    - Zero the trailing pad rows' token_level_scores (rm_scores zeroed before
    #      token_level_scores=reward_tensor; here scores ARE token_level_scores already).
    #    - Assign each pad row a unique deterministic sentinel uid -> singleton group.
    global_step = 0  # step 0 in trainer loop; mirrors f"__pad_{self.global_steps}_{i}__"
    # Produces __pad_0_0__, __pad_0_1__, ... (each unique -> singleton GRPO group -> advantage=0)
    padded_batch.batch["token_level_scores"][-n_pad:] = 0
    for i in range(n_pad):
        padded_batch.non_tensor_batch["uid"][-(i + 1)] = f"__pad_{global_step}_{i}__"

    # 4. Run GRPO on the neutralized padded batch.
    adv_from_padded = _grpo_advantages(padded_batch)

    # 5. Real-row advantages must be BIT-IDENTICAL (torch.equal, not allclose —
    #    the unbiasing property is mathematically exact, not an approximation).
    assert torch.equal(adv_real_only, adv_from_padded[:n_real]), (
        "Real-row advantages must be bit-identical whether padding rows are present or not"
    )


def _select_real_rows(batch: DataProto, n_pad: int) -> DataProto:
    """Mirror trainer.py ADV-02/WR-01 unpadded-metrics selection.

    Filters real rows by the ADV-01 sentinel uid (robust to _balance_batch reorder),
    NOT by tail-slicing. This is the exact logic at trainer.py:290.
    """
    if n_pad <= 0:
        return batch
    real_idx = np.array(
        [i for i, u in enumerate(batch.non_tensor_batch["uid"])
         if not str(u).startswith("__pad_")]
    )
    return batch[real_idx]


def test_unpadded_metrics_filter_survives_balance_reorder():
    """ADV-02/WR-01: sentinel-uid filter recovers exactly the real rows after a reorder.

    _balance_batch calls batch.reorder() (ray_trainer.py:1212) when balance_batch=true
    (set in all AA configs), scattering pad rows away from the tail. A tail-slice
    (batch[: len-_pad]) then leaks pad rows in and drops real rows; the sentinel-uid
    filter does not. This test proves the filter is order-independent.
    """
    n_real = 8
    n_groups = 2
    n_pad = 8

    real_batch = _build_grpo_batch(n_real, n_groups)
    padded = _simulate_pad_rows(real_batch, n_pad)
    for i in range(n_pad):
        padded.non_tensor_batch["uid"][-(i + 1)] = f"__pad_0_{i}__"

    # Simulate _balance_batch reorder: shuffle so pad rows are NOT contiguous at the tail.
    perm = np.array([0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7, 8])
    reordered = padded[perm]

    # Sanity: at least one pad row is now outside the would-be tail slice [len-_pad:].
    tail_uids = reordered.non_tensor_batch["uid"][len(reordered) - n_pad:]
    n_pad_in_tail = sum(1 for u in tail_uids if str(u).startswith("__pad_"))
    assert n_pad_in_tail < n_pad, "Reorder must scatter pad rows out of the tail (else test is vacuous)"

    # The filter must recover exactly the n_real real rows, no pad rows.
    recovered = _select_real_rows(reordered, n_pad)
    assert len(recovered) == n_real, "Filter must select exactly the real rows"
    assert all(
        not str(u).startswith("__pad_") for u in recovered.non_tensor_batch["uid"]
    ), "Recovered slice must contain zero pad rows"

    # Contrast: the old tail-slice would be wrong (leaks pad rows in).
    tail_slice = reordered[: len(reordered) - n_pad]
    n_pad_in_tail_slice = sum(
        1 for u in tail_slice.non_tensor_batch["uid"] if str(u).startswith("__pad_")
    )
    assert n_pad_in_tail_slice > 0, "Tail-slice must be demonstrably wrong post-reorder"


def test_unneutralized_padding_shifts_real_row_advantages():
    """Without neutralization, padding rows corrupt real-row GRPO advantages (pre-fix regression)."""
    n_real = 8
    n_groups = 2
    n_pad = 8

    real_batch = _build_grpo_batch(n_real, n_groups)

    # Ground truth: advantages without any padding.
    adv_real_only = _grpo_advantages(real_batch)

    # Build padded batch but do NOT neutralize: pad rows keep copied uid + scores.
    # This is the pre-fix path that causes bias.
    padded_dirty = _simulate_pad_rows(real_batch, n_pad)
    adv_real_dirty = _grpo_advantages(padded_dirty)

    # Pre-fix path MUST produce different (biased) advantages for real rows.
    # If this assertion fails, the test structure is wrong (the bug is not exercised).
    assert not torch.equal(adv_real_dirty[:n_real], adv_real_only), (
        "Pre-fix path must produce biased advantages; if this fails the test structure is wrong"
    )
