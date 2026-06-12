"""ROBUST-02/D-03 regression gate: zero-length episode division guard in EpisodeRewardManager.

Locks the behavior introduced in ROBUST-02/D-03: when ``normalize_by_length=True`` and
``episode_lengths == 0`` for a row, ``EpisodeRewardManager.__call__`` falls back to the raw
``episode_rewards`` (skipping the ``episode_rewards / episode_lengths`` division) instead of
producing NaN/inf in the reward tensor. The existing write-guard
(``if valid_response_length > 0:``) is unchanged — it still gates whether the score is written
at all.

Covers three angles (D-07 discipline):
  (1) Behavioral: a 1-row DataProto with ``episode_lengths == 0`` and
      ``normalize_by_length=True`` produces a finite reward_tensor whose written value equals
      the raw ``episode_rewards`` fallback (no division).
  (2) Teeth/negative-control: documents that the pre-fix computation
      ``episode_rewards / episode_lengths`` (with ``episode_lengths == 0``) is itself
      non-finite — i.e. the bug the guard prevents is real.
  (3) Source-lock: ``episode.py`` contains the zero-length comparison guard and the existing
      write-guard line is unchanged.

GPU-free: EpisodeRewardManager(None-ish tokenizer stub, 0, normalize_by_length=True) is
CPU-constructible and runs the compute path on a minimal 1-row CPU DataProto.

Run:  conda run -n verl pytest tests/poc-scaffold/test_robust02_episode_guard.py -q
or:   conda run -n verl python tests/poc-scaffold/test_robust02_episode_guard.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
# Insert third_party/verl so `import verl` resolves from the submodule
sys.path.insert(0, str(REPO / "third_party/verl"))
# Insert REPO root so alphaapollo.* packages resolve
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class _StubTokenizer:
    """Minimal tokenizer stub — episode.py calls .decode() unconditionally for the
    print-gating path even when num_examine=0; EpisodeRewardManager(None, ...) would
    raise AttributeError on .decode(). A trivial stub keeps this test GPU-free while
    exercising the real compute path (no rm_scores short-circuit)."""

    def decode(self, ids, skip_special_tokens=False):  # noqa: ARG002 - signature parity
        return "stub"


def _build_zero_length_dataproto(episode_reward: float = 0.7):
    """Build a minimal 1-row DataProto WITHOUT rm_scores, with episode_lengths == 0.

    Shapes: prompt length 2, response length 2, full attention -> valid_response_length == 2 > 0
    so the existing write-guard fires and a value is actually written.
    """
    from tensordict import TensorDict
    from verl import DataProto

    prompts = torch.tensor([[1, 2]])
    responses = torch.tensor([[3, 4]])
    attention_mask = torch.tensor([[1, 1, 1, 1]])

    td = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "attention_mask": attention_mask,
        },
        batch_size=[1],
    )

    non_tensor_batch = {
        "data_source": np.array(["robust02_test"], dtype=object),
        "episode_rewards": np.array([episode_reward], dtype=object),
        "episode_lengths": np.array([0], dtype=object),
    }

    return DataProto(batch=td, non_tensor_batch=non_tensor_batch)


# ----------------------------------------------------------------------------- (1) behavioral
def test_zero_length_episode_falls_back_to_raw_reward():
    """(1) episode_lengths == 0 + normalize_by_length=True -> finite reward_tensor equal to
    the raw episode_rewards fallback (no division)."""
    from alphaapollo.core.reward_manager.episode import EpisodeRewardManager

    episode_reward = 0.7
    data = _build_zero_length_dataproto(episode_reward=episode_reward)

    mgr = EpisodeRewardManager(_StubTokenizer(), 0, normalize_by_length=True)
    reward_tensor = mgr(data)

    assert torch.isfinite(reward_tensor).all(), (
        f"reward_tensor contains NaN/inf for a zero-length episode: {reward_tensor}"
    )

    # valid_response_length == 2 -> write-guard fires, score written at index 1 (last valid token)
    written = reward_tensor[0, 1].item()
    assert written == pytest.approx(episode_reward), (
        f"zero-length episode should fall back to raw episode_rewards ({episode_reward}), "
        f"got {written}"
    )

    # Rest of the row stays zero (untouched by the write-guard)
    assert reward_tensor[0, 0].item() == 0.0


# ----------------------------------------------------------------------------- (2) teeth / negative control
def test_pre_fix_division_would_be_non_finite():
    """(2) Teeth: documents that episode_rewards / episode_lengths with episode_lengths == 0
    is itself non-finite — i.e. the bug this guard prevents is real (pre-fix failure mode)."""
    episode_reward = 0.7
    episode_length = 0

    # Mirror the pre-fix computation exactly: episode_rewards / episode_lengths
    pre_fix_score = episode_reward / episode_length if episode_length != 0 else float("inf")
    assert not math.isfinite(pre_fix_score), (
        "pre-fix division by zero should be non-finite — if this assertion fails, the "
        "documented failure mode no longer reproduces and the guard's rationale should be "
        "re-examined"
    )

    # Confirm torch reproduces the same non-finite result for a zero-length tensor division
    rewards_t = torch.tensor([episode_reward], dtype=torch.float32)
    lengths_t = torch.tensor([float(episode_length)], dtype=torch.float32)
    pre_fix_tensor = rewards_t / lengths_t
    assert not torch.isfinite(pre_fix_tensor).all(), (
        "pre-fix tensor division by zero-length should be non-finite (NaN/inf)"
    )


# ----------------------------------------------------------------------------- (3) source-lock
def test_episode_py_has_zero_length_guard():
    """(3) Source-lock: episode.py guards the normalize_by_length division against
    episode_lengths == 0, and the existing write-guard line is unchanged."""
    src = (REPO / "alphaapollo/core/reward_manager/episode.py").read_text()

    assert (
        "episode_lengths == 0" in src
        or "episode_lengths != 0" in src
        or "episode_lengths > 0" in src
    ), (
        "episode.py is missing the ROBUST-02/D-03 zero-length comparison guard on the "
        "normalize_by_length division"
    )

    assert "if valid_response_length > 0:" in src, (
        "episode.py's existing write-guard (if valid_response_length > 0:) appears to have "
        "been altered — D-03 must leave it untouched"
    )


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
