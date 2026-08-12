"""Rollout-tensor assembly must reproduce verl's padding byte-for-byte.

The pure-list core (build_rollout_row) carries no torch, so these run everywhere
and pin the exact padding, mask, position-id, and rm_score math against a
hand-computed example matching verl's documented scheme. The DataProto stacking
is exercised through an injected fake so it needs no verl; the real field-parity
check against a native verl rollout is the server test.
"""

from __future__ import annotations

import pytest

from alphaapollo.learning.adapters import (
    ROLLOUT_TENSOR_FIELDS,
    RolloutTensorError,
    build_rollout_row,
    stack_to_dataproto,
)


def test_build_rollout_row_matches_hand_computed_padding() -> None:
    # prompt [1,2,3,4] left-padded to 6; response [5,6,7,8] with token 7 a tool
    # token (mask 0), right-padded to 6. Every expected value computed by hand
    # from verl's _agent_loop_postprocess scheme.
    row = build_rollout_row(
        prompt_ids=[1, 2, 3, 4],
        response_ids=[5, 6, 7, 8],
        response_mask=[1, 1, 0, 1],
        prompt_length=6,
        response_length=6,
        pad_token_id=0,
        response_logprobs=[-0.1, -0.2, -0.3, -0.4],
        reward_score=1.0,
    )
    assert row["prompts"] == [0, 0, 1, 2, 3, 4]
    assert row["responses"] == [5, 6, 7, 8, 0, 0]
    assert row["response_mask"] == [1, 1, 0, 1, 0, 0]
    assert row["input_ids"] == [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0]
    assert row["attention_mask"] == [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    # cumsum-1 clipped at 0; trailing padding keeps the running max (7), NOT 0 —
    # this matches verl's compute_position_id_with_mask code, not its doc-comment.
    assert row["position_ids"] == [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7]
    assert row["rollout_log_probs"] == [-0.1, -0.2, -0.3, -0.4, 0.0, 0.0]
    assert row["rm_scores"] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]  # reward at last real token


def test_build_rollout_row_does_not_invent_reward_when_untrained() -> None:
    # Absent logprobs are honest only where nothing is trained (mask all 0).
    row = build_rollout_row(
        prompt_ids=[1, 2],
        response_ids=[3],
        response_mask=[0],
        prompt_length=3,
        response_length=2,
        pad_token_id=9,
        response_logprobs=None,
        reward_score=None,
    )
    assert row["prompts"] == [9, 1, 2]
    assert row["responses"] == [3, 9]
    assert row["rollout_log_probs"] == [0.0, 0.0]
    assert "rm_scores" not in row
    assert set(row) == set(ROLLOUT_TENSOR_FIELDS) - {"rm_scores"}


def test_build_rollout_row_rejects_absent_logprobs_at_trainable_positions() -> None:
    # mask=1 with no logprobs would fabricate zero sampling-time logprobs at a
    # loss position; that must fail loudly rather than silently emit zeros.
    with pytest.raises(RolloutTensorError, match="response_logprobs is required"):
        build_rollout_row(
            prompt_ids=[1, 2],
            response_ids=[3],
            response_mask=[1],
            prompt_length=3,
            response_length=2,
            pad_token_id=9,
            response_logprobs=None,
            reward_score=None,
        )


def test_build_rollout_row_rejects_overflow_and_misalignment() -> None:
    with pytest.raises(RolloutTensorError, match="exceeds prompt_length"):
        build_rollout_row(
            prompt_ids=[1, 2, 3],
            response_ids=[4],
            response_mask=[1],
            prompt_length=2,
            response_length=2,
            pad_token_id=0,
        )
    with pytest.raises(RolloutTensorError, match="same length"):
        build_rollout_row(
            prompt_ids=[1],
            response_ids=[4, 5],
            response_mask=[1],
            prompt_length=2,
            response_length=2,
            pad_token_id=0,
        )


def _two_rows() -> list[dict[str, list[float]]]:
    return [
        build_rollout_row(
            prompt_ids=[1, 2, 3],
            response_ids=[5, 6],
            response_mask=[1, 1],
            prompt_length=4,
            response_length=3,
            pad_token_id=0,
            response_logprobs=[-0.1, -0.2],
        )
        for _ in range(2)
    ]


def test_stack_to_dataproto_uses_injected_class_and_dtypes() -> None:
    torch = pytest.importorskip("torch")

    captured: dict[str, object] = {}

    class _FakeDataProto:
        @classmethod
        def from_dict(cls, *, tensors, non_tensors, meta_info):
            captured["tensors"] = tensors
            captured["meta_info"] = meta_info
            return "DATAPROTO"

    rows = _two_rows()
    result = stack_to_dataproto(rows, meta_info={"n": 2}, dataproto_class=_FakeDataProto)
    assert result == "DATAPROTO"
    tensors = captured["tensors"]
    assert tensors["input_ids"].shape == (2, 7)  # prompt_length + response_length
    assert tensors["input_ids"].dtype == torch.int64
    assert tensors["rollout_log_probs"].dtype == torch.float32
    assert "rm_scores" not in tensors
    assert captured["meta_info"] == {"n": 2}


def test_stack_to_dataproto_rejects_mixed_reward_presence() -> None:
    rows = _two_rows()
    rows[0]["rm_scores"] = [0.0, 1.0, 0.0]

    with pytest.raises(RolloutTensorError, match="must be present in every row or none"):
        stack_to_dataproto(rows, dataproto_class=object)
