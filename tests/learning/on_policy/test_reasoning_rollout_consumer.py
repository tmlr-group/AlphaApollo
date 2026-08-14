# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from alphaapollo.common.generation import (
    BackendCapabilities,
    GenerationBackend,
    GenerationResponse,
    Provenance,
)
from alphaapollo.learning.on_policy.rollout.reasoning_consumer import (
    ReasoningRolloutConsumer,
)


class _Backend(GenerationBackend):
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            token_native=True,
            logprobs=True,
            tool_calls=False,
            policy_source="remote_engine",
        )

    def _generate_batch(self, requests):
        self.batch_sizes.append(len(requests))
        return [
            GenerationResponse(
                request_id=request.request_id,
                group_id=request.group_id,
                sample_id=request.sample_id,
                content=f"action-{request.request_id}",
                prompt_token_ids=(10, 11),
                response_token_ids=(20, 21),
                response_logprobs=(-0.1, -0.2),
                provenance=Provenance(
                    policy_model="model",
                    tokenizer_id="tokenizer",
                    weights_version="step-3",
                    tokenizer_fingerprint="tok-fp",
                    chat_template_fingerprint="chat-fp",
                    actor="policy",
                ),
            )
            for request in requests
        ]


class _VectorEnvironment:
    def __init__(self) -> None:
        self.steps = [0, 0]

    def reset(self, kwargs=None):
        assert kwargs is not None
        assert list(kwargs) == [{"case": 1}, {"case": 2}]
        self.steps = [0, 0]
        return (
            {"text": ["task one", "task two"], "anchor": ["a1", "a2"]},
            [{"source": "test"}, {"source": "test"}],
        )

    def step(self, actions):
        observations = []
        rewards = []
        dones = []
        infos = []
        for index, action in enumerate(actions):
            if action:
                self.steps[index] += 1
            done = self.steps[index] >= index + 1
            observations.append(f"obs-{index}-{self.steps[index]}")
            rewards.append(float(done))
            dones.append(done)
            infos.append(
                {
                    "won": done,
                    "is_response_format_valid": True,
                    "is_env_action_valid": index == 0,
                }
            )
        return (
            {"text": observations, "anchor": observations},
            np.asarray(rewards),
            np.asarray(dones),
            infos,
        )


def _config():
    return SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            model=SimpleNamespace(path="model"),
            rollout=SimpleNamespace(
                prompt_length=4,
                response_length=3,
                temperature=0.7,
                top_p=0.9,
                top_k=-1,
                repetition_penalty=1.0,
                seed=7,
                val_kwargs=SimpleNamespace(
                    do_sample=False,
                    temperature=0.0,
                    top_p=1.0,
                    top_k=-1,
                ),
            ),
        ),
        env=SimpleNamespace(max_steps=3, seed=5),
    )


def test_reasoning_consumer_batches_active_trajectories_and_preserves_signals():
    backend = _Backend()
    consumer = ReasoningRolloutConsumer(
        backend=backend,
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
    )
    env_kwargs = np.empty(2, dtype=object)
    env_kwargs[:] = [{"case": 1}, {"case": 2}]
    gen_batch = SimpleNamespace(
        batch=np.zeros((2, 1)),
        non_tensor_batch={
            "data_source": np.asarray(["one", "two"], dtype=object),
            "env_kwargs": env_kwargs,
        },
    )

    trajectories = consumer.collect(
        gen_batch,
        _VectorEnvironment(),
        group_size=2,
        validate=False,
    )
    rows = consumer.to_step_rows(trajectories)

    assert backend.batch_sizes == [2, 1]
    assert [len(item) for item in rows] == [1, 2]
    assert trajectories.trajectories[0].group_id == trajectories.trajectories[1].group_id
    assert rows[0][0]["raw_env_reward"] == 1.0
    assert rows[1][0]["is_env_action_valid"] is False
    assert rows[1][1]["done"] is True
    assert rows[0][0]["provenance"].weights_version == "step-3"
    assert rows[0][0]["response_mask"].tolist() == [1, 1, 0]
    assert rows[1][1]["original_step_index"] == 1
    assert "rm_scores" not in rows[0][0]
