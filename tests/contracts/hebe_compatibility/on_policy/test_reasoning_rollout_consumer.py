# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from alphahebe.integrations.apollo.on_policy.rollout.observability import RolloutMetricsObserver
from alphahebe.integrations.apollo.on_policy.rollout.reasoning_consumer import (
    ReasoningRolloutConsumer,
)
from alphahebe.integrations.apollo.on_policy.rollout.sequential import RolloutBatchError
from alphahebe.integrations.apollo.rollout_contract import LearningTrajectoryBatch

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.agents.model import (
    BackendCapabilities,
    GenerationBackend,
    GenerationResponse,
    Provenance,
    ToolCall,
)
from alphaapollo.tool_execution.environments import EnvironmentInitResult, EnvironmentTransition
from alphaapollo.tool_execution.environments.provider import EnvironmentProvider


class _Backend(GenerationBackend):
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.seeds: list[list[int | None]] = []
        self.messages: list[list[object]] = []

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            token_native=True,
            logprobs=True,
            tool_calls=True,
            policy_source="remote_engine",
        )

    @property
    def current_provenance(self) -> Provenance:
        return Provenance(
            policy_model="model",
            tokenizer_id="tokenizer",
            weights_version="step-3",
            tokenizer_fingerprint="tok-fp",
            chat_template_fingerprint="chat-fp",
            actor="policy",
        )

    def _generate_batch(self, requests):
        self.batch_sizes.append(len(requests))
        self.seeds.append([request.provider_options.get("seed") for request in requests])
        self.messages.append([request.messages for request in requests])
        return [
            GenerationResponse(
                request_id=request.request_id,
                group_id=request.group_id,
                sample_id=request.sample_id,
                content=f"action-{request.request_id}",
                reasoning_content="private reasoning trace",
                finish_reason="stop",
                tool_calls=(ToolCall(id="call-1", name="search", arguments='{"q":"x"}'),),
                usage={"prompt_tokens": 2, "completion_tokens": 2},
                backend_metadata={"engine": "fake"},
                prompt_token_ids=(10, 11),
                response_token_ids=(20, 21),
                response_logprobs=(-0.1, -0.2),
                provenance=self.current_provenance,
            )
            for request in requests
        ]


class _Pool:
    batch_size = 2

    def close(self) -> None:
        pass


class _Environment:
    def __init__(self, slot: int, payload) -> None:
        self.slot = slot
        self.payload = payload
        self.steps = 0
        self.raw_observation = f"raw-task-{slot}"

    def init(self, context):
        assert self.payload == {"case": self.slot + 1}
        return EnvironmentInitResult(
            f"task {self.slot}",
            {"source": "test"},
            raw_observation=self.raw_observation,
        )

    def project_response(self, response):
        return response.content

    def continuation_messages(self, response, transition):
        return (
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": transition.observation},
        )

    def step(self, action):
        assert action
        previous = self.raw_observation
        self.steps += 1
        done = self.steps >= self.slot + 1
        self.raw_observation = f"raw-obs-{self.slot}-{self.steps}"
        return EnvironmentTransition(
            observation=f"next-prompt-{self.slot}-{self.steps}",
            reward=float(done),
            done=done,
            success=done if done else None,
            response_format_valid=True,
            env_action_valid=self.slot == 0,
            termination_reason="success" if done else None,
            metadata={"won": done},
            previous_observation=previous,
            raw_observation=self.raw_observation,
            executed_action=f"executed:{action}",
        )

    def terminate(self, reason):
        pass

    def close(self):
        pass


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
    observer = RolloutMetricsObserver()
    consumer = ReasoningRolloutConsumer(
        backend=backend,
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
        observer=observer,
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
        EnvironmentProvider(_Pool(), lambda slot, payload: _Environment(slot, payload)),
        group_size=2,
        validate=False,
    )
    rows = consumer.to_step_rows(trajectories)

    assert backend.batch_sizes == [2, 1]
    assert backend.messages[0][0] == ({"role": "user", "content": "task 0"},)
    assert backend.messages[0][1] == ({"role": "user", "content": "task 1"},)
    assert [len(item) for item in rows] == [1, 2]
    assert trajectories.trajectories[0].group_id == trajectories.trajectories[1].group_id
    assert rows[0][0]["raw_env_reward"] == 1.0
    assert rows[1][0]["is_env_action_valid"] is False
    assert rows[1][1]["done"] is True
    assert rows[0][0]["provenance"].weights_version == "step-3"
    assert rows[0][0]["response_mask"].tolist() == [1, 1, 0]
    assert rows[1][1]["original_step_index"] == 1
    assert trajectories.trajectories[0].initial_observation == "raw-task-0"
    assert trajectories.trajectories[0].initial_environment_metadata == {"source": "test"}
    assert rows[0][0]["initial_environment_metadata"] == {"source": "test"}
    assert rows[0][0]["generated_action"].startswith("action-")
    assert rows[0][0]["reasoning_content"] == "private reasoning trace"
    assert rows[0][0]["generation_finish_reason"] == "stop"
    assert rows[0][0]["generation_tool_calls"][0].name == "search"
    assert rows[0][0]["generation_usage"] == {"prompt_tokens": 2, "completion_tokens": 2}
    assert rows[0][0]["generation_metadata"] == {"engine": "fake"}
    assert rows[0][0]["executed_action"].startswith("executed:action-")
    assert rows[0][0]["observation"] == "raw-task-0"
    assert rows[0][0]["anchor_obs"] == "raw-task-0"
    assert rows[0][0]["raw_next_observation"] == "raw-obs-0-1"
    assert rows[0][0]["next_prompt"] == "next-prompt-0-1"
    assert "rm_scores" not in rows[0][0]
    assert rows[0][0]["rollout_job_id"] == trajectories.trajectories[0].job_id
    assert rows[0][0]["rollout_attempt_id"] == trajectories.trajectories[0].attempt_id
    assert rows[0][0]["requested_weights_version"] == "step-3"
    assert rows[0][0]["observed_weights_version"] == "step-3"
    metrics = observer.snapshot()
    for stage in ("init", "generate", "environment_step", "evaluate"):
        assert f"rollout/stage_seconds/{stage}" in metrics
    assert not any("queue_" in name for name in metrics)


@pytest.mark.parametrize("failure", [RuntimeError("observer"), asyncio.CancelledError()])
def test_observer_failure_cannot_change_consumer_results(failure) -> None:
    consumer = ReasoningRolloutConsumer(
        backend=_Backend(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
        observer=lambda _event: (_ for _ in ()).throw(failure),
    )
    batch = SimpleNamespace(
        batch=np.zeros((1, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{"case": 1}], dtype=object)},
    )

    trajectories = consumer.collect(
        batch,
        EnvironmentProvider(_Pool(), lambda slot, payload: _Environment(slot, payload)),
        group_size=1,
        validate=False,
    )

    assert len(trajectories.trajectories) == 1
    assert trajectories.trajectories[0].termination_reason == "success"


@pytest.mark.parametrize("stage", ["init", "generate", "environment_step"])
def test_runtime_failure_stage_reaches_scheduler_and_events(stage):
    class Backend(_Backend):
        def _generate_batch(self, requests):
            if stage == "generate":
                raise RuntimeError("failed generation")
            return super()._generate_batch(requests)

    class Environment(_Environment):
        def init(self, context):
            if stage == "init":
                raise RuntimeError("failed init")
            return super().init(context)

        def step(self, action):
            if stage == "environment_step":
                raise RuntimeError("failed step")
            return super().step(action)

    observer = RolloutMetricsObserver()
    consumer = ReasoningRolloutConsumer(
        backend=Backend(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
        observer=observer,
    )
    batch = SimpleNamespace(
        batch=np.zeros((1, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{"case": 1}], dtype=object)},
    )
    with pytest.raises(RolloutBatchError) as captured:
        consumer.collect(
            batch,
            EnvironmentProvider(_Pool(), lambda slot, payload: Environment(slot, payload)),
            group_size=1,
            validate=False,
        )
    assert captured.value.failure.stage == stage
    assert captured.value.failure.reason == "RuntimeError"
    failures = [event for event in observer.events if event.failure_reason is not None]
    assert len(failures) == 1
    assert failures[0].stage == stage
    assert consumer.last_scheduled_rollout is None


@pytest.mark.parametrize("change", ["missing", "identity", "policy", "tokenizer", "invalid_type"])
def test_postprocessor_cannot_bypass_group_integrity(change):
    consumer = ReasoningRolloutConsumer(
        backend=_Backend(), tokenizer=SimpleNamespace(pad_token_id=0), config=_config()
    )
    batch = SimpleNamespace(
        batch=np.zeros((2, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{"case": 1}, {"case": 2}], dtype=object)},
    )

    def postprocess(trajectories):
        first, second = trajectories.trajectories
        if change == "missing":
            return LearningTrajectoryBatch((first,))
        if change == "identity":
            first = replace(first, group_id="forged")
        if change == "policy":
            first = replace(
                first,
                turns=tuple(
                    replace(turn, provenance=replace(turn.provenance, weights_version="old"))
                    for turn in first.turns
                ),
            )
        if change == "tokenizer":
            first = replace(
                first,
                turns=tuple(
                    replace(turn, provenance=replace(turn.provenance, tokenizer_id="forged"))
                    for turn in first.turns
                ),
            )
            second = replace(
                second,
                turns=tuple(
                    replace(turn, provenance=replace(turn.provenance, tokenizer_id="forged"))
                    for turn in second.turns
                ),
            )
        if change == "invalid_type":
            return None
        return LearningTrajectoryBatch((first, second))

    with pytest.raises(RolloutBatchError):
        consumer.collect(
            batch,
            EnvironmentProvider(_Pool(), lambda slot, payload: _Environment(slot, payload)),
            group_size=2,
            validate=False,
            postprocess=postprocess,
        )
    assert consumer.last_scheduled_rollout is None


def test_postprocessor_result_is_the_scheduled_trainer_bound_result():
    consumer = ReasoningRolloutConsumer(
        backend=_Backend(), tokenizer=SimpleNamespace(pad_token_id=0), config=_config()
    )
    batch = SimpleNamespace(
        batch=np.zeros((2, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{"case": 1}, {"case": 2}], dtype=object)},
    )

    def postprocess(trajectories):
        first = trajectories.trajectories[0]
        return LearningTrajectoryBatch((replace(first, metadata={"postprocessed": True}),))

    result = consumer.collect(
        batch,
        EnvironmentProvider(_Pool(), lambda slot, payload: _Environment(slot, payload)),
        group_size=1,
        validate=False,
        postprocess=postprocess,
    )
    assert len(result.trajectories) == 1
    assert result.trajectories[0].metadata["postprocessed"] is True
    assert consumer.last_scheduled_rollout.trajectories == result
    assert consumer.last_scheduled_rollout.outcomes[0].trajectory == result.trajectories[0]


def test_model_and_environment_seed_streams_are_independent() -> None:
    backend = _Backend()
    consumer = ReasoningRolloutConsumer(
        backend=backend,
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
    )
    environment_seeds: list[int | None] = []
    next_environment_seed = 40

    class Environment(_Environment):
        def init(self, context):
            environment_seeds.append(context.seed)
            return super().init(context)

    def prepare(active_size: int):
        nonlocal next_environment_seed
        next_environment_seed += 1
        return [next_environment_seed] * active_size

    provider = EnvironmentProvider(
        _Pool(),
        lambda slot, payload: Environment(slot, payload),
        prepare_batch=prepare,
    )
    env_kwargs = np.asarray([{"case": 1}, {"case": 2}], dtype=object)
    batch = SimpleNamespace(
        batch=np.zeros((2, 1)),
        non_tensor_batch={"env_kwargs": env_kwargs},
    )

    consumer.collect(batch, provider, group_size=2, validate=False)
    consumer.collect(batch, provider, group_size=2, validate=False)

    assert environment_seeds == [41, 41, 42, 42]
    assert backend.seeds == [[7, 7], [7], [7, 7], [7]]


def test_consumer_rejects_incomplete_expected_group_before_runtime_work() -> None:
    backend = _Backend()
    consumer = ReasoningRolloutConsumer(
        backend=backend,
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
    )
    batch = SimpleNamespace(
        batch=np.zeros((3, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{}, {}, {}], dtype=object)},
    )

    with pytest.raises(ValueError, match="divisible"):
        consumer.collect(
            batch,
            EnvironmentProvider(_Pool(), lambda slot, payload: _Environment(slot, payload)),
            group_size=2,
            validate=False,
        )
    assert backend.batch_sizes == []


def test_failed_collection_clears_previous_scheduled_rollout() -> None:
    consumer = ReasoningRolloutConsumer(
        backend=_Backend(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
    )
    batch = SimpleNamespace(
        batch=np.zeros((1, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{"case": 1}], dtype=object)},
    )
    provider = EnvironmentProvider(_Pool(), lambda slot, payload: _Environment(slot, payload))

    consumer.collect(batch, provider, group_size=1, validate=False)
    assert consumer.last_scheduled_rollout is not None

    with pytest.raises(ValueError, match="divisible"):
        consumer.collect(batch, provider, group_size=2, validate=False)

    assert consumer.last_scheduled_rollout is None


def test_runtime_termination_is_projected_onto_the_last_learning_turn() -> None:
    config = _config()
    config.env.max_steps = 1

    class NeverDone(_Environment):
        def step(self, action):
            transition = super().step(action)
            return EnvironmentTransition(
                observation=transition.observation,
                reward=transition.reward,
                done=False,
                success=None,
                metadata=transition.metadata,
                previous_observation=transition.previous_observation,
                raw_observation=transition.raw_observation,
                executed_action=transition.executed_action,
            )

    consumer = ReasoningRolloutConsumer(
        backend=_Backend(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=config,
    )
    batch = SimpleNamespace(
        batch=np.zeros((1, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{"case": 1}], dtype=object)},
    )

    trajectories = consumer.collect(
        batch,
        EnvironmentProvider(_Pool(), lambda slot, payload: NeverDone(slot, payload)),
        group_size=1,
        validate=False,
    )
    row = consumer.to_step_rows(trajectories)[0][-1]

    assert row["environment_done"] is False
    assert row["done"] is True
    assert row["termination_reason"] == "max_turns"
    assert row["is_success_terminal"] is False


def test_consumer_rejects_incomplete_provenance() -> None:
    class IncompleteBackend(_Backend):
        def _generate_batch(self, requests):
            responses = super()._generate_batch(requests)
            return [
                GenerationResponse(
                    request_id=response.request_id,
                    group_id=response.group_id,
                    sample_id=response.sample_id,
                    content=response.content,
                    prompt_token_ids=response.prompt_token_ids,
                    response_token_ids=response.response_token_ids,
                    response_logprobs=response.response_logprobs,
                    provenance=Provenance(policy_model="model", tokenizer_id="tokenizer"),
                )
                for response in responses
            ]

    consumer = ReasoningRolloutConsumer(
        backend=IncompleteBackend(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
    )
    batch = SimpleNamespace(
        batch=np.zeros((1, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{"case": 1}], dtype=object)},
    )

    with pytest.raises(RolloutBatchError) as captured:
        consumer.collect(
            batch,
            EnvironmentProvider(_Pool(), lambda slot, payload: _Environment(slot, payload)),
            group_size=1,
            validate=False,
        )
    assert isinstance(captured.value.__cause__, ValueError)
    assert "weights_version" in str(captured.value.__cause__)


def test_consumer_rejects_mismatched_reasoning_result_identity() -> None:
    consumer = ReasoningRolloutConsumer(
        backend=_Backend(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=_config(),
    )

    with pytest.raises(ValueError, match="does not match trajectory identity"):
        consumer.consume_results(
            [AgentResult(task_id="wrong", final_text="", termination_reason="final")],
            group_ids=["group"],
            trajectory_ids=["expected"],
            data_sources=["test"],
        )


@pytest.mark.parametrize("group_size", [1, 2])
def test_collector_postprocessor_runs_once_before_eligibility(group_size):
    from alphahebe.integrations.apollo.on_policy.rollout.collector import TrajectoryCollector

    collector = TrajectoryCollector(config=_config(), tokenizer=SimpleNamespace(pad_token_id=0))
    collector.set_generation_backend(_Backend())
    collector._rollout_is_train = False
    called = []

    def postprocess(trajectories, *, is_train):
        called.append(is_train)
        return LearningTrajectoryBatch(trajectories.trajectories[:1])

    collector.set_trajectory_postprocessor(postprocess)
    batch = SimpleNamespace(
        batch=np.zeros((2, 1)),
        non_tensor_batch={"env_kwargs": np.asarray([{"case": 1}, {"case": 2}], dtype=object)},
    )
    provider = EnvironmentProvider(_Pool(), lambda slot, payload: _Environment(slot, payload))
    if group_size == 2:
        with pytest.raises(RolloutBatchError):
            collector.vanilla_multi_turn_loop(batch, provider, group_size=group_size)
        assert collector.reasoning_consumer.last_scheduled_rollout is None
    else:
        rows, rewards, lengths, success, ids, tools = collector.vanilla_multi_turn_loop(
            batch, provider, group_size=group_size
        )
        assert len(rows) == len(rewards) == len(lengths) == len(ids) == len(tools) == 1
        assert (
            rows[0][0]["traj_uid"]
            == collector.reasoning_consumer.last_scheduled_rollout.trajectories.trajectories[
                0
            ].trajectory_id
        )
        assert len(success["success_rate"]) == 1
    assert called == [False]
