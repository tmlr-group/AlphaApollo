# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Learning-owned bridge from Reasoning trajectories to rollout rows.

Reasoning owns decoding and Environment interaction.  This module is the only
on-policy Learning boundary that knows about ``AgentResult``: it adapts the
temporary vector Environment manager to Reasoning's batch contract, runs the
injected Runtime, and projects the returned trajectories into Learning's
every-step-one-row representation.  Algorithm implementations consume the
resulting DataProto and never depend on Reasoning classes directly.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from alphaapollo.learning.adapters.rollout_tensors import build_rollout_row
from alphaapollo.reasoning.runtime import AgentResult, AgentTask, AlphaApolloAgentRuntime


@dataclass(frozen=True, slots=True)
class LearningTurn:
    """One framework-neutral step exposed to Learning algorithms."""

    original_step_index: int
    generated_text: str
    prompt_token_ids: tuple[int, ...]
    response_token_ids: tuple[int, ...]
    rollout_logprobs: tuple[float, ...]
    observation: Any
    raw_env_reward: float | None
    done: bool
    terminal_success: bool | None
    termination_reason: str | None
    response_format_valid: bool
    env_action_valid: bool
    environment_metadata: Mapping[str, Any]
    provenance: Any


@dataclass(frozen=True, slots=True)
class LearningTrajectory:
    """One complete trajectory independent of Reasoning implementation types."""

    task_id: str
    trajectory_id: str
    group_id: str
    sample_id: int
    data_source: str
    initial_observation: Any
    turns: tuple[LearningTurn, ...]
    termination_reason: str


@dataclass(frozen=True, slots=True)
class LearningTrajectoryBatch:
    """Stable algorithm-facing batch before tensor/DataProto conversion."""

    trajectories: tuple[LearningTrajectory, ...]

    def __post_init__(self) -> None:
        identities = [item.trajectory_id for item in self.trajectories]
        if len(identities) != len(set(identities)):
            raise ValueError("Learning trajectory identities must be unique")


@dataclass(frozen=True, slots=True)
class _Transition:
    observation: Any
    reward: float
    done: bool
    success: bool | None
    response_format_valid: bool
    env_action_valid: bool
    termination_reason: str | None
    metadata: Mapping[str, Any]


class _TextEnvironmentProjector:
    """Keep benchmark parsing inside the Environment manager."""

    def project_response(self, response: Any) -> str:
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be text")
        return content

    def continuation_messages(self, response: Any, transition: Any):
        return (
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": str(transition.observation)},
        )


class LegacyVectorEnvironmentBatch:
    """TEMPORARY(#201): expose the legacy Learning manager to Reasoning.

    Remove this class when ``make_envs`` constructs Common Environment batches
    directly.  ``close`` is intentionally a no-op because the TaskRunner owns
    the long-lived train/validation manager; a Runtime owns only this per-call
    view and must not tear down the next training batch's Environment resources.
    """

    def __init__(self, manager: Any, *, reset_kwargs: Any = None) -> None:
        self._manager = manager
        self._reset_kwargs = reset_kwargs
        self._batch_size = 0
        self._last_observations: list[Any] = []
        self._projector = _TextEnvironmentProjector()

    def init(self, tasks: Sequence[AgentTask]) -> list[Any]:
        observations, infos = self._manager.reset(kwargs=self._reset_kwargs)
        text = observations.get("text")
        if text is None:
            raise NotImplementedError(
                "Reasoning rollout bridge currently supports text observations only"
            )
        if len(text) != len(tasks) or len(infos) != len(tasks):
            raise RuntimeError("Environment reset cardinality does not match AgentTask batch")
        anchors = observations.get("anchor")
        self._last_observations = list(anchors if anchors is not None else text)
        self._batch_size = len(tasks)
        return [
            (
                str(observation),
                {**_safe_info(info), "initial_observation": _json_safe(observation)},
            )
            for observation, info in zip(text, infos, strict=True)
        ]

    def projector(self, slot_index: int) -> _TextEnvironmentProjector:
        if slot_index < 0 or slot_index >= self._batch_size:
            raise RuntimeError(f"invalid Environment slot index {slot_index}")
        return self._projector

    def step(self, actions: Sequence[Any | None], active_mask: Sequence[bool]) -> list[Any | None]:
        if len(actions) != self._batch_size or len(active_mask) != self._batch_size:
            raise RuntimeError("Environment step cardinality mismatch")
        # TEMPORARY(#201): legacy vector managers require one action for every
        # slot. Completed slots receive an ignored empty action; the returned
        # transition is discarded by the Reasoning active mask.
        text_actions = [
            str(action) if active and action is not None else ""
            for action, active in zip(actions, active_mask, strict=True)
        ]
        observations, rewards, dones, infos = self._manager.step(text_actions)
        text = observations.get("text")
        anchors = observations.get("anchor")
        if text is None:
            raise NotImplementedError(
                "Reasoning rollout bridge currently supports text observations only"
            )
        next_anchors = list(anchors if anchors is not None else text)
        transitions: list[Any | None] = [None] * self._batch_size
        for index, active in enumerate(active_mask):
            if not active:
                continue
            info = _safe_info(infos[index])
            done = bool(np.asarray(dones[index]).item())
            info["anchor_obs"] = self._last_observations[index]
            info["tool_calling"] = _tool_calling(info)
            transitions[index] = _Transition(
                observation=str(text[index]),
                reward=float(np.asarray(rewards[index]).item()),
                done=done,
                success=bool(info.get("won", False)) if done else None,
                response_format_valid=bool(info.get("is_response_format_valid", True)),
                env_action_valid=bool(info.get("is_env_action_valid", True)),
                termination_reason=_termination_reason(info) if done else None,
                metadata=info,
            )
        self._last_observations = next_anchors
        return transitions

    def terminate(self, active_mask: Sequence[bool], reason: str) -> None:
        # The legacy manager has no per-slot terminate operation. Runtime still
        # records ``reason`` on AgentResult, which is the canonical outcome.
        return None

    def close(self) -> None:
        return None


class ReasoningRolloutConsumer:
    """Run an injected Generation backend through Reasoning for Learning."""

    def __init__(self, *, backend: Any, tokenizer: Any, config: Any) -> None:
        self.backend = backend
        self.tokenizer = tokenizer
        self.config = config

    def collect(
        self,
        gen_batch: Any,
        envs: Any,
        *,
        group_size: int,
        validate: bool,
    ) -> LearningTrajectoryBatch:
        batch_size = len(gen_batch.batch)
        trajectory_ids = tuple(uuid.uuid4().hex for _ in range(batch_size))
        group_ids = _group_ids(batch_size, group_size)
        data_sources = tuple(
            str(value)
            for value in gen_batch.non_tensor_batch.get(
                "data_source", np.asarray(["unknown"] * batch_size, dtype=object)
            )
        )
        tasks = [
            AgentTask(
                task_id=trajectory_ids[index],
                system="",
                prompt="",
                model=str(self.config.actor_rollout_ref.model.path),
                routing_key=trajectory_ids[index],
                branch_id="learning",
                sample_id=index % max(group_size, 1),
                sampling_seed=_sampling_seed(self.config, index),
                metadata={"data_source": data_sources[index]},
            )
            for index in range(batch_size)
        ]
        reset_kwargs = gen_batch.non_tensor_batch.get("env_kwargs")
        sampling = _runtime_sampling(self.config, validate=validate)
        runtime = AlphaApolloAgentRuntime(
            self.backend,
            model=str(self.config.actor_rollout_ref.model.path),
            environment_batch_factory=lambda _: LegacyVectorEnvironmentBatch(
                envs, reset_kwargs=reset_kwargs
            ),
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            max_tokens=int(self.config.actor_rollout_ref.rollout.response_length),
            max_turns=int(self.config.env.max_steps),
            seed=getattr(self.config.env, "seed", None),
            provider_options=sampling["provider_options"],
        )
        results = tuple(runtime.run_batch(tasks))
        trajectories = self.consume_results(
            results,
            group_ids=group_ids,
            trajectory_ids=trajectory_ids,
            data_sources=data_sources,
        )
        return trajectories

    def consume_results(
        self,
        results: Sequence[AgentResult],
        *,
        group_ids: Sequence[str],
        trajectory_ids: Sequence[str],
        data_sources: Sequence[str],
    ) -> LearningTrajectoryBatch:
        """Convert public Reasoning records into the stable Learning contract."""

        trajectories: list[LearningTrajectory] = []
        provenance_identity: tuple[Any, ...] | None = None
        for sample_id, (result, group_id, trajectory_id, data_source) in enumerate(
            zip(results, group_ids, trajectory_ids, data_sources, strict=True)
        ):
            learning_turns: list[LearningTurn] = []
            for turn in result.turns:
                response = turn.generation_response
                transition = turn.environment_transition
                if (
                    response.prompt_token_ids is None
                    or response.response_token_ids is None
                    or response.response_logprobs is None
                    or response.provenance is None
                ):
                    raise ValueError(
                        f"trajectory {trajectory_id!r} turn {turn.index} lacks token-native facts"
                    )
                _validate_provenance(
                    response.provenance,
                    expected_model=str(self.config.actor_rollout_ref.model.path),
                )
                current_identity = tuple(
                    getattr(response.provenance, field)
                    for field in (
                        "policy_model",
                        "tokenizer_id",
                        "weights_version",
                        "tokenizer_fingerprint",
                        "chat_template_fingerprint",
                        "actor",
                    )
                )
                if provenance_identity is None:
                    provenance_identity = current_identity
                elif current_identity != provenance_identity:
                    raise ValueError("rollout batch mixes incompatible Generation provenance")
                learning_turns.append(
                    LearningTurn(
                        original_step_index=turn.index,
                        generated_text=response.content,
                        prompt_token_ids=tuple(response.prompt_token_ids),
                        response_token_ids=tuple(response.response_token_ids),
                        rollout_logprobs=tuple(response.response_logprobs),
                        observation=transition.observation,
                        raw_env_reward=float(transition.reward),
                        done=transition.done,
                        terminal_success=transition.success,
                        termination_reason=transition.termination_reason,
                        response_format_valid=transition.response_format_valid,
                        env_action_valid=transition.env_action_valid,
                        environment_metadata=dict(transition.metadata),
                        provenance=response.provenance,
                    )
                )
            init_metadata = result.metadata.get("environment_init", {})
            trajectories.append(
                LearningTrajectory(
                    task_id=result.task_id,
                    trajectory_id=trajectory_id,
                    group_id=group_id,
                    sample_id=(
                        int(result.turns[0].generation_request.sample_id)
                        if result.turns
                        else sample_id
                    ),
                    data_source=data_source,
                    initial_observation=init_metadata.get("initial_observation"),
                    turns=tuple(learning_turns),
                    termination_reason=result.termination_reason,
                )
            )
        return LearningTrajectoryBatch(tuple(trajectories))

    def to_step_rows(
        self, trajectories: LearningTrajectoryBatch
    ) -> list[list[dict[str, Any]]]:
        rc = self.config.actor_rollout_ref.rollout
        all_rows: list[list[dict[str, Any]]] = []
        for trajectory in trajectories.trajectories:
            rows: list[dict[str, Any]] = []
            for turn in trajectory.turns:
                tensor_row = build_rollout_row(
                    prompt_ids=turn.prompt_token_ids,
                    response_ids=turn.response_token_ids,
                    response_mask=[1] * len(turn.response_token_ids),
                    prompt_length=int(rc.prompt_length),
                    response_length=int(rc.response_length),
                    pad_token_id=int(self.tokenizer.pad_token_id),
                    response_logprobs=turn.rollout_logprobs,
                )
                row = {
                    key: torch.tensor(
                        value,
                        dtype=torch.long
                        if key
                        in {
                            "prompts",
                            "responses",
                            "response_mask",
                            "input_ids",
                            "attention_mask",
                            "position_ids",
                        }
                        else torch.float,
                    )
                    for key, value in tensor_row.items()
                }
                metadata = dict(turn.environment_metadata)
                row.update(
                    uid=trajectory.group_id,
                    traj_uid=trajectory.trajectory_id,
                    data_source=trajectory.data_source,
                    sample_id=trajectory.sample_id,
                    original_step_index=turn.original_step_index,
                    generated_action=turn.generated_text,
                    observation=turn.observation,
                    rewards=turn.raw_env_reward,
                    raw_env_reward=turn.raw_env_reward,
                    done=turn.done,
                    active_masks=True,
                    is_success_terminal=turn.terminal_success,
                    termination_reason=turn.termination_reason,
                    is_response_format_valid=turn.response_format_valid,
                    is_env_action_valid=turn.env_action_valid,
                    is_action_valid=turn.response_format_valid and turn.env_action_valid,
                    anchor_obs=metadata.get("anchor_obs"),
                    tool_callings=float(metadata.get("tool_calling", False)),
                    environment_metadata=metadata,
                    provenance=turn.provenance,
                )
                rows.append(row)
            all_rows.append(rows)
        return all_rows


def _group_ids(batch_size: int, group_size: int) -> tuple[str, ...]:
    ids: list[str] = []
    current = ""
    for index in range(batch_size):
        if index % max(group_size, 1) == 0:
            current = uuid.uuid4().hex
        ids.append(current)
    return tuple(ids)


def _runtime_sampling(config: Any, *, validate: bool) -> dict[str, Any]:
    rollout = config.actor_rollout_ref.rollout
    if validate:
        source = rollout.val_kwargs
    else:
        source = rollout
    do_sample = bool(getattr(source, "do_sample", True))
    provider_options: dict[str, Any] = {
        "top_k": int(getattr(source, "top_k", -1)),
        "repetition_penalty": float(getattr(source, "repetition_penalty", 1.0)),
    }
    seed = getattr(source, "seed", None)
    if seed is not None:
        provider_options["seed"] = int(seed)
    return {
        "temperature": float(getattr(source, "temperature", 1.0)) if do_sample else 0.0,
        "top_p": float(getattr(source, "top_p", 1.0)) if do_sample else 1.0,
        "provider_options": provider_options,
    }


def _sampling_seed(config: Any, index: int) -> int | None:
    seed = getattr(config.actor_rollout_ref.rollout, "seed", None)
    return None if seed is None else int(seed) + index


def _safe_info(info: Any) -> dict[str, Any]:
    if not isinstance(info, Mapping):
        return {}
    hidden = {"answer", "answers", "ground_truth", "gold", "gold_answer", "reference_answer"}
    return {
        str(key): _json_safe(value)
        for key, value in info.items()
        if str(key).lower() not in hidden
    }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_safe(item) for item in value]
    return str(value)


def _termination_reason(info: Mapping[str, Any]) -> str:
    reason = info.get("termination_reason")
    return str(reason) if isinstance(reason, str) and reason.strip() else "environment_done"


def _tool_calling(info: Mapping[str, Any]) -> bool:
    if "tool_calling" in info:
        return bool(info["tool_calling"])
    tool_infos = info.get("tool_infos")
    if isinstance(tool_infos, Mapping):
        return bool(tool_infos.get("tool_calling", False))
    if isinstance(tool_infos, Sequence) and not isinstance(tool_infos, (str, bytes)):
        return any(
            bool(item.get("tool_calling", False))
            for item in tool_infos
            if isinstance(item, Mapping)
        )
    return False


def _validate_provenance(value: Any, *, expected_model: str) -> None:
    required = (
        "policy_model",
        "tokenizer_id",
        "weights_version",
        "tokenizer_fingerprint",
        "chat_template_fingerprint",
        "actor",
    )
    if value is None or any(not hasattr(value, field) for field in required):
        raise ValueError("trainable trajectory requires complete Generation provenance fields")
    if value.policy_model != expected_model:
        raise ValueError(
            f"rollout policy model {value.policy_model!r} does not match {expected_model!r}"
        )
    if not isinstance(value.tokenizer_id, str) or not value.tokenizer_id.strip():
        raise ValueError("rollout provenance requires a tokenizer identity")


__all__ = [
    "LearningTrajectory",
    "LearningTrajectoryBatch",
    "LearningTurn",
    "LegacyVectorEnvironmentBatch",
    "ReasoningRolloutConsumer",
]
