"""Deterministic semantic oracle for sequential rollout compatibility."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from alphaapollo.learning.rollout_contract import LearningTrajectoryBatch, RolloutBatch


@dataclass(frozen=True, slots=True)
class CompatibilityDifference:
    path: str
    expected: Any
    actual: Any


def compare_trajectory_batches(
    expected: LearningTrajectoryBatch,
    actual: LearningTrajectoryBatch,
) -> tuple[CompatibilityDifference, ...]:
    """Compare canonical trajectory semantics while ignoring timing only."""

    return _differences(
        _trajectory_semantics(expected),
        _trajectory_semantics(actual),
        path="trajectories",
    )


def compare_rollout_batches(
    expected: RolloutBatch,
    actual: RolloutBatch,
) -> tuple[CompatibilityDifference, ...]:
    """Compare deterministic tensor and non-tensor trainer input."""

    differences: list[CompatibilityDifference] = []
    differences.extend(_mapping_differences(expected.tensors, actual.tensors, "tensors"))
    differences.extend(
        _mapping_differences(expected.non_tensors, actual.non_tensors, "non_tensors")
    )
    differences.extend(
        _differences(dict(expected.meta_info), dict(actual.meta_info), path="meta_info")
    )
    return tuple(differences)


def compare_scheduled_rollouts(expected: Any, actual: Any) -> tuple[CompatibilityDifference, ...]:
    """Compare canonical trajectories, terminal outcomes, and group eligibility."""

    differences = list(
        _differences(
            _normalized_trajectory_semantics(expected.trajectories),
            _normalized_trajectory_semantics(actual.trajectories),
            path="trajectories",
        )
    )
    differences.extend(
        _differences(
            _normalized_outcomes(expected.outcomes),
            _normalized_outcomes(actual.outcomes),
            path="outcomes",
        )
    )
    differences.extend(
        _differences(
            _normalized_eligibility(expected.eligibility),
            _normalized_eligibility(actual.eligibility),
            path="eligibility",
        )
    )
    return tuple(differences)


def _trajectory_semantics(batch: LearningTrajectoryBatch) -> list[dict[str, Any]]:
    return [
        {
            "task_id": trajectory.task_id,
            "trajectory_id": trajectory.trajectory_id,
            "job_id": trajectory.job_id,
            "attempt_id": trajectory.attempt_id,
            "group_id": trajectory.group_id,
            "sample_id": trajectory.sample_id,
            "requested_weights_version": trajectory.requested_weights_version,
            "data_source": trajectory.data_source,
            "termination_reason": trajectory.termination_reason,
            "initial_observation": trajectory.initial_observation,
            "metadata": dict(trajectory.metadata),
            "initial_environment_metadata": dict(trajectory.initial_environment_metadata),
            "turns": [
                {
                    "index": turn.original_step_index,
                    "generated_text": turn.generated_text,
                    "reasoning_text": turn.reasoning_text,
                    "finish_reason": turn.finish_reason,
                    "tool_calls": turn.tool_calls,
                    "generation_usage": dict(turn.generation_usage),
                    "generation_metadata": dict(turn.generation_metadata),
                    "prompt_token_ids": turn.prompt_token_ids,
                    "response_token_ids": turn.response_token_ids,
                    "rollout_logprobs": turn.rollout_logprobs,
                    "executed_action": turn.executed_action,
                    "pre_action_observation": turn.pre_action_observation,
                    "raw_observation": turn.raw_observation,
                    "next_prompt": turn.next_prompt,
                    "reward": turn.raw_env_reward,
                    "environment_done": turn.environment_done,
                    "done": turn.done,
                    "terminal_success": turn.terminal_success,
                    "termination_reason": turn.termination_reason,
                    "response_format_valid": turn.response_format_valid,
                    "env_action_valid": turn.env_action_valid,
                    "environment_metadata": dict(turn.environment_metadata),
                    "provenance": turn.provenance,
                }
                for turn in trajectory.turns
            ],
        }
        for trajectory in batch.trajectories
    ]


def _normalized_trajectory_semantics(batch: LearningTrajectoryBatch) -> list[dict[str, Any]]:
    """Order completed trajectories by stable rollout identity."""

    return sorted(
        _trajectory_semantics(batch),
        key=lambda trajectory: (
            trajectory["group_id"],
            trajectory["sample_id"],
            trajectory["attempt_id"] or "",
            trajectory["trajectory_id"],
        ),
    )


def _outcome_semantics(outcome: Any) -> dict[str, Any]:
    failure = outcome.failure
    policy = outcome.observed_policy
    return {
        "job_id": outcome.attempt.job.job_id,
        "attempt_id": outcome.attempt.attempt_id,
        "trajectory_id": outcome.attempt.job.trajectory_id,
        "group_id": outcome.attempt.job.group_id,
        "sample_id": outcome.attempt.job.sample_id,
        "retry_count": outcome.attempt.retry_count,
        "superseded_attempt_id": outcome.attempt.superseded_attempt_id,
        "requested_weights_version": outcome.attempt.job.requested_weights_version,
        "status": outcome.status.value,
        "observed_policy": policy,
        "trajectory": (
            _trajectory_semantics(LearningTrajectoryBatch((outcome.trajectory,)))[0]
            if outcome.trajectory is not None
            else None
        ),
        "failure_scope": failure.scope.value if failure is not None else None,
        "failure_reason": failure.reason if failure is not None else None,
        "failure_stage": failure.stage if failure is not None else None,
    }


def _normalized_outcomes(outcomes: Sequence[Any]) -> list[dict[str, Any]]:
    """Order terminal outcomes by the stable attempt identity, not completion time."""

    return sorted(
        (_outcome_semantics(outcome) for outcome in outcomes),
        key=lambda outcome: (
            outcome["group_id"],
            outcome["sample_id"],
            outcome["attempt_id"],
        ),
    )


def _normalized_eligibility(values: Sequence[Any]) -> list[tuple[str, str, tuple[str, ...]]]:
    """Order group decisions by stable group identity, not completion time."""

    return sorted(
        ((item.group_id, item.decision.value, item.reasons) for item in values),
        key=lambda item: item[0],
    )


def _mapping_differences(
    expected: Mapping[str, Any], actual: Mapping[str, Any], path: str
) -> list[CompatibilityDifference]:
    differences: list[CompatibilityDifference] = []
    for key in sorted(set(expected) | set(actual)):
        if key not in expected or key not in actual:
            differences.append(
                CompatibilityDifference(
                    f"{path}.{key}",
                    expected.get(key, "<missing>"),
                    actual.get(key, "<missing>"),
                )
            )
            continue
        differences.extend(_differences(expected[key], actual[key], path=f"{path}.{key}"))
    return differences


def _differences(expected: Any, actual: Any, *, path: str) -> tuple[CompatibilityDifference, ...]:
    # Compare containers structurally before asking for equality: a dict/list
    # containing a multi-element Tensor has no scalar truth value.
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return tuple(_mapping_differences(expected, actual, path))
    if (
        isinstance(expected, Sequence)
        and isinstance(actual, Sequence)
        and not isinstance(expected, (str, bytes))
        and not isinstance(actual, (str, bytes))
        and len(expected) == len(actual)
    ):
        differences: list[CompatibilityDifference] = []
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            differences.extend(_differences(left, right, path=f"{path}[{index}]"))
        return tuple(differences)

    # Keep torch optional and support tensor dtypes (for example bfloat16) that
    # cannot be exposed directly through Tensor.numpy(). Preserve empty shapes.
    if hasattr(expected, "detach"):
        expected = np.asarray(expected.detach().cpu().tolist()).reshape(tuple(expected.shape))
    if hasattr(actual, "detach"):
        actual = np.asarray(actual.detach().cpu().tolist()).reshape(tuple(actual.shape))
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        left_array, right_array = np.asarray(expected), np.asarray(actual)
        if left_array.shape != right_array.shape:
            return (CompatibilityDifference(path, expected, actual),)
        if left_array.dtype.hasobject or right_array.dtype.hasobject:
            return _differences(left_array.tolist(), right_array.tolist(), path=path)
        equal = np.array_equal(left_array, right_array)
    else:
        try:
            equal = expected == actual
        except (TypeError, ValueError, RuntimeError):
            equal = False
        if isinstance(equal, np.ndarray):
            equal = bool(equal.all())
    if equal:
        return ()
    return (CompatibilityDifference(path, expected, actual),)


__all__ = [
    "CompatibilityDifference",
    "compare_rollout_batches",
    "compare_scheduled_rollouts",
    "compare_trajectory_batches",
]
