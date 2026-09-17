"""Constructed CPU fixtures exercise partition and evidence contracts, not a simulator."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError, replace

import pytest

from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.reasoning.robotics.controller import (
    DriverDecision,
    EpisodeFailureStage,
    EpisodeResult,
    EpisodeSpec,
    EpisodeValidity,
    run_robot_episode,
)
from alphaapollo.reasoning.robotics.manifests import (
    build_episode_evidence_payload,
    project_episode_result,
    robot_episode_fingerprint,
)
from alphaapollo.reasoning.robotics.sharding import EpisodePlan, merge, split


def _spec(index: int = 0) -> EpisodeSpec:
    return EpisodeSpec(
        episode_id=f"run:suite:{index:03d}:000",
        profile_id="profile-v1",
        profile_digest="a" * 64,
        suite="suite",
        task_uid=f"suite:{index}:task",
        task_index=index,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=index + 7,
        simulator_seed_scope="task_environment",
        settling_action=RobotAction(kind="settle"),
        settling_steps=1,
        prediction_horizon=2,
        replan_steps=1,
        policy_horizon=2,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="b" * 64,
        driver_identity="fake-v1",
        task=RobotTask(
            task_id=f"row-{index}",
            benchmark="libero",
            instruction="do task",
            environment_version="libero-v1",
        ),
    )


def _result(spec: EpisodeSpec) -> EpisodeResult:
    return EpisodeResult(
        spec=spec,
        validity=EpisodeValidity.SYSTEM_INVALID,
        outcome=None,
        failure_stage=EpisodeFailureStage.RESET,
        terminal_reason="reset_error",
        actions=(),
        action_attempts=(),
        driver_attempts=(),
        error="RuntimeError: reset failed",
    )


def _payload(spec: EpisodeSpec) -> dict:
    return build_episode_evidence_payload(_result(spec), evaluator_identity="evaluator-v1")


def _merge(plan: EpisodePlan, evidence: list, **changes: object) -> tuple:
    arguments = {"parent_digest": plan.digest, "evaluator_identity": "evaluator-v1"}
    arguments.update(changes)
    return merge(plan, evidence, **arguments)


def test_plan_freezes_input_and_uses_existing_fingerprints() -> None:
    specs = [_spec(), _spec(1)]
    plan = EpisodePlan(specs)
    specs.clear()
    assert len(plan.episodes) == 2
    expected = robot_episode_fingerprint(
        {
            "episode_plan_schema_version": 1,
            "episodes": [robot_episode_fingerprint(spec.to_dict()) for spec in plan.episodes],
        }
    )
    assert plan.digest == expected
    with pytest.raises(FrozenInstanceError):
        plan.episodes = ()
    assert EpisodePlan(tuple(reversed(plan.episodes))).digest != plan.digest
    changed = replace(plan.episodes[0], reset_seed=100)
    assert EpisodePlan((changed, plan.episodes[1])).digest != plan.digest


@pytest.mark.parametrize(
    "field,value",
    [
        ("profile_id", "another-profile"),
        ("profile_digest", "c" * 64),
        ("run_manifest_digest", "c" * 64),
        ("driver_identity", "another-method"),
        ("requested_scope", "formal"),
        ("simulator_seed_scope", "episode"),
    ],
)
def test_plan_refuses_mixed_experiments(field: str, value: object) -> None:
    with pytest.raises(ValueError, match="different experiment"):
        EpisodePlan((_spec(), replace(_spec(1), **{field: value})))


@pytest.mark.parametrize("episodes", [(), (_spec(), _spec())])
def test_plan_refuses_empty_or_duplicate_schedule(episodes: tuple) -> None:
    with pytest.raises(ValueError):
        EpisodePlan(episodes)


def test_external_assignments_preserve_specs_order_and_plan_digest() -> None:
    plan = EpisodePlan(tuple(_spec(index) for index in range(4)))
    ids = [spec.episode_id for spec in plan.episodes]
    digest = plan.digest
    groups = split(plan, ((ids[3], ids[1]), (), (ids[2], ids[0])))
    assert groups == (
        (plan.episodes[1], plan.episodes[3]),
        (),
        (plan.episodes[0], plan.episodes[2]),
    )
    assert groups[0][0] is plan.episodes[1]
    assert [spec.reset_seed for spec in groups[2]] == [7, 9]
    assert split(plan, (tuple(ids),)) == (plan.episodes,)
    assert plan.digest == digest


@pytest.mark.parametrize(
    "assignments,message",
    [
        ((), "at least one"),
        (((),), "missing"),
        ((("unknown",),), "unexpected"),
        ((("run:suite:000:000", "run:suite:000:000"),), "duplicate"),
    ],
)
def test_split_refuses_incomplete_or_duplicate_assignments(
    assignments: tuple, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        split(EpisodePlan((_spec(),)), assignments)


def test_split_requires_task_environment_continuity() -> None:
    first = _spec()
    second = replace(first, episode_id="run:suite:000:001", rollout_index=1, initial_state_index=1)
    plan = EpisodePlan((first, second))
    with pytest.raises(ValueError, match="cannot span workers"):
        split(plan, ((first.episode_id,), (second.episode_id,)))
    assert split(plan, ((second.episode_id, first.episode_id),)) == (plan.episodes,)
    independent = EpisodePlan(
        tuple(replace(spec, simulator_seed_scope="episode") for spec in plan.episodes)
    )
    assert split(independent, ((first.episode_id,), (second.episode_id,))) == (
        (independent.episodes[0],),
        (independent.episodes[1],),
    )


def test_merge_restores_parent_order_and_preserves_invalid_evidence() -> None:
    plan = EpisodePlan((_spec(), _spec(1)))
    payloads = [_payload(spec) for spec in reversed(plan.episodes)]
    original = copy.deepcopy(payloads)
    projections = _merge(plan, payloads)
    assert projections == tuple(project_episode_result(_result(spec)) for spec in plan.episodes)
    assert all(projection.correct is None for projection in projections)
    assert all(projection.validity == "SYSTEM_INVALID" for projection in projections)
    assert all(not projection.formal_scope for projection in projections)
    assert payloads == original


@pytest.mark.parametrize(
    "evidence,message",
    [
        ([], "missing result"),
        ([_payload(_spec()), _payload(_spec())], "duplicate result"),
        ([_payload(_spec(1))], "unexpected result"),
        ([{}], "no episode identity"),
        ([{"episode": {"episode_id": []}}], "unexpected result"),
    ],
)
def test_merge_refuses_incomplete_or_ambiguous_results(evidence: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _merge(EpisodePlan((_spec(),)), evidence)


@pytest.mark.parametrize(
    "field,value",
    [
        ("reset_seed", 999),
        ("initial_state_index", 99),
        ("profile_digest", "c" * 64),
        ("run_manifest_digest", "c" * 64),
        ("driver_identity", "other-method"),
        ("policy_horizon", 99),
        ("formal_scope", True),
    ],
)
def test_merge_refuses_changed_conditions_or_method(field: str, value: object) -> None:
    spec = _spec()
    evidence = _payload(spec)
    evidence["episode"][field] = value
    with pytest.raises(ValueError, match="mismatched identity"):
        _merge(EpisodePlan((spec,)), [evidence])


def test_merge_refuses_wrong_parent_evaluator_or_tampered_result() -> None:
    plan = EpisodePlan((_spec(),))
    evidence = _payload(plan.episodes[0])
    with pytest.raises(ValueError, match="parent plan digest"):
        _merge(plan, [evidence], parent_digest="0" * 64)
    with pytest.raises(ValueError, match="invalid evidence"):
        _merge(plan, [evidence], evaluator_identity="other-evaluator")
    evidence["result"]["correct"] = True
    with pytest.raises(ValueError, match="invalid evidence"):
        _merge(plan, [evidence])


class _Driver:
    def decide(self, request: object) -> DriverDecision:
        return DriverDecision(
            actions=(RobotAction(kind="move"), RobotAction(kind="move")),
            usage={"prompt_tokens": 11, "completion_tokens": 3},
        )


@pytest.mark.parametrize("success", [True, False])
def test_merge_preserves_controller_action_and_usage_projection(success: bool) -> None:
    spec = replace(_spec(), policy_horizon=1)
    backend = FakeBackend(
        initial_observation=RobotObservation(state={"step": 0}),
        transitions=(
            RobotTransition(
                observation=RobotObservation(state={"step": 1}),
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
            RobotTransition(
                observation=RobotObservation(state={"step": 2}),
                steps_used=2,
                terminated=success,
                truncated=False,
                success=True if success else None,
                termination_reason="task_success" if success else None,
            ),
        ),
    )
    result = run_robot_episode(spec, _Driver(), backend)
    backend.close()
    assert result.validity is EpisodeValidity.VALID
    evidence = build_episode_evidence_payload(result, evaluator_identity="evaluator-v1")
    (projection,) = _merge(EpisodePlan((spec,)), [evidence])
    assert projection == project_episode_result(result)
    assert projection.correct is success
    assert projection.policy_steps == 1
    assert projection.action_calls == 2
    assert projection.driver_calls == 1
    assert projection.prompt_tokens == 11
    assert projection.completion_tokens == 3
