"""Proposal lifetime, evidence gate, and native-action accounting without a model or simulator."""

import json

import pytest

from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    PublicRobotProprioception,
    PublicRobotTransition,
    RobotAction,
    RobotEpisodeStatus,
)
from alphaapollo.common.execution.robotics.protocol import ROBOT_EPISODE_CAPABILITY
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.registry import ToolCatalog
from alphaapollo.common.execution.tools.robotics.review import (
    ReviewedVLAControl,
    reviewed_control_specs,
)
from alphaapollo.common.generation.vla.adapters.libero_openpi import (
    NATIVE_ACTION_CHUNK_SIZE as LIBERO_NATIVE_ACTION_CHUNK_SIZE,
)
from alphaapollo.common.generation.vla.result import VLAResult


class Episode:
    _alphaapollo_robot_episode_capability = ROBOT_EPISODE_CAPABILITY

    def __init__(self):
        self.steps = 0
        self.position = [0.0, 0.0, 0.0]
        self.executed = []
        self.finish_at = None
        self.uncertain = False

    def reset(self):
        raise AssertionError("reviewed control cannot reset")

    def observe(self):
        return PublicRobotObservation(
            proprioception=PublicRobotProprioception(
                end_effector_position_m=self.position,
                end_effector_quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
            )
        )

    def status(self):
        done = self.finish_at is not None and self.steps >= self.finish_at
        return RobotEpisodeStatus(
            done, False, True if done else None, "task_success" if done else None, self.steps
        )

    def execute(self, action):
        self.executed.append(action)
        self.steps += 1
        if self.uncertain:
            raise ConnectionError("ACK lost after movement")
        if action.kind == "eef_pose":
            self.position = list(action.arguments["position"])
        else:
            self.position[0] += 0.01
        return PublicRobotTransition(self.observe(), 1, self.status())

    def close(self):
        raise AssertionError("runtime owns episode")


class Provider:
    def __init__(self, horizon=20):
        self.calls = []
        self.horizon = horizon

    def predict(self, request):
        self.calls.append(request)
        return VLAResult(
            tuple(
                RobotAction(
                    kind="continuous",
                    arguments={"values": [0.1] * 7},
                    provenance={"secret": "provider-private"},
                )
                for _ in range(self.horizon)
            ),
            provider="fixture",
            metadata={"raw_private": "not-for-public-projection"},
        )


def preview(actions):
    return {
        "kind": "controller_targets",
        "frame": "world",
        "steps": [
            {
                "position": [0.01 * (index + 1), 0.0, 0.0],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "gripper_closed": True,
            }
            for index, _ in enumerate(actions)
        ],
        "limitations": "Nominal controller targets, not simulated object trajectories.",
    }


def assessment(*, execution="not_started", intent="aligned"):
    return {
        "task_progress": {
            "verified_completed": [],
            "currently_attempting": "reach object",
            "remaining": ["grasp", "place"],
        },
        "current_subgoal": "reach object",
        "execution_status": execution,
        "execution_evidence": "Visible object has not moved.",
        "expected_next_intent": "Reach the object.",
        "predicted_next_intent": "Move toward object.",
        "intent_status": intent,
        "intent_evidence": "The preview approaches the object.",
    }


@pytest.fixture
def setup():
    episode, provider = Episode(), Provider()
    poisoned = []
    control = ReviewedVLAControl(provider, episode, "Original Task!", 20, preview, poisoned.append)
    return episode, provider, control, poisoned


def call(control, tool="vla_act", *, context=None, **arguments):
    response = control.execute(
        ToolRequest(call_id="test", tool_id=tool, arguments=arguments),
        context or ExecutionContext(session_id="review-test"),
    )
    return response, json.loads(response.stdout)


def propose(control, steps=0):
    response, payload = call(control, operation="propose", episode_steps_used=steps)
    assert response.exit_code == 0, payload
    return payload["proposal_id"]


def execute(control, proposal_id, *, used=0, steps=3, **overrides):
    args = dict(
        operation="execute",
        proposal_id=proposal_id,
        episode_steps_used=used,
        steps=steps,
        assessment=assessment(execution="not_started" if used == 0 else "progressing"),
        reason="Follow the reviewed approach.",
    )
    args.update(overrides)
    return call(control, **args)


def test_schema_is_accepted_by_the_real_catalog():
    specs = reviewed_control_specs()
    catalog = ToolCatalog(specs)
    assert {spec.tool_id for spec in catalog.list_specs()} == {"control_arm", "vla_act"}


def test_propose_has_no_physics_and_execute_reuses_exact_cached_prefix(setup):
    episode, provider, control, _ = setup
    response, proposal = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 0
    assert episode.executed == []
    assert provider.calls[0].instruction == "Original Task!"
    assert provider.calls[0].max_actions == 20
    assert len(proposal["candidate_actions"]) == 20
    assert all(set(action) == {"kind", "values"} for action in proposal["candidate_actions"])
    assert "provider-private" not in json.dumps(proposal["candidate_actions"])
    assert proposal["review_protocol"] == "gpt6_vla_review_v1"
    response, output = execute(control, proposal["proposal_id"])
    assert response.exit_code == 0
    assert output["simulator_steps_executed"] == 3
    assert len(provider.calls) == 1
    assert all(action.kind == "continuous" for action in episode.executed)
    response, output = execute(control, proposal["proposal_id"], used=3)
    assert response.exit_code == 1
    assert "consumed" in output["error"]
    assert len(episode.executed) == 3


def test_no_discard_and_resample_while_a_live_proposal_exists(setup):
    _, provider, control, _ = setup
    propose(control)
    response, output = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 1
    assert "existing proposal" in output["error"]
    assert len(provider.calls) == 1


def test_validation_rejection_preserves_proposal(setup):
    episode, _, control, _ = setup
    identifier = propose(control)
    response, _ = execute(control, identifier, steps=16)
    assert response.exit_code == 1
    assert episode.steps == 0
    response, _ = execute(control, identifier, steps=1)
    assert response.exit_code == 0


def test_libero_native_ten_action_chunk_limits_execution_without_reinference():
    assert LIBERO_NATIVE_ACTION_CHUNK_SIZE == 10
    episode, provider = Episode(), Provider(horizon=LIBERO_NATIVE_ACTION_CHUNK_SIZE)
    original_predict = provider.predict
    predictions = []

    def predict(request):
        result = original_predict(request)
        predictions.append(result)
        return result

    provider.predict = predict
    control = ReviewedVLAControl(
        provider, episode, "Original Task!", LIBERO_NATIVE_ACTION_CHUNK_SIZE, preview
    )
    response, proposal = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 0
    assert provider.calls[0].max_actions == LIBERO_NATIVE_ACTION_CHUNK_SIZE
    assert len(proposal["candidate_actions"]) == LIBERO_NATIVE_ACTION_CHUNK_SIZE

    response, output = execute(control, proposal["proposal_id"], steps=15)
    assert response.exit_code == 1
    assert "1..10" in output["error"]
    assert episode.steps == 0
    assert episode.executed == []

    response, output = execute(control, proposal["proposal_id"], steps=10)
    assert response.exit_code == 0, output
    assert output["actions_executed"] == LIBERO_NATIVE_ACTION_CHUNK_SIZE
    assert len(provider.calls) == 1
    assert all(
        actual is predicted
        for actual, predicted in zip(episode.executed, predictions[0].actions, strict=True)
    )


@pytest.mark.parametrize("mutation", ["steps", "pose"])
def test_same_step_changed_observation_or_changed_step_invalidates_proposal(setup, mutation):
    episode, _, control, _ = setup
    identifier = propose(control)
    if mutation == "steps":
        episode.steps = 1
    else:
        episode.position[1] = 0.001
    response, output = execute(control, identifier, used=episode.steps)
    assert response.exit_code == 1
    assert "stale" in output["error"]
    assert episode.executed == []
    propose(control, episode.steps)


def test_horizon_mismatch_and_unsafe_preview_fail_before_physics(setup):
    episode, provider, control, _ = setup
    provider.horizon = 19
    response, output = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 1 and "horizon" in output["error"]
    provider.horizon = 20
    control.preview_actions = lambda actions: {**preview(actions), "hidden_state": [1]}
    response, _ = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 1
    assert episode.executed == []


def test_correction_requires_failure_or_misalignment_and_keeps_rejected_proposal(setup):
    episode, _, control, _ = setup
    identifier = propose(control)
    args = dict(
        proposal_id=identifier,
        episode_steps_used=0,
        mode="eef",
        steps=2,
        position=[0.02, 0.0, 0.0],
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        gripper_closed=True,
        reason="Correct direction.",
        assessment=assessment(intent="uncertain"),
    )
    response, output = call(control, "control_arm", **args)
    assert response.exit_code == 1 and "requires observed failure" in output["error"]
    assert episode.executed == []
    args["assessment"] = assessment(intent="misaligned")
    response, output = call(control, "control_arm", **args)
    assert response.exit_code == 0
    assert output["source"] == "gpt_eef"
    assert len(episode.executed) == 2


@pytest.mark.parametrize(
    ("execution_status", "intent_status"),
    [("failed", "aligned"), ("progressing", "misaligned")],
)
def test_upstream_gate_permits_but_does_not_force_takeover(setup, execution_status, intent_status):
    episode, _, control, _ = setup
    first = propose(control)
    response, _ = execute(control, first, steps=1)
    assert response.exit_code == 0
    identifier = propose(control, steps=1)
    response, output = execute(
        control,
        identifier,
        used=1,
        steps=1,
        assessment=assessment(execution=execution_status, intent=intent_status),
    )
    assert response.exit_code == 0, output
    assert output["source"] == "student"
    assert len(episode.executed) == 2


def test_edit_applies_world_offsets_and_gripper_to_each_nominal_target(setup):
    episode, provider, control, _ = setup
    identifier = propose(control)
    response, output = call(
        control,
        "control_arm",
        proposal_id=identifier,
        episode_steps_used=0,
        mode="edit",
        steps=3,
        delta_position=[0.0, 0.01, 0.0],
        delta_rotation_vector=[0.0, 0.0, 0.1],
        gripper="open",
        reason="Correct approach sideways.",
        assessment=assessment(intent="misaligned"),
    )
    assert response.exit_code == 0, output
    assert len(provider.calls) == 1
    assert [action.arguments["position"][0] for action in episode.executed] == [0.01, 0.02, 0.03]
    assert all(action.arguments["position"][1] == 0.01 for action in episode.executed)
    assert all(action.arguments["gripper_closed"] is False for action in episode.executed)
    assert episode.executed[0].arguments["quaternion_xyzw"][2] == pytest.approx(0.04997916927)


def test_edit_revalidates_against_actual_pose_before_each_step(setup):
    episode, _, control, _ = setup

    def jumps(actions):
        result = preview(actions)
        result["steps"][1]["position"] = [0.3, 0.0, 0.0]
        return result

    control.preview_actions = jumps
    identifier = propose(control)
    response, output = call(
        control,
        "control_arm",
        proposal_id=identifier,
        episode_steps_used=0,
        mode="edit",
        steps=2,
        delta_position=[0.0, 0.001, 0.0],
        delta_rotation_vector=[0.0, 0.0, 0.0],
        gripper="keep",
        reason="Follow corrected geometry.",
        assessment=assessment(intent="misaligned"),
    )
    assert response.exit_code == 1
    assert output["simulator_steps_executed"] == 1
    assert "progress_uncertain" not in output
    assert len(episode.executed) == 1
    response, _ = execute(control, identifier, used=1)
    assert response.exit_code == 1


def test_zero_edit_keeps_native_actions_even_when_nominal_targets_are_not_reached(setup):
    episode, _, control, _ = setup
    original = episode.execute

    def obstructed(action):
        transition = original(action)
        episode.position = [0.0, 0.0, 0.0]
        return transition

    episode.execute = obstructed

    def far_nominal(actions):
        result = preview(actions)
        for target in result["steps"]:
            target["position"][0] += 1.0
        return result

    control.preview_actions = far_nominal
    identifier = propose(control)
    response, output = call(
        control,
        "control_arm",
        proposal_id=identifier,
        episode_steps_used=0,
        mode="edit",
        steps=5,
        delta_position=[0.0, 0.0, 0.0],
        delta_rotation_vector=[0.0, 0.0, 0.0],
        gripper="keep",
        reason="Keep the student's self recovery.",
        assessment=assessment(intent="misaligned"),
    )
    assert response.exit_code == 0, output
    assert len(episode.executed) == 5
    assert all(action.kind == "continuous" for action in episode.executed)
    assert all(action.arguments["values"] == tuple([0.1] * 7) for action in episode.executed)
    assert output["discarded_proposal_steps"] == 15


def test_robot_fk_preview_preserves_its_explicit_semantics(setup):
    _, _, control, _ = setup
    control.preview_actions = lambda actions: {**preview(actions), "kind": "robot_fk"}
    response, payload = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 0
    assert payload["preview"]["kind"] == "robot_fk"


@pytest.mark.parametrize("horizon", [0, 51, True])
def test_invalid_horizon_rejected_at_construction(horizon):
    with pytest.raises(ValueError, match="prediction_horizon"):
        ReviewedVLAControl(Provider(), Episode(), "Task", horizon, preview)


def test_native_terminal_stops_prefix_without_extra_action(setup):
    episode, _, control, _ = setup
    episode.finish_at = 2
    identifier = propose(control)
    response, output = execute(control, identifier, steps=15)
    assert response.exit_code == 0
    assert output["actions_executed"] == 2
    assert len(episode.executed) == 2


def test_budget_clips_prefix_and_next_proposal_includes_previous_result(setup):
    episode, _, control, _ = setup
    identifier = propose(control)
    response, output = call(
        control,
        operation="execute",
        proposal_id=identifier,
        episode_steps_used=0,
        steps=10,
        assessment=assessment(),
        reason="Approach.",
        context=ExecutionContext(session_id="review-test", max_steps=2),
    )
    assert response.exit_code == 0 and output["actions_executed"] == 2
    response, proposal = call(control, operation="propose", episode_steps_used=2)
    assert response.exit_code == 0
    assert proposal["previous_result"]["actions_executed"] == 2
    assert episode.steps == 2


def test_lost_ack_poisoned_and_never_replayed(setup):
    episode, provider, control, poisoned = setup
    identifier = propose(control)
    episode.uncertain = True
    response, output = execute(control, identifier)
    assert response.exit_code == 1 and output["progress_uncertain"] is True
    assert "simulator_steps_executed" not in output
    assert len(poisoned) == 1
    response, _ = call(control, operation="propose", episode_steps_used=1)
    assert response.exit_code == 1
    assert len(provider.calls) == len(episode.executed) == 1


@pytest.mark.parametrize("extra", [{"instruction": "Rewrite"}, {"max_actions": 1}])
def test_no_model_instruction_override_or_unreviewed_execution(setup, extra):
    episode, provider, control, _ = setup
    response, _ = call(control, operation="propose", episode_steps_used=0, **extra)
    assert response.exit_code == 1
    assert episode.executed == provider.calls == []


def test_oversized_feedback_rejected_without_caching_or_execution(setup):
    episode, _, control, _ = setup
    control.preview_actions = lambda actions: {**preview(actions), "limitations": "x" * 66000}
    response, output = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 1
    assert "64 KiB" in output["error"]
    assert episode.executed == []


def test_inference_cannot_bind_to_a_changed_observation(setup):
    episode, provider, control, _ = setup
    original = provider.predict

    def predict(request):
        result = original(request)
        episode.position[0] = 0.001
        return result

    provider.predict = predict
    response, output = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 1
    assert "observation changed" in output["error"]
    assert episode.executed == []


def test_proposal_retains_generating_occurrence_across_consuming_requests(setup):
    from alphaapollo.common.execution.robotics.evidence import ExecutionJournal, execution_scope

    episode, _, control, _ = setup
    journal = ExecutionJournal("environment")
    with execution_scope(journal, "environment/request/1"):
        proposal_id = propose(control)
    assert not episode.executed
    with execution_scope(journal, "environment/request/2"):
        response, _ = execute(control, proposal_id, steps=1)
    assert response.exit_code == 0
    [action] = episode.executed
    provenance = action.to_dict()["provenance"]
    assert provenance["proposal_id"] == proposal_id
    assert provenance["inference_execution"]["occurrence_id"] == "environment/occurrence/2"
    assert provenance["chunk_index"] == 0
    rows = journal.snapshot()["occurrences"]
    assert [row["parent_id"] for row in rows] == [
        "environment/request/1",
        "environment/occurrence/1",
        "environment/request/2",
    ]
    assert rows[1]["input"]["instruction"] == "Original Task!"


def test_close_discards_a_live_proposal_without_closing_borrowed_resources(setup):
    episode, provider, control, _ = setup
    identifier = propose(control)

    control.close()

    response, output = execute(control, identifier)
    assert response.exit_code == 1
    assert "unknown or consumed proposal_id" in output["error"]
    assert episode.executed == []
    assert len(provider.calls) == 1


def test_expired_proposal_creation_reports_inference_and_does_not_cache(setup, monkeypatch):
    episode, provider, control, poisoned = setup
    clock = [0.0]
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.robotics.review.time.monotonic", lambda: clock[0]
    )
    predict = provider.predict

    def delayed_prediction(request):
        result = predict(request)
        clock[0] += 2
        return result

    provider.predict = delayed_prediction
    response, output = call(
        control,
        operation="propose",
        episode_steps_used=0,
        context=ExecutionContext(session_id="review-test", timeout_s=1),
    )
    assert response.exit_code != 0
    assert output["vla_inference_calls"] == 1
    assert output["inference_metadata"] == [{"raw_private": "not-for-public-projection"}]
    assert episode.executed == poisoned == []
    provider.predict = predict
    propose(control)
    assert len(provider.calls) == 2


def test_deadline_includes_validation_and_preserves_unstarted_proposal(setup, monkeypatch):
    episode, _, control, poisoned = setup
    identifier = propose(control)
    clock = [0.0]
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.robotics.review.time.monotonic", lambda: clock[0]
    )
    observe = episode.observe

    def slow_observation():
        clock[0] += 2
        return observe()

    episode.observe = slow_observation
    response, output = execute(
        control, identifier, context=ExecutionContext(session_id="review-test", timeout_s=1)
    )
    assert response.exit_code != 0
    assert "timed out before execution" in output["error"]
    assert output["actions_executed"] == 0
    assert "progress_uncertain" not in output
    assert episode.executed == poisoned == []
    episode.observe = observe
    response, _ = execute(control, identifier, steps=1)
    assert response.exit_code == 0


def test_deadline_after_confirmed_step_stops_and_records_partial_success(setup, monkeypatch):
    episode, _, control, poisoned = setup
    identifier = propose(control)
    clock = [0.0]
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.robotics.review.time.monotonic", lambda: clock[0]
    )
    native_execute = episode.execute

    def delayed_execution(action):
        result = native_execute(action)
        clock[0] += 2
        return result

    episode.execute = delayed_execution
    response, output = execute(
        control, identifier, context=ExecutionContext(session_id="review-test", timeout_s=1)
    )
    assert response.exit_code == 0
    assert output["actions_requested"] == 3
    assert output["actions_executed"] == 1
    assert output["discarded_proposal_steps"] == 19
    assert len(episode.executed) == 1
    assert poisoned == []
    response, proposal = call(control, operation="propose", episode_steps_used=1)
    assert response.exit_code == 0
    assert proposal["previous_result"] == {
        key: value
        for key, value in output.items()
        if key not in {"inference_metadata", "review_protocol"}
    }


@pytest.mark.parametrize("failure", ["lost_ack", "receipt_steps", "episode_steps"])
def test_unconfirmed_second_action_poison_omits_exact_counters(setup, failure):
    episode, provider, control, poisoned = setup
    identifier = propose(control)
    native_execute = episode.execute

    def inconsistent_execution(action):
        transition = native_execute(action)
        if episode.steps == 2:
            if failure == "lost_ack":
                raise ConnectionError("second ACK lost")
            if failure == "receipt_steps":
                return PublicRobotTransition(transition.observation, 2, episode.status())
            episode.steps += 1
        return transition

    episode.execute = inconsistent_execution
    response, output = execute(control, identifier)
    assert response.exit_code != 0
    assert output["progress_uncertain"] is True
    assert "simulator_steps_executed" not in output
    assert "actions_executed" not in output
    assert output["vla_inference_calls"] == 0
    assert (
        output["error"]
        == {
            "lost_ack": "second ACK lost",
            "receipt_steps": "reviewed control requires one native step per action",
            "episode_steps": "episode step accounting differs from confirmed reviewed actions",
        }[failure]
    )
    assert len(episode.executed) == 2
    assert len(poisoned) == 1
    response, _ = call(control, operation="propose", episode_steps_used=episode.steps)
    assert response.exit_code != 0
    assert len(provider.calls) == 1


def test_zero_edit_preserves_correction_labels_and_native_identity(setup):
    episode, provider, control, _ = setup
    predict = provider.predict
    predictions = []

    def capture_prediction(request):
        prediction = predict(request)
        predictions.append(prediction)
        return prediction

    provider.predict = capture_prediction
    identifier = propose(control)
    response, output = call(
        control,
        "control_arm",
        proposal_id=identifier,
        episode_steps_used=0,
        steps=2,
        mode="edit",
        delta_position=[0, 0, 0],
        delta_rotation_vector=[0, 0, 0],
        gripper="keep",
        reason="Keep native recovery.",
        assessment=assessment(intent="misaligned"),
    )
    assert response.exit_code == 0
    assert (output["mode"], output["source"], output["action_chunks"]) == ("edit", "gpt_eef", 0)
    assert output["discarded_proposal_steps"] == 18
    assert all(a is b for a, b in zip(episode.executed, predictions[0].actions[:2], strict=True))
