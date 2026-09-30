"""Mobile proposals retain the same evidence gate and single-use lifetime."""

import pytest

from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload
from alphaapollo.common.execution.robotics import RobotAction
from alphaapollo.common.execution.tools.robotics.review import (
    ReviewedVLAControl,
    reviewed_control_specs,
)
from alphaapollo.common.generation.vla.result import VLAResult
from tests.common.execution.tools.test_review import Episode, Provider, assessment, call


class MobileProvider(Provider):
    def predict(self, request):
        self.calls.append(request)
        return VLAResult(
            tuple(
                RobotAction("continuous", {"values": [0.0] * 6 + [1.0, 0.1, 0.0, 0.2, 0.01, 1.0]})
                for _ in range(50)
            ),
            provider="fixture",
        )


def mobile_preview(actions):
    return {
        "kind": "mobile_commands",
        "frame": "robot_base",
        "limitations": "Controller inputs, not world targets or predicted object motion.",
        "steps": [
            {
                "arm_command": list(a.arguments["values"][:6]),
                "base_command": {"x": 0.1, "y": 0.0, "yaw": 0.2},
                "torso_command": 0.01,
                "gripper_closed": True,
                "base_mode": True,
            }
            for a in actions
        ],
    }


@pytest.fixture
def mobile():
    episode, provider = Episode(), MobileProvider()
    return (
        episode,
        provider,
        ReviewedVLAControl(provider, episode, "Original task", 50, mobile_preview),
    )


def body_args(proposal, *, used=0, intent="misaligned"):
    return dict(
        proposal_id=proposal["proposal_id"],
        episode_steps_used=used,
        steps=2,
        base_command={"x": 0.02, "y": 0.0, "yaw": 0.0},
        torso_command=0.01,
        gripper_closed=True,
        reason="Observed wrong approach; realign the base.",
        assessment=assessment(
            execution="not_started" if used == 0 else "progressing", intent=intent
        ),
    )


def propose(control):
    response, payload = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 0, payload
    return payload


def test_mobile_preview_is_public_without_inventing_world_targets(mobile):
    episode, provider, control = mobile
    response, payload = call(control, operation="propose", episode_steps_used=0)
    assert response.exit_code == 0
    shown = agent_tool_response_payload(response)["result"]["preview"]
    assert shown == payload["preview"]
    assert len(shown["steps"]) == 50
    assert "position" not in shown["steps"][0]
    assert episode.steps == 0
    assert provider.calls[0].instruction == "Original task"


def test_body_correction_consumes_proposal_and_requires_gate(mobile):
    episode, _, control = mobile
    proposal = propose(control)
    rejected, _ = call(control, "control_body", **body_args(proposal, intent="uncertain"))
    assert rejected.exit_code != 0 and episode.steps == 0
    response, result = call(control, "control_body", **body_args(proposal))
    assert response.exit_code == 0, result
    assert result["source"] == "gpt_body"
    assert result["discarded_proposal_steps"] == 50
    assert result["actions_executed"] == 2
    assert all(a.kind == "body_command" for a in episode.executed)
    assert all(a.arguments["gripper_closed"] is True for a in episode.executed)
    replay, _ = call(control, "control_body", **body_args(proposal, used=2))
    assert replay.exit_code != 0 and episode.steps == 2


def test_mobile_student_executes_exact_cached_native_prefix(mobile):
    episode, provider, control = mobile
    proposal = propose(control)
    response, result = call(
        control,
        operation="execute",
        proposal_id=proposal["proposal_id"],
        episode_steps_used=0,
        steps=3,
        assessment=assessment(),
        reason="Student is aligned",
    )
    assert response.exit_code == 0, result
    assert len(provider.calls) == 1 and episode.steps == 3
    assert [list(a.arguments["values"]) for a in episode.executed] == [
        a["values"] for a in proposal["candidate_actions"][:3]
    ]


def test_mobile_edit_rejected_without_consuming_then_eef_can_replace(mobile):
    episode, _, control = mobile
    proposal = propose(control)
    common = dict(
        proposal_id=proposal["proposal_id"],
        episode_steps_used=0,
        steps=1,
        assessment=assessment(intent="misaligned"),
        reason="Correct observed wrong approach",
    )
    response, _ = call(
        control,
        "control_arm",
        **common,
        mode="edit",
        delta_position=[0, 0, 0],
        delta_rotation_vector=[0, 0, 0],
        gripper="keep",
    )
    assert response.exit_code != 0 and episode.steps == 0
    response, payload = call(
        control,
        "control_arm",
        **common,
        mode="eef",
        position=[0.01, 0, 0],
        quaternion_xyzw=[0, 0, 0, 1],
        gripper_closed=False,
    )
    assert response.exit_code == 0, payload
    assert episode.executed[0].kind == "eef_pose"


def test_reviewed_body_grant_publishes_strict_gate_and_five_step_limit():
    assert {s.tool_id for s in reviewed_control_specs()} == {"control_arm", "vla_act"}
    body = next(s for s in reviewed_control_specs(body_control=True) if s.tool_id == "control_body")
    assert body.parameters["properties"]["steps"]["maximum"] == 5
    assert {"assessment", "proposal_id"} <= set(body.parameters["required"])


def test_uncertain_body_execution_poison_prevents_another_proposal(mobile):
    episode, provider, control = mobile
    proposal = propose(control)
    episode.uncertain = True
    response, payload = call(control, "control_body", **body_args(proposal))
    assert response.exit_code != 0
    assert payload["progress_uncertain"] is True
    response, _ = call(control, operation="propose", episode_steps_used=episode.steps)
    assert response.exit_code != 0
    assert len(provider.calls) == 1
