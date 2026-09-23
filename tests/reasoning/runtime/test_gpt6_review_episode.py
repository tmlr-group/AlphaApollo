"""Reviewed VLA proposals cross the real runtime/episode boundary intact."""

import json

import pytest

from alphaapollo.common.execution.robotics import PublicRobotObservation, RobotAction
from alphaapollo.common.execution.robotics.backends import LiberoBackend
from alphaapollo.common.execution.tools import ToolCatalog
from alphaapollo.common.execution.tools.robotics import PRIMITIVE_ACTION_LAYOUT
from alphaapollo.common.execution.tools.robotics.vla import VLAResult
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation import GenerationResponse, ToolCall
from alphaapollo.reasoning.robotics import EpisodeInteraction, RuntimeAgentEpisodeRunner
from alphaapollo.reasoning.runtime import AlphaApolloAgentRuntime
from tests.common.execution.robotics.test_hybrid_pose_vla import (
    _ImagePoseEnv,
    _latest_public_observation,
    _png,
    _run_hybrid,
    _ScriptedPlanner,
)
from tests.common.execution.robotics.test_libero_backend import _context, _Suite, _task

_PRIVATE_CANARY = "PRIVATE_PROVIDER_METADATA_CANARY"


def _image_urls(messages):
    return [
        block["image_url"]["url"]
        for message in messages
        if isinstance(message.get("content"), (list, tuple))
        for block in message["content"]
        if block.get("type") == "image_url"
    ]


def _assessment(execution_status, intent_status="aligned"):
    return {
        "task_progress": {
            "verified_completed": [],
            "currently_attempting": "approach the bowl",
            "remaining": ["grasp the bowl", "place the bowl on the plate"],
        },
        "current_subgoal": "approach the bowl",
        "execution_status": execution_status,
        "execution_evidence": "The latest camera pair and measured EEF pose are available.",
        "expected_next_intent": "continue approaching the bowl",
        "predicted_next_intent": "the nominal EEF targets continue the approach",
        "intent_status": intent_status,
        "intent_evidence": "Compare the proposed targets with the latest measured EEF pose.",
    }


class _FullHorizonAdapter:
    action_layout = PRIMITIVE_ACTION_LAYOUT

    def __init__(self):
        self.calls = []
        self.chunks = []

    def infer(self, *, observation, prompt):
        assert isinstance(observation, PublicRobotObservation)
        self.calls.append((observation, prompt))
        chunk = tuple(
            RobotAction(
                kind="continuous",
                arguments={"values": [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]},
                provenance={
                    "provider": "constructed-policy",
                    "inference": len(self.calls),
                    "action_index": index,
                    "private_canary": _PRIVATE_CANARY,
                },
            )
            for index in range(50)
        )
        self.chunks.append(chunk)
        return VLAResult(
            actions=chunk,
            provider="constructed-policy",
            model="fixture",
            metadata={"private_canary": _PRIVATE_CANARY},
        )


class _ReviewPlanner:
    """Every decision is based on the model-visible messages, never the env."""

    def __init__(self):
        self.observations = []
        self.messages = []
        self.proposal_ids = []

    def generate_batch(self, requests):
        assert len(requests) == 1
        request = requests[0]
        assert {tool["function"]["name"] for tool in request.tools} == {
            "control_arm",
            "vla_act",
        }
        assert _PRIVATE_CANARY not in json.dumps(request.messages)
        current = _latest_public_observation(request)
        self.observations.append(current)
        self.messages.append(request.messages)
        turn = len(self.observations)
        used = current["episode_steps_used"]
        tool = "vla_act"

        if turn in (1, 4, 7):
            arguments = {"operation": "propose", "episode_steps_used": used}
        elif turn in (2, 8):
            proposal = current["tool"]["result"]
            self.proposal_ids.append(proposal["proposal_id"])
            arguments = {
                "operation": "execute",
                "proposal_id": proposal["proposal_id"],
                "episode_steps_used": used,
                "steps": 2 if turn == 2 else 15,
                "assessment": _assessment("not_started" if turn == 2 else "recovered"),
                "reason": "The reviewed candidate aligns with the current approach.",
            }
        elif turn == 3:
            # Use a fresh step counter: this specifically tests consumed-ID rejection.
            arguments = {
                "operation": "execute",
                "proposal_id": self.proposal_ids[0],
                "episode_steps_used": used,
                "steps": 1,
                "assessment": _assessment("progressing"),
                "reason": "Attempting to replay a proposal that was already consumed.",
            }
        elif turn in (5, 6):
            tool = "control_arm"
            if turn == 5:
                self.proposal_ids.append(current["tool"]["result"]["proposal_id"])
            measured = current["observation"]["proprio"]
            target = list(measured["end_effector_position_m"])
            target[0] += 0.02
            arguments = {
                "mode": "eef",
                "proposal_id": self.proposal_ids[1],
                "episode_steps_used": used,
                "position": target,
                "quaternion_xyzw": measured["end_effector_quaternion_xyzw"],
                "gripper_closed": True,
                "steps": 1,
                "assessment": _assessment(
                    "uncertain" if turn == 5 else "failed",
                    "uncertain" if turn == 5 else "aligned",
                ),
                "reason": "Correct the approach using the latest measured EEF pose.",
            }
        else:
            pytest.fail(f"Unexpected planner turn {turn}")

        return [
            GenerationResponse(
                request_id=request.request_id,
                group_id=request.group_id,
                sample_id=request.sample_id,
                content="",
                tool_calls=(
                    ToolCall(id=f"review-{turn}", name=tool, arguments=json.dumps(arguments)),
                ),
            )
        ]


def test_reviewed_vla_switches_controls_without_replaying_or_leaking_provenance(tmp_path):
    env = _ImagePoseEnv(succeeds_after=6)
    store = ArtifactStore(tmp_path / "artifacts")
    backend = LiberoBackend(
        artifact_store=store,
        suite_loader=lambda *args: _Suite(),
        env_factory=lambda *args, **kwargs: env,
        image_encoder=_png,
    )
    task, context = _task(), _context()
    reset = backend.reset(task, context)
    interaction = EpisodeInteraction(
        backend=backend,
        task=task,
        reset_context=context,
        reset=reset,
        observation=reset.observation,
        policy_horizon=6,
    )
    adapter = _FullHorizonAdapter()
    planner = _ReviewPlanner()
    runner = RuntimeAgentEpisodeRunner(
        adapter=adapter,
        quarantine=lambda error: pytest.fail(f"Unexpected VLA quarantine: {error}"),
        load_artifact=store.get,
        system_prompt="Review each full candidate before executing or correcting it.",
        prediction_horizon=50,
        replan_steps=5,
        max_vla_actions=15,
        tool_timeout_s=None,
        runtime_max_turns=12,
        tool_ids=("control_arm", "vla_act"),
        image_frame="libero_policy",
        gpt6_review=True,
    )
    runtime = AlphaApolloAgentRuntime(
        planner,
        model="gpt-6-astra",
        environment_factory=runner.environment_factory,
        max_turns=12,
        tools=tuple(
            spec.to_openai_tool() for spec in ToolCatalog(runner.tool_specs()).list_specs()
        ),
    )
    runner.bind_runtime(runtime)
    try:
        outcome = runner(interaction)
    finally:
        backend.close()

    assert env.reset_calls == 1
    assert env.closed is True
    assert env.oracle_checks > 0
    assert len(env.actions) == interaction.policy_steps == 6
    assert interaction.remaining_policy_steps == 0
    assert interaction.success is True
    assert [obs["episode_steps_used"] for obs in planner.observations] == [0, 0, 2, 2, 2, 2, 3, 3]
    assert [obs["remaining_steps"] for obs in planner.observations] == [6, 6, 4, 4, 4, 4, 3, 3]

    images_by_turn = [_image_urls(messages) for messages in planner.messages]
    assert len(images_by_turn[0]) == 2
    for turn in (1, 4, 7):
        # A proposal advances no physics; keep its existing images in history.
        assert images_by_turn[turn] == images_by_turn[turn - 1]
    for turn in (2, 6):
        # Both student and EEF execution append two fresh camera observations.
        assert images_by_turn[turn][:-2] == images_by_turn[turn - 1]
        assert images_by_turn[turn][-2:] != images_by_turn[turn - 1][-2:]

    proposals = [planner.observations[index]["tool"]["result"] for index in (1, 4, 7)]
    assert len(set(planner.proposal_ids)) == 3
    for proposal in proposals:
        assert isinstance(proposal, dict)
        assert len(json.dumps(proposal).encode("utf-8")) > 1024
        assert proposal["phase"] == "proposed"
        assert proposal["simulator_steps_executed"] == 0
        assert len(proposal["candidate_actions"]) == 50
        assert all(set(action) == {"kind", "values"} for action in proposal["candidate_actions"])
        assert len(proposal["preview"]["steps"]) == 50
        assert proposal["preview"]["kind"] == "controller_targets"
        assert proposal["preview"]["frame"] == "world"
        assert proposal["preview"]["limitations"]
        assert "inference_metadata" not in proposal
    assert proposals[0]["previous_result"] is None
    assert proposals[1]["previous_result"]["source"] == "student"
    assert proposals[1]["previous_result"]["actions_executed"] == 2
    assert proposals[2]["previous_result"]["source"] == "gpt_eef"
    assert proposals[2]["previous_result"]["actions_executed"] == 1
    assert proposals[2]["previous_result"]["assessment"]["execution_status"] == "failed"

    replay_error = planner.observations[3]["tool"]
    assert replay_error["isError"] is True
    assert "consumed" in replay_error["error"]
    uncertain_error = planner.observations[5]["tool"]
    assert uncertain_error["isError"] is True
    assert "failure or misaligned intent" in uncertain_error["error"]

    assert len(adapter.calls) == 3
    assert [prompt for _, prompt in adapter.calls] == [task.instruction] * 3
    assert [
        observation.proprioception.end_effector_position_m[0] for observation, _ in adapter.calls
    ] == pytest.approx([0.0, 0.02, 0.03])
    assert [item.action.kind for item in interaction.actions] == [
        "continuous",
        "continuous",
        "eef_pose",
        "continuous",
        "continuous",
        "continuous",
    ]
    student_actions = [
        item.action for item in interaction.actions if item.action.kind == "continuous"
    ]
    expected_student = list(adapter.chunks[0][:2]) + list(adapter.chunks[2][:3])
    assert [(action.kind, action.arguments) for action in student_actions] == [
        (action.kind, action.arguments) for action in expected_student
    ]
    for action, expected in zip(student_actions, expected_student, strict=True):
        assert expected.provenance.items() <= action.provenance.items()
        assert action.provenance["inference_execution"]["occurrence_id"]
        assert action.provenance["proposal_id"]
    assert [action.provenance["inference"] for action in student_actions] == [1, 1, 3, 3, 3]
    assert _PRIVATE_CANARY not in json.dumps(planner.messages)
    evidence = outcome.evidence["vla_inferences"]
    assert len(evidence) == 3
    assert all(
        item["native_action_count"] == item["exposed_action_count"] == 50 for item in evidence
    )
    assert all(item["metadata"]["private_canary"] == _PRIVATE_CANARY for item in evidence)


def test_ordinary_vla_feedback_still_appends_camera_images(tmp_path, monkeypatch):
    messages = []
    original_generate = _ScriptedPlanner.generate_batch

    def capture_messages(self, requests):
        messages.append(requests[0].messages)
        return original_generate(self, requests)

    monkeypatch.setattr(_ScriptedPlanner, "generate_batch", capture_messages)
    env, interaction, planner, _, _ = _run_hybrid(
        tmp_path,
        horizon=3,
        succeeds_after=2,
        decisions=[("vla_act", 1), ("vla_act", 1)],
    )
    initial_images, post_vla_images = [_image_urls(turn) for turn in messages]
    assert len(initial_images) == 2
    assert len(post_vla_images) == 4
    assert post_vla_images[:2] == initial_images
    assert post_vla_images[-2:] != initial_images
    assert planner.observations[1]["episode_steps_used"] == 1
    assert len(env.actions) == interaction.policy_steps == 2
    assert interaction.success is True
