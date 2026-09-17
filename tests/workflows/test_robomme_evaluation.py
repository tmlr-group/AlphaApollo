"""Real RoboMME preparation consumers, controller, model bridge and Agent tools.

Only the physics scene and model computation are constructed CPU fixtures.
No real-model quality or simulator execution is claimed by these tests.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.common.environment.default import ExecutorToolBridge
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.execution.robotics import (
    BackendRobotEpisode,
    RobotAction,
    RobotObservation,
    to_public_robot_observation,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.common.execution.robotics.backends.robomme import RoboMMEBackend
from alphaapollo.common.execution.tools import ToolCatalog
from alphaapollo.common.execution.tools.robotics import (
    OBSERVATION_TOOL_SPECS,
    VLA_ACT_SPEC,
    RoboticsToolExecutor,
    VLAActTool,
)
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation import ToolCall
from alphaapollo.common.generation.vla.adapters.robomme import RoboMMEAdapter
from alphaapollo.reasoning.robotics.controller import (
    DriverDecision,
    EpisodeValidity,
    run_robot_episode,
)
from alphaapollo.reasoning.robotics.manifests import (
    build_episode_evidence_payload,
    project_episode_evidence,
    robot_episode_fingerprint,
)
from alphaapollo.reasoning.robotics.methods._agentic.vla_provider import AgenticVLAProvider
from alphaapollo.reasoning.robotics.methods.direct import DirectEvaluationMethod
from tests.common.environment.test_robot_environment import _tool_call
from tests.common.execution.robotics.test_robomme_backend import (
    Builder,
    Scene,
    benchmark,
    frames,
    task,
)
from tests.common.generation.vla.test_robomme import Policy
from tests.reasoning.robotics.test_controller import _spec, _transition

CANARY = "ORACLE-CANARY-DO-NOT-PUBLISH"
GOAL = "Pick the cube three times, then return it."


class EpisodeScene(Scene):
    def __init__(self, *, terminal="success", stop=17):
        super().__init__()
        self.initial = frames(40)
        self.initial["privileged_state"] = CANARY
        self.info.update(
            task_goal=[GOAL], simple_subgoal=CANARY, grounded_subgoal=CANARY, oracle=CANARY
        )
        self.terminal = terminal
        self.stop = stop

    def step(self, values):
        if len(self.actions) + 1 == self.stop:
            self.status = self.terminal
        observation, reward, terminated, truncated, info = super().step(values)
        index = 100 + len(self.actions) - 1
        observation["front_rgb_list"][0][:] = index
        observation["joint_state_list"][0][:] = index
        info["oracle"] = CANARY
        return observation, reward, terminated, truncated, info


def spec():
    return _spec(
        task=task(),
        suite="counting",
        task_uid="counting:0:PickXtimes",
        reset_seed=510000,
        simulator_seed_scope="episode",
        settling_steps=0,
        settling_action=RobotAction("continuous", {"values": [0.0] * 8}),
        prediction_horizon=20,
        replan_steps=16,
        policy_horizon=1301,
    )


@pytest.fixture
def assembled(tmp_path, monkeypatch):
    scene = EpisodeScene()
    store = ArtifactStore(tmp_path / "artifacts")
    backend = RoboMMEBackend(artifact_store=store, factory=benchmark(Builder(scene), monkeypatch))
    policy = Policy()
    adapter = RoboMMEAdapter(policy=policy, load_artifact=store.get)
    yield scene, store, backend, policy, adapter
    backend.close()


def evidence(result):
    payload = build_episode_evidence_payload(result, evaluator_identity="cpu-integration")
    projection = project_episode_evidence(
        payload, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
    )
    assert projection is not None
    assert projection.correct is result.correct
    return payload


def test_backend_adapter_controller_execute_20_prediction_16_prefix_and_v6(assembled):
    scene, _, backend, policy, adapter = assembled
    result = run_robot_episode(spec(), DirectEvaluationMethod(adapter), backend)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.correct is True and result.policy_steps == 17
    assert len(scene.actions) == 17
    assert [attempt.executed_actions for attempt in result.driver_attempts] == [16, 1]
    assert [len(attempt.decision.actions) for attempt in result.driver_attempts] == [20, 20]
    assert [len(attempt.request.observation.history) for attempt in result.driver_attempts] == [
        40,
        56,
    ]
    assert all(attempt.request.instruction == GOAL for attempt in result.driver_attempts)
    np.testing.assert_array_equal(np.asarray(scene.actions[:16]), policy.actions[:16])
    np.testing.assert_array_equal(scene.actions[16], policy.actions[0])
    buffers = [call for call in policy.calls if call.get("add_buffer")]
    assert [call["exec_start_idx"] for call in buffers] == [39, 0]
    np.testing.assert_array_equal(buffers[0]["state"][:, 0], np.arange(40))
    np.testing.assert_array_equal(buffers[1]["state"][:, 0], np.arange(100, 116))
    assert [call["prompt"] for call in policy.calls if "prompt" in call] == [GOAL, GOAL]
    assert CANARY not in repr(policy.calls)
    payload = evidence(result)
    assert payload["episode_evidence_schema_version"] == 6
    assert payload["episode"]["task"]["instruction"] != GOAL
    assert payload["reset"]["observation"]["state"]["instruction"] == GOAL
    assert [attempt["discarded_actions"] for attempt in payload["driver_attempts"]] == [4, 19]
    for version in (5, 7):
        invalid = copy.deepcopy(payload)
        invalid["episode_evidence_schema_version"] = version
        assert (
            project_episode_evidence(
                invalid, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
            )
            is None
        )
    invalid = copy.deepcopy(payload)
    invalid["driver_attempts"][0]["request"]["instruction"] = "stale prepared placeholder"
    assert (
        project_episode_evidence(
            invalid, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
        )
        is None
    )


def test_agent_tools_review_all_conditioning_frames_and_execute_the_same_model(assembled):
    scene, store, backend, policy, adapter = assembled
    checks = []

    class Agent:
        def run_episode(self, interaction):
            assert interaction.task.instruction == GOAL
            episode = BackendRobotEpisode(
                backend=interaction.attach_backend(),
                task=interaction.task,
                reset_context=interaction.reset_context,
            )
            provider = AgenticVLAProvider(
                adapter=adapter,
                prediction_horizon=20,
                replan_steps=16,
                remaining_policy_steps=lambda: interaction.remaining_policy_steps,
                poison=interaction.latch_fatal,
            )
            bridge = ExecutorToolBridge(
                RoboticsToolExecutor(
                    {
                        "vla_act": VLAActTool(
                            provider=provider,
                            episode=episode,
                            default_max_actions=16,
                            max_actions_limit=16,
                        )
                    }
                ),
                allowed_tool_ids=("vla_act",),
            )
            environment = RobotEnvironment(
                episode=episode,
                instruction=interaction.task.instruction,
                task_id=interaction.task.task_id,
                benchmark="robomme",
                tool_bridge=bridge,
                catalog=ToolCatalog((VLA_ACT_SPEC, *OBSERVATION_TOOL_SPECS)),
                finish_tool_id=None,
                max_turns=10,
                max_episode_steps=1301,
                load_artifact=store.get,
            )
            try:
                initial = environment.init(
                    EnvironmentContext(
                        session_id="agent-history",
                        actor="solver",
                        task_id=interaction.task.task_id,
                        user_prompt=GOAL,
                    )
                )
                assert GOAL in str(initial.observation) and CANARY not in str(initial.observation)
                listed = environment.step(_tool_call("review_history"))
                payload = json.loads(listed.observation)
                assert payload["tool"]["result"]["available_ids"] == list(range(40))
                assert interaction.policy_steps == 0
                arguments = {"observation_ids": [0, 7, 32, 39], "camera": "fixed_camera"}
                reviewed = environment.step(_tool_call("review_history", json.dumps(arguments)))
                assert reviewed.metadata["tool_response"]["exit_code"] == 0
                response = SimpleNamespace(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="review_history", arguments=json.dumps(arguments)),
                    ),
                )
                messages = environment.continuation_messages(response, reviewed)
                assert CANARY not in json.dumps(messages)
                blocks = messages[-1]["content"]
                assert sum(block["type"] == "image_url" for block in blocks) == 4
                assert [
                    frame["observation_id"]
                    for frame in json.loads(reviewed.observation)["tool"]["result"]["frames"]
                ] == [0, 7, 32, 39]
                inspected = environment.step(
                    _tool_call(
                        "inspect_image",
                        json.dumps(
                            {"observation_id": 0, "camera": "wrist_camera", "bbox": [0, 0, 1, 1]}
                        ),
                    )
                )
                assert inspected.metadata["tool_response"]["exit_code"] == 0
                assert not scene.actions
                first = environment.step(
                    _tool_call("vla_act", json.dumps({"instruction": GOAL, "max_actions": 16}))
                )
                assert not first.done and interaction.policy_steps == 16
                later = environment.step(_tool_call("review_history"))
                assert json.loads(later.observation)["tool"]["result"]["available_ids"] == list(
                    range(56)
                )
                last = environment.step(
                    _tool_call("vla_act", json.dumps({"instruction": GOAL, "max_actions": 16}))
                )
                assert last.done and last.success is True
                checks.extend(provider.evidence)
            finally:
                environment.close()
            return SimpleNamespace(termination_reason="completed", usage={}, evidence={})

    result = run_robot_episode(spec(), Agent(), backend)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.correct is True and result.policy_steps == 17
    assert [item["native_action_count"] for item in checks] == [20, 20]
    assert [item["exposed_action_count"] for item in checks] == [16, 16]
    assert [call["prompt"] for call in policy.calls if "prompt" in call] == [GOAL, GOAL]
    assert evidence(result)["episode_evidence_schema_version"] == 6


@pytest.mark.parametrize("terminal", ["fail", "timeout"])
@pytest.mark.parametrize("interactive", [False, True])
def test_official_terminal_failure_is_a_valid_unsuccessful_episode(
    assembled, terminal, interactive
):
    scene, _, backend, _, adapter = assembled
    scene.terminal = terminal

    class Interactive:
        def run_episode(self, interaction):
            for _ in range(scene.stop):
                interaction.execute_policy(RobotAction("continuous", {"values": [0.0] * 8}))
            return SimpleNamespace(termination_reason="completed", usage={}, evidence={})

    method = Interactive() if interactive else DirectEvaluationMethod(adapter)
    result = run_robot_episode(spec(), method, backend)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.correct is False and result.policy_steps == 17
    assert evidence(result)["episode_evidence_schema_version"] == 6


def test_public_history_projection_excludes_raw_oracle_fields(assembled):
    _, _, backend, _, _ = assembled
    episode_spec = spec()
    from alphaapollo.common.execution.robotics import EpisodeResetContext

    reset = backend.reset(
        episode_spec.task, EpisodeResetContext(episode_spec.episode_id, 0, 510000)
    )
    serialized = reset.observation.to_dict()
    raw = RobotObservation(
        state={
            **serialized["state"],
            "public_history": reset.observation.state["public_history"],
            "oracle": CANARY,
            "depth": CANARY,
        },
        artifact_refs=reset.observation.artifact_refs,
        backend_metadata=serialized["backend_metadata"],
    )
    public = to_public_robot_observation(raw)
    assert len(public.history) == 40 and public.exec_start_idx == 39
    assert CANARY not in repr(public)
    assert all(not frame.history for frame in public.history)
    assert public.history[-1].rgb_views == public.rgb_views
    assert public.history[-1].proprioception == public.proprioception


def test_existing_benchmark_keeps_v5_and_prepared_instruction():
    class Driver:
        def decide(self, request):
            assert request.instruction == "do task"
            return DriverDecision(actions=(RobotAction("move"), RobotAction("move")))

    backend = FakeBackend(
        initial_observation=RobotObservation(state={"instruction": "must not override"}),
        transitions=(_transition(1), _transition(2, success=True)),
    )
    try:
        result = run_robot_episode(_spec(), Driver(), backend)
        assert result.validity is EpisodeValidity.VALID and result.correct is True
        assert evidence(result)["episode_evidence_schema_version"] == 5
    finally:
        backend.close()


@pytest.mark.parametrize("corruption", ["history", "start", "episode", "instruction"])
def test_v6_evidence_rejects_changed_public_history_or_resolved_instruction(assembled, corruption):
    _, _, backend, _, adapter = assembled
    result = run_robot_episode(spec(), DirectEvaluationMethod(adapter), backend)
    payload = evidence(result)
    request = payload["driver_attempts"][0]["request"]
    if corruption == "history":
        payload["history"]["frames"][0]["state"][0] = 99
    elif corruption == "start":
        request["observation"]["exec_start_idx"] = 1
    elif corruption == "episode":
        request["observation"]["episode_id"] = "other"
    else:
        payload["reset"]["observation"]["state"].pop("instruction")
    assert (
        project_episode_evidence(
            payload, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
        )
        is None
    )


@pytest.mark.parametrize("corruption", ["success", "running", "reason", "horizon"])
def test_direct_v6_failure_requires_actual_matching_terminal_transition(assembled, corruption):
    scene, _, backend, _, adapter = assembled
    scene.terminal = "fail"
    result = run_robot_episode(spec(), DirectEvaluationMethod(adapter), backend)
    payload = evidence(result)
    if corruption == "horizon":
        payload["result"]["terminal_reason"] = "external_horizon"
    else:
        for transition in (
            payload["actions"][-1]["transition"],
            payload["action_attempts"][-1]["transition"],
        ):
            if corruption == "success":
                transition["success"] = True
            elif corruption == "running":
                transition["terminated"] = transition["truncated"] = False
            else:
                transition["termination_reason"] = "timeout"
    assert (
        project_episode_evidence(
            payload, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
        )
        is None
    )
