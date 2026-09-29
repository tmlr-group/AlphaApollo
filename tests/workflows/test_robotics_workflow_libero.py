"""Opt-in real LIBERO smoke for sequential native Workflow stages.

Run in the Robotics evaluator environment with LIBERO assets configured:
``ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1 python -m pytest -q -s
tests/workflows/test_robotics_workflow_libero.py``. Select the renderer and its
device explicitly before running. Model responses and VLA actions are scripted
fixtures; the simulator, rendering, Runtime, Workflow, and controller are real.
"""

from __future__ import annotations

import json
import os

import pytest

from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.execution.robotics import RobotAction, RobotTask
from alphaapollo.common.execution.robotics.backends import LiberoBackend
from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation
from alphaapollo.common.execution.tools.robotics import VLAResult
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation import GenerationResponse, ToolCall
from alphaapollo.common.generation.vla.adapters.libero_openpi import LIBERO_OPENPI_ACTION_LAYOUT
from alphaapollo.reasoning.robotics import EpisodeSpec, EpisodeValidity, run_robot_episode
from alphaapollo.reasoning.robotics.methods.agentic import (
    AgenticEvaluationMethod,
    WorkflowAgentEpisodeRunner,
)
from alphaapollo.reasoning.runtime import AlphaApolloAgentRuntime
from alphaapollo.workflows._robotics.workflow import RoboticsWorkflowRuntime
from alphaapollo.workflows.config import parse_workflow_config
from alphaapollo.workflows.records import Workflow

pytestmark = pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE") != "1",
    reason="requires an explicitly enabled real LIBERO simulator environment",
)


class _ObservedLiberoBackend(LiberoBackend):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_calls = 0
        self.close_calls = 0
        self.transitions = []

    def reset(self, task, context):
        self.reset_calls += 1
        return super().reset(task, context)

    def execute(self, action):
        transition = super().execute(action)
        self.transitions.append(transition)
        return transition

    def close(self):
        self.close_calls += 1
        super().close()


class _ScriptedPolicy:
    action_layout = LIBERO_OPENPI_ACTION_LAYOUT

    def __init__(self, backend):
        self.backend = backend
        self.observations = []
        self.steps_before_inference = []

    def infer(self, *, observation, prompt):
        # The next stage must consume the simulator's actual current state,
        # including the preceding stage's action, without another reset.
        assert observation == to_public_robot_observation(self.backend.observe())
        assert self.backend.close_calls == 0
        self.observations.append(observation)
        self.steps_before_inference.append(self.backend.steps_used)
        return VLAResult(
            actions=(
                RobotAction(kind="continuous", arguments={"values": [0.05, 0, 0, 0, 0, 0, -1]}),
            ),
            provider="scripted-smoke-fixture",
        )


class _ScriptedGeneration:
    def __init__(self):
        self.requests = []

    def generate_batch(self, requests):
        assert len(requests) == 1
        request = requests[0]
        self.requests.append(request)
        index = len(self.requests)
        assert index <= 3, "the shared episode budget must stop later generation"
        name = "finish" if index == 2 else "vla_act"
        arguments = (
            {"status": "failure", "summary": "First movement completed; the task is unfinished."}
            if name == "finish"
            else {"instruction": "Move slightly forward.", "max_actions": 1}
        )
        return [
            GenerationResponse(
                request_id=request.request_id,
                group_id=request.group_id,
                sample_id=request.sample_id,
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    ToolCall(id=f"call-{index}", name=name, arguments=json.dumps(arguments)),
                ),
            )
        ]


def _episode_spec(policy_horizon):
    name = "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"
    task = RobotTask(
        task_id="workflow-smoke-libero-spatial-3",
        benchmark="libero",
        instruction="pick up the black bowl on the cookie box and place it on the plate",
        environment_version="libero-8f1084e3132a39270c3a13ebe37270a43ece2a01",
        backend_metadata={
            "suite": "libero_spatial",
            "task_order_index": 0,
            "task_index": 3,
            "task_name": name,
            "problem_folder": "libero_spatial",
            "bddl_file": f"{name}.bddl",
            "init_states_file": f"{name}.pruned_init",
            "initial_state_count": 50,
            "protocol": "openpi",
            "action_format": "libero_7d",
            "source_revision": "8f1084e3132a39270c3a13ebe37270a43ece2a01",
        },
    )
    return EpisodeSpec(
        episode_id="workflow-libero-smoke",
        profile_id="constructed-workflow-smoke",
        profile_digest="smoke-only",
        suite="libero_spatial",
        task_uid=f"libero_spatial:3:{name}",
        task_index=3,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=0,
        simulator_seed_scope="task_environment",
        settling_action=RobotAction(
            kind="continuous", arguments={"values": [0, 0, 0, 0, 0, 0, -1]}
        ),
        settling_steps=1,
        prediction_horizon=1,
        replan_steps=1,
        policy_horizon=policy_horizon,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="0" * 64,
        driver_identity="scripted-workflow-smoke",
        task=task,
    )


@pytest.mark.parametrize(
    ("turn_budget", "policy_horizon", "expected_reason"),
    [(10, 2, "policy_horizon_exhausted"), (3, 10, "driver_stop:method_budget_exhausted")],
)
def test_real_libero_stages_share_state_budget_and_cleanup(
    tmp_path, monkeypatch, turn_budget, policy_horizon, expected_reason
):
    store = ArtifactStore(tmp_path / "artifacts")
    backend = _ObservedLiberoBackend(artifact_store=store, camera_height=256, camera_width=256)
    policy = _ScriptedPolicy(backend)
    generation = _ScriptedGeneration()
    runner = WorkflowAgentEpisodeRunner(
        adapter=policy,
        load_artifact=store.get,
        system_prompt="Run the configured simulator smoke Workflow.",
        prediction_horizon=1,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=None,
        runtime_max_turns=turn_budget,
        quarantine=lambda _error: None,
        tool_ids=("vla_act", "finish"),
    )
    workflow = Workflow.from_config(
        parse_workflow_config(
            {
                "version": 1,
                "name": "real-libero-stage-continuity",
                "roles": [
                    {
                        "id": "robot",
                        "target": "native",
                        "system_prompt": "Move once, then finish this stage.",
                        "tools": ["vla_act", "finish"],
                    }
                ],
                "steps": [
                    {"id": "first", "kind": "agent", "role": "robot"},
                    {"id": "second", "kind": "agent", "role": "robot"},
                    {"id": "must_not_run", "kind": "agent", "role": "robot", "output": True},
                ],
                "entry_step": "first",
                "transitions": [
                    {"source": "first", "target": "second"},
                    {"source": "second", "target": "must_not_run"},
                ],
            }
        )
    )
    native = AlphaApolloAgentRuntime(
        generation,
        model="scripted-smoke-fixture",
        environment_factory=runner.environment_factory,
        max_turns=4,
        tools=tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
    )
    runtime = RoboticsWorkflowRuntime(workflow, runner, {"native": native})
    runtime.bind_verifiers({})
    runner.bind_runtime(runtime)
    closed_environments = []
    close_environment = RobotEnvironment.close

    def record_close(environment):
        closed_environments.append(environment)
        close_environment(environment)

    monkeypatch.setattr(RobotEnvironment, "close", record_close)
    try:
        result = run_robot_episode(
            _episode_spec(policy_horizon), AgenticEvaluationMethod(runner), backend
        )
    finally:
        backend.close()

    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.terminal_reason == expected_reason
    assert result.policy_steps == 2
    assert backend.reset_calls == 1
    assert backend.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        backend.observe()
    assert len(closed_environments) == 1
    assert policy.steps_before_inference == [1, 2]  # One settling action, then stage one's action.
    assert policy.observations[0].proprioception != policy.observations[1].proprioception
    assert policy.observations[1] == to_public_robot_observation(backend.transitions[1].observation)
    assert len(generation.requests) == 3
    evidence = result.driver_attempts[0].decision.evidence["agent"]
    assert [stage["step_id"] for stage in evidence["workflow"]["stages"]] == ["first", "second"]
    assert sum(stage["turn_count"] for stage in evidence["workflow"]["stages"]) == 3
    print(
        json.dumps(
            {
                "renderer": os.environ.get("MUJOCO_GL"),
                "model": "scripted fixture; no model service",
                "validity": result.validity.value,
                "terminal_reason": result.terminal_reason,
                "reset_calls": backend.reset_calls,
                "stages": ["first", "second"],
                "policy_steps": result.policy_steps,
                "agent_turns": len(generation.requests),
                "backend_closed": backend.close_calls == 1,
                "environment_close_calls": len(closed_environments),
            }
        )
    )
