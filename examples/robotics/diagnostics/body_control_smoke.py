"""Real RoboCasa actuator smoke; optionally exercise a vision/tool model too.

Run in the pinned RoboCasa runtime. This is an interface diagnostic, not a
kitchen-task success benchmark. The API key, when requested, is read from stdin
and never saved. All output goes under the explicit --output directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from alphaapollo.common.environment.robotics.projection import direct_pose_proprioception
from alphaapollo.common.execution.robotics import BackendRobotEpisode
from alphaapollo.common.execution.robotics.backends.robocasa import RoboCasaBackend
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotTask,
)
from alphaapollo.common.execution.robotics.sources import VERSIONS
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.robotics.control_arm import DirectPoseTool
from alphaapollo.common.execution.tools.robotics.control_body import DirectBodyTool
from alphaapollo.common.execution.workspace import ArtifactStore


def task() -> RobotTask:
    from vla_eval.benchmarks.robocasa365.benchmark import _task_horizon

    name = "DeliverStraw"
    return RobotTask(
        task_id="body-smoke-deliver-straw",
        benchmark="robocasa",
        instruction=name,
        environment_version=f"robocasa-{VERSIONS['robocasa']}+robosuite-{VERSIONS['robosuite']}",
        backend_metadata={
            "protocol": "openpi",
            "action_format": "robocasa365_12d",
            "task_name": name,
            "suite": "composite_seen",
            "split": "pretrain",
            "task_index": 0,
            "task_order_index": 0,
            "max_episode_steps": _task_horizon(name),
            "success_check_interval": 1,
            "source_revision": VERSIONS["robocasa"],
            "robosuite_revision": VERSIONS["robosuite"],
        },
    )


def deterministic(output: Path) -> None:
    store = ArtifactStore(output / "artifacts")
    backend = RoboCasaBackend(artifact_store=store)
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("body-smoke", 0, 7)
    )
    records = []
    try:
        episode.reset()
        tools = {"control_body": DirectBodyTool(episode), "control_arm": DirectPoseTool(episode)}
        for axis in ("x", "y", "yaw", "torso", "neutral", "arm"):
            before = direct_pose_proprioception(episode.observe())
            base = {key: 0.0 for key in ("x", "y", "yaw")}
            if axis in base:
                base[axis] = 0.05
            torso = 0.0
            if axis == "torso":
                lower, upper = before["torso_joint_limits_m"]
                torso = (
                    0.02 if before["torso_joint_positions_m"][0] < (lower + upper) / 2 else -0.02
                )
            name = "control_arm" if axis == "arm" else "control_body"
            arguments = {
                "gripper_closed": False,
                "steps": 5,
                "episode_steps_used": episode.status().episode_steps_used,
                "reason": f"bounded {axis} actuator diagnostic",
            }
            if name == "control_arm":
                arguments.update(
                    position=before["end_effector_position_m"],
                    quaternion_xyzw=before["end_effector_quaternion_xyzw"],
                )
            else:
                arguments.update(base_command=base, torso_command=torso)
            response = tools[name].execute(
                ToolRequest(call_id=axis, tool_id=name, arguments=arguments),
                ExecutionContext(session_id="body-smoke"),
            )
            after = direct_pose_proprioception(episode.observe())
            record = {
                "axis": axis,
                "arguments": arguments,
                "before": before,
                "after": after,
                "exit_code": response.exit_code,
                "result": json.loads(response.stdout),
            }
            records.append(record)
            (output / "deterministic.json").write_text(json.dumps(records, indent=2))
            print(json.dumps(record), flush=True)
            assert response.exit_code == 0, response.stdout
            if axis in ("x", "y"):
                assert (
                    np.linalg.norm(np.subtract(after["base_position_m"], before["base_position_m"]))
                    > 1e-5
                )
            elif axis == "yaw":
                from scipy.spatial.transform import Rotation

                previous = Rotation.from_quat(before["base_quaternion_xyzw"])
                current = Rotation.from_quat(after["base_quaternion_xyzw"])
                assert (current * previous.inv()).magnitude() > 1e-5
            elif axis == "torso":
                assert (
                    abs(after["torso_joint_positions_m"][0] - before["torso_joint_positions_m"][0])
                    > 1e-5
                )
        assert episode.status().episode_steps_used == 30
    finally:
        episode.close()


def model_smoke(output: Path, model: str, base_url: str) -> None:
    from alphaapollo.common.generation.backends.openai_compatible import (
        OpenAICompatibleGenerationBackend,
    )
    from alphaapollo.reasoning.robotics.controller import EpisodeSpec, run_robot_episode
    from alphaapollo.reasoning.robotics.methods.agentic import (
        AgenticEvaluationMethod,
        RuntimeAgentEpisodeRunner,
    )
    from alphaapollo.reasoning.runtime.alphaapollo_agent_runtime import AlphaApolloAgentRuntime

    key = sys.stdin.readline().strip()
    if not key:
        raise ValueError("model smoke requires an API key on stdin")
    store = ArtifactStore(output / "model-artifacts")
    robot_task = task()
    backend = RoboCasaBackend(artifact_store=store)
    runner = RuntimeAgentEpisodeRunner(
        adapter=None,
        load_artifact=store.get,
        system_prompt=(
            "This is a bounded actuator diagnostic inside a RoboCasa task, "
            "not a task-success evaluation. Use only supplied robot tools, RGB and "
            "measured proprioception. Perform one tool call per turn. "
            "First use control_body for a small local-base x movement (magnitude 0.05, 5 steps). "
            "Next use control_body with zero base command and a small torso increment "
            "toward the center of its measured limits (magnitude 0.02, 5 steps). "
            "Then use control_arm to hold the newly measured EEF world pose for 2 steps. "
            "Finally use control_body with all-zero body commands for 2 steps. "
            "Keep gripper_closed false. Copy the latest episode_steps_used every time, "
            "state visible/measured evidence in reason, and never claim kitchen task success."
        ),
        prediction_horizon=50,
        replan_steps=5,
        max_vla_actions=15,
        tool_timeout_s=60,
        runtime_max_turns=4,
        quarantine=None,
        tool_ids=("control_arm", "control_body"),
    )
    generation = OpenAICompatibleGenerationBackend(
        base_url=base_url,
        api_key=key,
        max_retries=0,
        timeout=120,
    )
    runtime = AlphaApolloAgentRuntime(
        generation,
        model=model,
        environment_factory=runner.environment_factory,
        max_turns=4,
        max_tokens=1024,
        temperature=0.0,
        tools=tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
        image_history_messages=1,
        provider_options={"extra_body": {"thinking": {"type": "disabled"}}},
    )
    runner.bind_runtime(runtime)
    spec = EpisodeSpec(
        episode_id="body-model-smoke",
        profile_id="body-diagnostic",
        profile_digest="0" * 64,
        suite="composite_seen",
        task_uid=robot_task.task_id,
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=7,
        simulator_seed_scope="task_environment",
        settling_action=RobotAction("continuous", {"values": [0.0] * 12}),
        settling_steps=0,
        prediction_horizon=50,
        replan_steps=5,
        policy_horizon=robot_task.backend_metadata["max_episode_steps"],
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="0" * 64,
        driver_identity="body-interface-smoke",
        task=robot_task,
    )
    try:
        result = run_robot_episode(spec, AgenticEvaluationMethod(runner), backend)
        summary = {
            "model": model,
            "validity": result.validity.value,
            "terminal_reason": result.terminal_reason,
            "policy_steps": result.policy_steps,
            "task_success": result.correct,
            "error": result.error,
            "action_kinds": [
                attempt.action.kind for attempt in result.action_attempts if attempt.action
            ],
        }
        (output / "model-summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)
        assert result.error is None, result.error
        assert result.policy_steps > 0
        assert {"body_command", "eef_pose"} <= set(summary["action_kinds"])
    finally:
        backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.model:
        model_smoke(args.output, args.model, args.base_url)
    else:
        deterministic(args.output)


if __name__ == "__main__":
    main()
