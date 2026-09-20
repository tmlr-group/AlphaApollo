"""Scripted Codex decisions through the real socket, runtime and robot controller."""

import json
from collections import deque

import pytest

from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.reasoning.runtime.external.agents.codex_app_server import CodexAppServerSession
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime
from tests.common.environment.test_direct_pose_feedback import _environment, _ProprioEnv
from tests.common.execution.robotics.test_libero_backend import _task


def _latest_observation(workspace):
    records = (workspace / "observations/history.jsonl").read_text().splitlines()
    record = json.loads(records[-1])
    content = json.loads((workspace / record["record_path"]).read_text())["content"]
    for block in content:
        if block["type"] != "text":
            continue
        for fragment in block["text"].split("\n\n"):
            try:
                payload = json.loads(fragment)
            except ValueError:
                continue
            if isinstance(payload, dict) and isinstance(payload.get("content"), str):
                payload = json.loads(payload["content"])
            if isinstance(payload, dict) and "observation" in payload:
                return payload
    raise AssertionError("no model-visible robot observation in recall files")


@pytest.mark.parametrize("quota_after_first_action", [False, True])
def test_persistent_direct_episode_with_real_environment_and_public_recall(
    tmp_path, quota_after_first_action
):
    native = _ProprioEnv(succeeds_after=2)
    environment, _, _ = _environment(native=native, max_steps=5)
    transports = []

    class Transport:
        def __init__(self, argv, workspace, *, env=None):
            self.workspace = workspace
            self.requests = []
            self.turn = 0
            self.actions = 0
            self.messages = deque()
            self.closed = False
            transports.append(self)

        def request(self, method, params, timeout):
            self.requests.append((method, params))
            if method == "initialize":
                return {}
            if method == "config/read":
                return {"config": {}}
            if method == "thread/start":
                assert params["developerInstructions"] == "Independent direct policy prompt."
                assert params["ephemeral"] is False
                assert [tool["name"] for tool in params["dynamicTools"]] == ["control_arm"]
                return {
                    "thread": {"id": "same-episode"},
                    "model": "gpt-6-astra",
                    "reasoningEffort": "low",
                }
            assert method == "turn/start"
            assert params["threadId"] == "same-episode"
            self.turn += 1
            if self.turn == 1:
                # A model ending its response is not an episode completion.
                self.messages.extend(
                    [
                        {
                            "method": "item/completed",
                            "params": {
                                "threadId": "same-episode",
                                "turnId": "turn-1",
                                "item": {
                                    "type": "agentMessage",
                                    "id": "early",
                                    "text": "I will move.",
                                },
                            },
                        },
                        self._completed("completed"),
                    ]
                )
            else:
                assert self.turn == 2
                self._act_from_supplied_observation()
            return {"turn": {"id": f"turn-{self.turn}"}}

        def _completed(self, status):
            turn = {"id": f"turn-{self.turn}", "status": status}
            if status == "failed":
                turn["error"] = {"message": "quota exhausted"}
            return {
                "method": "turn/completed",
                "params": {"threadId": "same-episode", "turn": turn},
            }

        def _act_from_supplied_observation(self):
            observation = _latest_observation(self.workspace)
            proprio = observation["observation"]["proprio"]
            position = list(proprio["end_effector_position_m"])
            position[0] += 0.01
            self.messages.append(
                {
                    "id": f"rpc-{self.actions}",
                    "method": "item/tool/call",
                    "params": {
                        "threadId": "same-episode",
                        "turnId": f"turn-{self.turn}",
                        "callId": f"action-{self.actions}",
                        "tool": "control_arm",
                        "arguments": {
                            "position": position,
                            "quaternion_xyzw": proprio["end_effector_quaternion_xyzw"],
                            "gripper_closed": False,
                            "steps": 1,
                            "episode_steps_used": observation["episode_steps_used"],
                            "reason": "Small motion based on supplied measured pose.",
                        },
                    },
                }
            )

        def notify(self, method, params):
            assert method == "initialized"

        def reply(self, request_id, result):
            assert result["success"] is True
            self.actions += 1
            observation = _latest_observation(self.workspace)
            assert observation["episode_steps_used"] == self.actions
            if observation["environment_terminated"]:
                return
            if quota_after_first_action:
                self.messages.append(self._completed("failed"))
            else:
                self._act_from_supplied_observation()

        def next_message(self, timeout):
            return self.messages.popleft()

        def close(self):
            self.closed = True

    runtime = ExternalAgentRuntime(
        lambda: CodexAppServerSession(
            model="gpt-6-astra", tools=("control_arm",), transport_factory=Transport
        ),
        agent="codex_app_server",
        model="gpt-6-astra",
        workspace_root=tmp_path,
        keep_workspaces=True,
        environment_factory=lambda task: environment,
    )
    task = _task()
    try:
        result = runtime.run(
            AgentTask(
                task_id=task.task_id,
                system="Independent direct policy prompt.",
                prompt=task.instruction,
                tools=("control_arm",),
            )
        )
        transport = transports[0]
        assert transport.closed
        assert transport.turn == 2
        assert sum(method == "thread/start" for method, _ in transport.requests) == 1
        assert result.metadata["external"]["premature_turn_continuations"] == 1
        assert len(result.turns) == native.steps == (1 if quota_after_first_action else 2)
        assert len(native.actions) == native.steps
        if quota_after_first_action:
            assert result.termination_reason == "external_error"
            assert result.metadata["external"]["network_retries"] == 0
        else:
            assert result.turns[-1].environment_transition.success is True
            assert result.turns[-1].environment_transition.done
        records = (transport.workspace / "observations/history.jsonl").read_text().splitlines()
        assert len(records) == native.steps + 1
    finally:
        runtime.close()
