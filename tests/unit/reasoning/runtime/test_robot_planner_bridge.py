"""Experimental planner transports still spend native budget on each inner call."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from alphaapollo.reasoning.agents.external.bridge.robot_planner import (
    PlannerReceipt,
    RobotPlannerBridge,
)


def action(name, **arguments):
    return {"id": "test-action", "function": {"name": name, "arguments": arguments}}


class Episode:
    def __init__(self):
        self.calls = []
        self.closed = False
        self.terminal = False
        self.ok = True
        self.started = Event()
        self.release = Event()
        self.release.set()

    def dispatch(self, request, context):
        self.calls.append(request["function"])
        self.started.set()
        assert self.release.wait(3)
        return PlannerReceipt(
            {
                "ok": True,
                "tool": {"ok": self.ok, "result": {"height": 3}},
                "environment_terminated": self.terminal,
            }
        )

    def close(self):
        self.closed = True
        self.release.set()


def experiment(mode):
    env = Episode()
    from alphaapollo.tool_execution.tools.base import ToolSpec

    specs = [ToolSpec(n, "fixture", {"type": "object"}) for n in ("back_project", "move_to")]
    return env, RobotPlannerBridge(env, specs, mode)


def test_policy_branches_on_actual_receipt_and_forwards_two_distinct_calls():
    env, bridge = experiment("policy")
    program = 'p = back_project(x=11)\nif p["height"] > 2:\n    move_to(z=p["height"] + 1)'
    receipt = bridge.dispatch(action("run_policy", program=program), None).observation_payload()
    assert receipt["ok"]
    assert env.calls == [
        {"name": "back_project", "arguments": {"x": 11}},
        {"name": "move_to", "arguments": {"z": 4}},
    ]
    assert len({item["id"] for item in receipt["calls"]}) == 2


@pytest.mark.parametrize(
    "tail",
    ["import math", "unknown()", 'open("abc")', "while True: pass", "p.height", "move_to(**p)"],
)
def test_policy_rejects_unsupported_program_before_motion(tail):
    env, bridge = experiment("policy")
    receipt = bridge.dispatch(action("run_policy", program="move_to(z=1)\n" + tail), None)
    assert not receipt.observation_payload()["ok"]
    assert not env.calls


@pytest.mark.parametrize("ok,terminal", [(False, False), (True, True)])
def test_policy_stops_on_inner_error_or_termination(ok, terminal):
    env, bridge = experiment("policy")
    env.ok, env.terminal = ok, terminal
    r = bridge.dispatch(action("run_policy", program="move_to(z=1)\nmove_to(z=2)"), None)
    assert r.observation_payload()["ok"] == ok
    assert len(env.calls) == 1


def test_policy_bounded_calls_and_arguments():
    env, bridge = experiment("policy")
    for program in (
        "move_to()\n" * 9,
        'a="x" * 5000\nmove_to(x=a)',
        "a=[1]\n" + "a=[a,a]\n" * 20 + "move_to(a=a)",
    ):
        assert not bridge.dispatch(action("run_policy", program=program), None).payload["ok"]
    assert not env.calls


def test_background_pending_result_is_owned_once_and_cannot_be_overtaken():
    env, bridge = experiment("background")
    env.release.clear()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            submitted = pool.submit(bridge.dispatch, action("move_to", z=4), None)
            try:
                assert submitted.result(timeout=1).payload["status"] == "submitted"
                assert env.started.wait(1)
                assert not bridge.dispatch(action("move_to", z=5), None).payload["ok"]
                assert not bridge.dispatch(action("back_project", x=9), None).payload["ok"]
            finally:
                env.release.set()
        assert bridge.dispatch(action("collect_action"), None).payload["tool"]["ok"]
        assert not bridge.dispatch(action("collect_action"), None).payload["ok"]
        assert len(env.calls) == 1
    finally:
        bridge.close()
    assert env.closed


def test_closing_outstanding_action_releases_bridge_without_replaying_it():
    env, bridge = experiment("background")
    env.release.clear()
    bridge.dispatch(action("move_to"), None)
    assert env.started.wait(1)
    bridge.close()
    assert env.closed and len(env.calls) == 1


@pytest.mark.parametrize("mode", ["policy", "background"])
def test_pi_environment_config_resolves_experiment_without_changing_grants(mode):
    from alphaapollo.workflows.config import ConfigError, ResourceConfig
    from alphaapollo.workflows.setup.runtime import (
        _external_session_options,
        _validate_external_runtime_resource,
    )

    options = {
        "agent": "pi",
        "model": "model",
        "tools": ["move_to"],
        "robot_planner_experiment": mode,
    }
    resource = ResourceConfig("external", options)
    _validate_external_runtime_resource(resource, where="robot")
    session = _external_session_options(
        resource, ("move_to",), where="robot", environment_backed=True
    )
    args = session["mcp_servers"]["alphaapollo"]["args"]
    assert args[args.index("--tools") + 1] == "move_to"
    assert args[-2:] == ["--robot-planner-experiment", mode]
    with pytest.raises(ConfigError, match="episode-owned"):
        _external_session_options(resource, ("move_to",), where="robot")
    with pytest.raises(ConfigError, match="motion grant"):
        _external_session_options(resource, ("bash",), where="robot", environment_backed=True)


def test_full_external_projection_preserves_control_turns_and_verifies_inner_ids():
    import json

    from alphacore.generation.base import ToolCall

    from alphaapollo.reasoning.agents.external.bridge.step_receipts import PlannerStepReceipts
    from alphaapollo.reasoning.agents.external_agent_runtime import (
        ExternalEvent,
        _bind_environment_transitions,
        _TurnDraft,
    )
    from alphaapollo.tool_execution.environments.base import EnvironmentTransition
    from alphaapollo.tool_execution.tools.base import ToolSpec

    spec = ToolSpec(
        "move_to", "fixture", {"type": "object", "properties": {"x": {"type": "number"}}}
    )

    def turn(name, arguments, payload, *, rejected=False):
        call = ToolCall("model-id", name, json.dumps(arguments))
        text = (
            f'Validation failed for tool "{name}": invalid x' if rejected else json.dumps(payload)
        )
        event = ExternalEvent(
            kind="tool_result",
            tool_id=name,
            call_id=call.id,
            failed=rejected,
            content=text,
            raw={"result": {"content": [{"type": "text", "text": text}]}},
        )
        return _TurnDraft(tool_calls=[call], observations=[event])

    def real(ref):
        return EnvironmentTransition(
            observation="actual",
            reward=0.0,
            done=False,
            metadata={"tool_request": {"tool_id": "move_to", "call_id": ref}},
        )

    def bind(mode, drafts, actual):
        return _bind_environment_transitions(
            drafts,
            actual,
            rejected_post_termination_calls=0,
            step_receipts=PlannerStepReceipts(mode, [spec]),
        )[1]

    rejected = turn("move_to", {"x": "invalid"}, {}, rejected=True)
    move = turn("move_to", {"x": 1}, {"ok": True})
    local, native = bind(None, [rejected, move], [real("native")])
    assert not local.metadata["external_environment"]["environment_stepped"]
    assert native.metadata["external_environment"]["environment_stepped"]
    with pytest.raises(RuntimeError):
        bind(None, [turn("move_to", {"x": 3}, {}, rejected=True)], [])
    submit = turn("move_to", {"x": 1}, {"status": "submitted", "action_id": "s"})
    collect = turn("collect_action", {}, {"ok": True, "collected_action_id": "s"})
    a, b = bind("background", [submit, collect], [real("s")])
    assert a.metadata["tool_request"]["call_id"] == "s"
    assert not b.metadata["external_environment"]["environment_stepped"]
    with pytest.raises(RuntimeError, match="collection"):
        bind("background", [collect], [])
    policy = turn(
        "run_policy",
        {},
        {"calls": [{"tool": "move_to", "id": "one"}, {"tool": "move_to", "id": "two"}]},
    )
    (both,) = bind("policy", [policy], [real("one"), real("two")])
    assert both.metadata["external_environment"]["aggregated_parallel_steps"] == 2
    with pytest.raises(RuntimeError, match="action ID"):
        bind("policy", [policy], [real("two"), real("one")])
    with pytest.raises(RuntimeError, match="without a matching"):
        bind(None, [rejected], [real("unreported")])
