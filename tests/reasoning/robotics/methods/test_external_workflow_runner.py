"""Shared episodes through the production external Runtime and socket bridge."""

from __future__ import annotations

import json
import threading

import pytest

from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.generation import ToolCall
from alphaapollo.reasoning.robotics.methods.agentic import AgenticRunFailure
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalEvent,
    ExternalRunOutcome,
)
from tests.reasoning.robotics.methods.test_workflow_runner import (
    _Generation,
    _interaction,
    _runner,
    _Stages,
)


def _external_stages(runner, scripts, stages, tmp_path):
    remaining = iter(scripts)
    sessions = []
    payloads = []
    catalogs = []

    class Session:
        closed = False

        def __init__(self):
            sessions.append(self)

        def run(self, task, *, workspace, cancel=None):
            del cancel
            assert "Current stage instruction:" in task.prompt
            assert "private_marker" not in task.prompt
            bridge = EnvironmentSocketToolBridge(workspace / ENVIRONMENT_SOCKET_NAME)
            catalogs.append(tuple(spec.tool_id for spec in bridge.tool_specs()))
            actions, final_text, parallel = next(remaining)
            calls = []
            results = []
            events = []
            for index, (name, arguments) in enumerate(actions):
                call = ToolCall(id=f"call-{index}", name=name, arguments=json.dumps(arguments))
                result = bridge.dispatch(
                    {"id": call.id, "function": {"name": name, "arguments": arguments}},
                    None,
                ).observation_payload()
                payloads.append(result)
                generated = ExternalEvent(kind="tool_call", tool_call=call)
                observed = ExternalEvent(
                    kind="tool_result", content=json.dumps(result), call_id=call.id, tool_id=name
                )
                calls.append(generated)
                results.append(observed)
                events.extend((generated, observed))
            if parallel:
                events = calls + results
            if final_text:
                events.append(ExternalEvent(kind="message", content=final_text))
            return ExternalRunOutcome(final_text=final_text, events=tuple(events))

        def close(self):
            self.closed = True

    adapter = _Stages(runner, _Generation([]), stages)
    adapter.runtime = ExternalAgentRuntime(
        Session,
        agent="codex",
        model="scripted",
        environment_factory=runner.environment_factory,
        workspace_root=tmp_path,
        post_termination_grace_s=0,
    )
    runner.bind_runtime(adapter)
    return adapter, sessions, payloads, catalogs


def _act():
    return "vla_act", {"instruction": "put the cup away", "max_actions": 1}


def _finish():
    return "finish", {"status": "success", "summary": "phase ready"}


def test_external_finish_and_text_stages_share_episode_and_cleanup_once(tmp_path, monkeypatch):
    closed = []
    original_close = RobotEnvironment.close

    def close(environment):
        closed.append(environment)
        original_close(environment)

    monkeypatch.setattr(RobotEnvironment, "close", close)
    interaction, backend = _interaction(success_after=2)
    runner, policy = _runner()
    stages, sessions, _payloads, catalogs = _external_stages(
        runner,
        [([], "Plan one move.", False), ([_act(), _finish()], "", False), ([_act()], "", False)],
        [("plan", ()), ("execute", ("vla_act", "finish")), ("next", ("vla_act",))],
        tmp_path,
    )
    try:
        outcome = runner(interaction)
    finally:
        stages.runtime.close()

    assert backend.reset_calls == 1 and backend.close_calls == 0
    assert len(closed) == 1 and all(session.closed for session in sessions)
    assert len(policy.calls) == 2 and backend.success is True
    assert outcome.usage["environment_turns"] == 4
    assert catalogs == [(), ("vla_act", "finish"), ("vla_act",)]
    finish = stages.results[1].turns[-1].environment_transition
    assert finish.termination_reason == "final" and finish.success is None
    assert finish.metadata["workflow_stage"]["output_text"] == "phase ready"
    assert not finish.metadata["observation"]["environment_terminated"]


@pytest.mark.parametrize("success_after", [None, 1])
def test_external_parallel_calls_respect_actual_interaction_budget_and_oracle(
    tmp_path, success_after
):
    interaction, backend = _interaction(success_after=success_after)
    runner, policy = _runner(budget=2)
    stages, sessions, payloads, _catalogs = _external_stages(
        runner,
        [([_act(), _act(), _act()], "", True)],
        [("execute", ("vla_act",)), ("must_not_run", ())],
        tmp_path,
    )
    try:
        outcome = runner(interaction)
    finally:
        stages.runtime.close()

    expected = success_after or 2
    assert len(policy.calls) == expected
    assert len(stages.results) == len(sessions) == 1
    assert outcome.usage["environment_turns"] == expected
    assert outcome.usage["agent_turns"] == 1  # Several tools belong to one external generation.
    assert payloads[-1]["error"]["code"] == "environment_terminated"
    assert backend.close_calls == 0 and all(session.closed for session in sessions)
    if success_after is None:
        assert outcome.evidence["method_budget"] == {
            "kind": "environment_turns",
            "limit": 2,
            "used": 2,
            "exhausted": True,
        }
    else:
        assert backend.success is True


def test_external_catalog_and_dispatch_enforce_each_stage_grant(tmp_path):
    interaction, backend = _interaction()
    runner, policy = _runner(budget=6)
    stages, sessions, payloads, catalogs = _external_stages(
        runner,
        [([_act(), _finish()], "stage text", False)],
        [("review", ())],
        tmp_path,
    )
    try:
        outcome = runner(interaction)
    finally:
        stages.runtime.close()

    assert catalogs == [()]
    assert not policy.calls and interaction.policy_steps == 0
    assert backend.close_calls == 0 and all(session.closed for session in sessions)
    assert outcome.usage["environment_turns"] == 3
    for payload in payloads:
        assert payload["ok"] is False
        assert json.loads(payload["content"])["tool"]["status"] == "rejected"
    for turn in stages.results[0].turns[:2]:
        assert "output_text" not in turn.environment_transition.metadata.get("workflow_stage", {})


def test_external_timeout_defers_episode_cleanup_until_pending_call_finishes(tmp_path, monkeypatch):
    from alphaapollo.reasoning.runtime.external.bridge import environment_socket

    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    workers = []
    lifecycle = []
    original_step, original_close = RobotEnvironment.step, RobotEnvironment.close

    def step(environment, action, **kwargs):
        lifecycle.append("step_start")
        entered.set()
        assert release.wait(5)
        result = original_step(environment, action, **kwargs)
        lifecycle.append("step_end")
        return result

    def close(environment):
        lifecycle.append("close")
        original_close(environment)
        closed.set()

    class Session:
        def run(self, task, *, workspace):
            del task
            bridge = EnvironmentSocketToolBridge(workspace / ENVIRONMENT_SOCKET_NAME)
            worker = threading.Thread(
                target=lambda: bridge.dispatch(
                    {"id": "late", "function": {"name": "review_history", "arguments": {}}}, None
                )
            )
            workers.append(worker)
            worker.start()
            assert entered.wait(2)
            return ExternalRunOutcome(final_text="", termination_reason="timeout")

        def close(self):
            pass

    monkeypatch.setattr(environment_socket, "_CLOSE_TIMEOUT_S", 0.01)
    monkeypatch.setattr(RobotEnvironment, "step", step)
    monkeypatch.setattr(RobotEnvironment, "close", close)
    interaction, backend = _interaction()
    runner, _policy = _runner()
    stages = _Stages(runner, _Generation([]), [("review", ("review_history",))])
    stages.runtime = ExternalAgentRuntime(
        Session,
        agent="codex",
        model="scripted",
        environment_factory=runner.environment_factory,
        workspace_root=tmp_path,
    )
    runner.bind_runtime(stages)
    try:
        with pytest.raises(AgenticRunFailure, match="in-flight step"):
            runner(interaction)
        assert not closed.is_set()
    finally:
        release.set()
        for worker in workers:
            worker.join(2)
        stages.runtime.close()
    assert closed.wait(2)
    assert lifecycle == ["step_start", "step_end", "close"]
    assert backend.close_calls == 0
