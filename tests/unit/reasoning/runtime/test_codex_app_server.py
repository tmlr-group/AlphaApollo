"""Protocol fixtures exercise host decisions without a paid model or simulator."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from functools import wraps
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents import environment_episode
from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.agents import codex_app_server as module
from alphaapollo.reasoning.agents.external.agents.codex_app_server import (
    CodexAppServerSession,
    _StdioTransport,
)
from alphaapollo.reasoning.agents.external_agent_runtime import _run_external_session
from alphaapollo.tool_execution.tools.base import ToolSpec


def tool_call(call_id="call-1", *, turn="turn-1", thread="thread-1", tool="control_arm"):
    return {
        "id": "rpc-" + call_id,
        "method": "item/tool/call",
        "params": {
            "threadId": thread,
            "turnId": turn,
            "callId": call_id,
            "tool": tool,
            "arguments": {"steps": 1},
        },
    }


def completed(turn="turn-1", *, status="completed", error=None):
    return {
        "method": "turn/completed",
        "params": {
            "threadId": "thread-1",
            "turn": {"id": turn, "status": status, "error": error},
        },
    }


class ScriptedTransport:
    def __init__(self, events=(), *, config=None, model="gpt-6-astra", effort="low"):
        self.events = deque(events)
        self.config = config or {}
        self.model, self.effort = model, effort
        self.requests, self.notifications, self.replies = [], [], []
        self.turns = 0
        self.closed = False

    def request(self, method, params, timeout):
        assert timeout > 0
        json.dumps(params)  # Scripted requests must obey the real wire contract.
        self.requests.append((method, params))
        if method == "initialize":
            return {}
        if method == "config/read":
            return {"config": self.config}
        if method == "thread/start":
            return {
                "thread": {"id": "thread-1"},
                "model": self.model,
                "reasoningEffort": self.effort,
            }
        assert method == "turn/start"
        self.turns += 1
        return {"turn": {"id": f"turn-{self.turns}"}}

    def notify(self, method, params):
        self.notifications.append((method, params))

    def reply(self, identifier, result):
        self.replies.append((identifier, result))

    def next_message(self, timeout):
        if self.events:
            item = self.events.popleft()
            if isinstance(item, Exception):
                raise item
            return item
        time.sleep(min(timeout, 0.005))
        raise TimeoutError("poll")

    def close(self):
        self.closed = True


class Result:
    def __init__(self, *, terminal=False, failed=False, uncertain=False, malformed=False):
        self.payload = {
            "ok": not failed,
            "content": json.dumps(
                {
                    "environment_terminated": terminal,
                    "next_action_required": not terminal,
                    "tool": {"progress_uncertain": uncertain},
                }
            ),
        }
        if malformed:
            self.payload = {"ok": False, "error": {"code": "socket_failure"}}

    def observation_payload(self):
        return self.payload

    def content_blocks(self):
        return [{"type": "text", "text": json.dumps(self.payload)}]


class Bridge:
    def __init__(self, results):
        self.results = deque(results)
        self.actions = []

    def tool_specs(self):
        return (
            ToolSpec(
                tool_id="control_arm",
                description="Move robot",
                parameters={
                    "type": "object",
                    "properties": {"steps": {"type": "integer"}},
                },
            ),
        )

    def dispatch(self, action, context):
        self.actions.append(action)
        value = self.results.popleft()
        if isinstance(value, Exception):
            raise value
        return value

    def close(self):
        pass


@pytest.fixture
def task():
    return AgentTask(
        task_id="episode",
        system="Choose actions from public RGB.",
        prompt="Put the bowl away",
        model="gpt-6-astra",
        tools=("control_arm",),
    )


def session(monkeypatch, transport, bridge, **kwargs):
    monkeypatch.setattr(module, "EnvironmentSocketToolBridge", lambda path, **options: bridge)
    return CodexAppServerSession(
        model="gpt-6-astra",
        tools=("control_arm",),
        transport_factory=lambda *args, **options: transport,
        **kwargs,
    )


def test_one_persistent_thread_dispatches_once_and_stops_at_native_terminal(
    monkeypatch, tmp_path, task
):
    transport = ScriptedTransport(
        [
            tool_call(),
            {
                "method": "item/completed",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "item": {"id": "call-1", "type": "dynamicToolCall"},
                },
            },
            tool_call("call-2"),
            tool_call("must-not-run"),
        ],
        config={"mcp_servers": {"old.server": {}}},
    )
    bridge = Bridge([Result(), Result(terminal=True)])
    agent = session(monkeypatch, transport, bridge)
    prompt = agent.prepare_initial_observation(
        [{"type": "text", "text": "original instruction"}], prompt="fallback", workspace=tmp_path
    )
    outcome = agent.run(replace(task, prompt=prompt), workspace=tmp_path)
    assert outcome.termination_reason == "final"
    assert len(bridge.actions) == 2
    assert [event.kind for event in outcome.events] == ["tool_call", "tool_result"] * 2
    assert [action["id"] for action in bridge.actions] == ["call-1", "call-2"]
    assert bridge.actions[0]["function"]["name"] == "control_arm"
    assert json.loads(bridge.actions[0]["function"]["arguments"]) == {"steps": 1}
    start = dict(transport.requests)["thread/start"]
    assert start["developerInstructions"] == task.system
    assert start["ephemeral"] is False
    assert start["allowProviderModelFallback"] is False
    assert start["dynamicTools"][0]["type"] == "function"
    assert start["config"]['mcp_servers."old.server".enabled'] is False
    assert start["config"]["project_doc_max_bytes"] == 0
    turn = dict(transport.requests)["turn/start"]
    assert sum(item.get("text") == "original instruction" for item in turn["input"]) == 1
    assert task.system not in json.dumps(turn)
    assert transport.turns == 1 and transport.closed
    assert len((tmp_path / "observations/history.jsonl").read_text().splitlines()) == 3


def test_tool_free_task_returns_text_without_continuing_the_episode(monkeypatch, tmp_path, task):
    transport = ScriptedTransport(
        [
            {
                "method": "item/completed",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "item": {"id": "plan", "type": "agentMessage", "text": "PLAN_OK"},
                },
            },
            completed(),
        ]
    )
    bridge = Bridge([])
    agent = session(monkeypatch, transport, bridge, max_continuations=0)
    outcome = agent.run(replace(task, tools=()), workspace=tmp_path)
    assert outcome.termination_reason == "final"
    assert outcome.final_text == "PLAN_OK"
    assert [event.content for event in outcome.events] == ["PLAN_OK"]
    assert outcome.provider_metadata["premature_turn_continuations"] == 0
    assert "environment_terminated" not in outcome.provider_metadata
    assert dict(transport.requests)["thread/start"]["dynamicTools"] == []
    assert transport.turns == 1 and transport.closed
    assert bridge.actions == []


def test_premature_completion_continues_same_thread(monkeypatch, tmp_path, task):
    transport = ScriptedTransport([completed(), tool_call(turn="turn-2")])
    agent = session(monkeypatch, transport, Bridge([Result(terminal=True)]))
    outcome = agent.run(task, workspace=tmp_path)
    assert outcome.termination_reason == "final"
    assert outcome.provider_metadata["premature_turn_continuations"] == 1
    assert [
        params["threadId"] for method, params in transport.requests if method == "turn/start"
    ] == ["thread-1"] * 2


@pytest.mark.parametrize("accepts_cancel", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_runtime_preserves_legacy_codex_run_override(
    monkeypatch, tmp_path, task, accepts_cancel, wrapped
):
    received_cancel = []

    class WorkspaceOnlySession(CodexAppServerSession):
        def run(self, task, *, workspace):
            return super().run(task, workspace=workspace)

    class CancelAwareSession(CodexAppServerSession):
        def run(self, task, *, workspace, cancel=None):
            received_cancel.append(cancel)
            return super().run(task, workspace=workspace, cancel=cancel)

    transport = ScriptedTransport([completed(), tool_call(turn="turn-2")])
    bridge = Bridge([Result(terminal=True)])
    closed_bridges = []
    monkeypatch.setattr(bridge, "close", lambda: closed_bridges.append(True))
    monkeypatch.setattr(module, "EnvironmentSocketToolBridge", lambda path, **options: bridge)
    session_type = CancelAwareSession if accepts_cancel else WorkspaceOnlySession
    if wrapped:
        legacy_run = session_type.run

        @wraps(legacy_run)
        def logged_run(self, *args, **kwargs):
            return legacy_run(self, *args, **kwargs)

        session_type.run = logged_run
    agent = session_type(
        model="gpt-6-astra",
        tools=("control_arm",),
        transport_factory=lambda *args, **options: transport,
    )
    cancelled = threading.Event()
    outcome = _run_external_session(agent, task, workspace=tmp_path, cancel=cancelled)

    assert outcome.termination_reason == "final"
    assert outcome.provider_metadata["premature_turn_continuations"] == 1
    assert outcome.provider_metadata["environment_terminated"] is True
    assert received_cancel == ([cancelled] if accepts_cancel else [])
    assert [event.kind for event in outcome.events] == ["tool_call", "tool_result"]
    assert [action["id"] for action in bridge.actions] == ["call-1"]
    assert sum(method == "thread/start" for method, _ in transport.requests) == 1
    assert [
        params["threadId"] for method, params in transport.requests if method == "turn/start"
    ] == ["thread-1"] * 2
    recalls = [
        json.loads(line)
        for line in (tmp_path / "observations/history.jsonl").read_text().splitlines()
    ]
    assert [record["observation_index"] for record in recalls] == [0, 1]
    initial = json.loads((tmp_path / recalls[0]["record_path"]).read_text())
    assert initial["content"] == [{"type": "text", "text": task.prompt}]
    assert transport.closed
    assert closed_bridges == [True]


def test_runtime_injects_episode_and_cancel_into_keyword_compatible_codex_override(
    monkeypatch, tmp_path, task
):
    received = []

    class KeywordSession(CodexAppServerSession):
        def run(self, task, *, workspace, **kwargs):
            received.append(dict(kwargs))
            return super().run(task, workspace=workspace, **kwargs)

    transport = ScriptedTransport([completed(), tool_call(turn="turn-2")])
    bridge = Bridge([Result(terminal=True)])
    monkeypatch.setattr(module, "EnvironmentSocketToolBridge", lambda path, **options: bridge)
    agent = KeywordSession(
        model="gpt-6-astra",
        tools=("control_arm",),
        transport_factory=lambda *args, **options: transport,
    )
    cancelled = threading.Event()
    outcome = _run_external_session(agent, task, workspace=tmp_path, cancel=cancelled)

    assert len(received) == 1
    assert set(received[0]) == {"episode", "cancel"}
    assert received[0]["cancel"] is cancelled
    episode = received[0]["episode"]
    assert isinstance(episode, environment_episode.EnvironmentEpisode)
    assert episode.workspace == tmp_path.resolve()
    assert episode.tools == task.tools
    assert episode.metadata["premature_turn_continuations"] == 1
    assert episode.metadata["environment_terminated"] is True
    assert outcome.termination_reason == "final"
    assert len((tmp_path / "observations/history.jsonl").read_text().splitlines()) == 2
    assert len(bridge.actions) == 1
    assert transport.turns == 2 and transport.closed


def test_final_runtime_memory_suffix_and_initial_image_are_delivered_once(
    monkeypatch, tmp_path, task
):
    transport = ScriptedTransport([tool_call()])
    agent = session(monkeypatch, transport, Bridge([Result(terminal=True)]))
    image = {"type": "image", "mimeType": "image/png", "data": "aW1hZ2U="}
    prompt = agent.prepare_initial_observation(
        [{"type": "text", "text": "original instruction"}, image],
        prompt="unused fallback",
        workspace=tmp_path,
    )
    suffix = "\n<agent_memory_context>authorized episode note</agent_memory_context>"
    outcome = agent.run(replace(task, prompt=prompt + suffix), workspace=tmp_path)
    assert outcome.termination_reason == "final"
    items = dict(transport.requests)["turn/start"]["input"]
    assert sum(item.get("text") == prompt + suffix for item in items) == 1
    assert [item for item in items if item["type"] == "image"] == [
        {"type": "image", "url": "data:image/png;base64,aW1hZ2U="}
    ]
    record = json.loads((tmp_path / "observations/000000/observation.json").read_text())
    assert record["content"][0]["text"] == prompt + suffix


def test_usage_is_last_cumulative_snapshot_not_sum(monkeypatch, tmp_path, task):
    notices = [
        {
            "method": "thread/tokenUsage/updated",
            "params": {
                "threadId": "thread-1",
                "turnId": "turn-1",
                "tokenUsage": {"total": {"inputTokens": total, "outputTokens": 3}},
            },
        }
        for total in (10, 20)
    ]
    transport = ScriptedTransport([*notices, tool_call()])
    outcome = session(monkeypatch, transport, Bridge([Result(terminal=True)])).run(
        task, workspace=tmp_path
    )
    assert outcome.usage == {"inputTokens": 20, "outputTokens": 3}


def test_repeated_early_finish_is_external_error(monkeypatch, tmp_path, task):
    transport = ScriptedTransport([completed(), completed("turn-2"), completed("turn-3")])
    outcome = session(monkeypatch, transport, Bridge([])).run(task, workspace=tmp_path)
    assert outcome.termination_reason == "external_error"
    assert "unfinished" in outcome.provider_metadata["error"]
    assert transport.turns == 3


@pytest.mark.parametrize(
    "error,retry",
    [
        ("connection reset", True),
        ("quota exceeded", False),
        ("unauthorized", False),
        ("usage limit reached", False),
    ],
)
def test_only_failed_transient_model_turns_retry(monkeypatch, tmp_path, task, error, retry):
    monkeypatch.setattr(environment_episode, "_NETWORK_RETRY_DELAYS", (0, 0, 0))
    transport = ScriptedTransport(
        [completed(status="failed", error={"message": error}), tool_call(turn="turn-2")]
    )
    bridge = Bridge([Result(terminal=True)])
    outcome = session(monkeypatch, transport, bridge).run(task, workspace=tmp_path)
    assert outcome.termination_reason == ("final" if retry else "external_error")
    assert len(bridge.actions) == int(retry)
    assert outcome.provider_metadata["network_retries"] == int(retry)


@pytest.mark.parametrize(
    "bad_call",
    [
        tool_call(thread="other"),
        tool_call(turn="other"),
        tool_call(tool="secret_tool"),
        {"id": 2, "method": "item/commandExecution/requestApproval", "params": {}},
    ],
)
def test_unknown_stale_or_approval_requests_never_reach_environment(
    monkeypatch, tmp_path, task, bad_call
):
    bridge = Bridge([])
    outcome = session(monkeypatch, ScriptedTransport([bad_call]), bridge).run(
        task, workspace=tmp_path
    )
    assert outcome.termination_reason == "external_error"
    assert bridge.actions == [] and outcome.events == ()


def test_duplicate_call_id_does_not_repeat_physics(monkeypatch, tmp_path, task):
    bridge = Bridge([Result()])
    outcome = session(monkeypatch, ScriptedTransport([tool_call(), tool_call()]), bridge).run(
        task, workspace=tmp_path
    )
    assert outcome.termination_reason == "external_error"
    assert len(bridge.actions) == 1
    assert len(outcome.events) == 2


@pytest.mark.parametrize(
    "result",
    [
        Result(uncertain=True, failed=True),
        Result(malformed=True),
        OSError("uncertain environment socket"),
    ],
)
def test_uncertain_action_never_retried(monkeypatch, tmp_path, task, result):
    transport = ScriptedTransport([tool_call(), tool_call("second")])
    bridge = Bridge([result])
    outcome = session(monkeypatch, transport, bridge).run(task, workspace=tmp_path)
    assert outcome.termination_reason == "external_error"
    assert len(bridge.actions) == 1 and transport.turns == 1


@pytest.mark.parametrize("uncertain", [False, True])
@pytest.mark.parametrize("reply_fails", [False, True])
def test_terminal_reporting_waits_for_reply_and_certain_progress(
    monkeypatch, tmp_path, task, uncertain, reply_fails
):
    transport = ScriptedTransport([tool_call(), tool_call("second")])
    result = Result(terminal=True, uncertain=uncertain, failed=uncertain)
    bridge = Bridge([result])
    agent = session(monkeypatch, transport, bridge)
    episode = environment_episode.EnvironmentEpisode(tmp_path, task.tools, agent.episode_options)
    reply = transport.reply

    def acknowledge(identifier, response):
        assert "environment_terminated" not in episode.metadata
        reply(identifier, response)
        if reply_fails:
            raise OSError("tool reply failed")

    monkeypatch.setattr(transport, "reply", acknowledge)
    outcome = agent.run(task, workspace=tmp_path, episode=episode)

    assert len(transport.replies) == 1
    assert transport.replies[0][1]["success"] is not uncertain
    assert len(bridge.actions) == 1 and transport.turns == 1
    assert [event.kind for event in outcome.events] == ["tool_call", "tool_result"]
    assert json.loads(outcome.events[1].content) == result.payload
    assert len((tmp_path / "observations/history.jsonl").read_text().splitlines()) == 2
    if reply_fails or uncertain:
        assert outcome.termination_reason == "external_error"
        assert "environment_terminated" not in outcome.provider_metadata
        assert ("tool reply failed" if reply_fails else "progress is uncertain") in (
            outcome.provider_metadata["error"]
        )
    else:
        assert outcome.termination_reason == "final"
        assert outcome.provider_metadata["environment_terminated"] is True
    assert transport.closed


def test_preexecution_rejection_can_be_corrected(monkeypatch, tmp_path, task):
    transport = ScriptedTransport([tool_call(), tool_call("corrected")])
    outcome = session(
        monkeypatch, transport, Bridge([Result(failed=True), Result(terminal=True)])
    ).run(task, workspace=tmp_path)
    assert outcome.termination_reason == "final"
    assert transport.replies[0][1]["success"] is False
    assert len(outcome.events) == 4


def test_native_tools_are_metadata_not_environment_transitions(monkeypatch, tmp_path, task):
    item = {"id": "shell-1", "type": "commandExecution", "command": "pwd"}
    transport = ScriptedTransport(
        [
            {
                "method": "item/completed",
                "params": {
                    "threadId": "thread-1",
                    "turnId": "turn-1",
                    "item": item,
                },
            },
            tool_call(),
        ]
    )
    outcome = session(monkeypatch, transport, Bridge([Result(terminal=True)])).run(
        task, workspace=tmp_path
    )
    assert len(outcome.events) == 2
    assert outcome.provider_metadata["external_tool_events"] == [item]


def test_model_mismatch_stops_before_first_turn(monkeypatch, tmp_path, task):
    transport = ScriptedTransport(model="another-model")
    outcome = session(monkeypatch, transport, Bridge([])).run(task, workspace=tmp_path)
    assert outcome.termination_reason == "external_error" and transport.turns == 0


def test_timeout_and_cancellation_close_transport(monkeypatch, tmp_path, task):
    transport = ScriptedTransport()
    outcome = session(monkeypatch, transport, Bridge([]), timeout_s=0.03).run(
        task, workspace=tmp_path
    )
    assert outcome.termination_reason == "timeout" and transport.closed
    other = tmp_path / "cancel"
    other.mkdir()
    cancel = threading.Event()
    transport = ScriptedTransport()

    def cancel_owned_transport(timeout):
        cancel.set()
        raise TimeoutError("poll")

    monkeypatch.setattr(transport, "next_message", cancel_owned_transport)
    outcome = session(monkeypatch, transport, Bridge([])).run(task, workspace=other, cancel=cancel)
    assert outcome.termination_reason == "cancelled" and transport.closed
    assert transport.turns == 1, "Cancellation must happen after the transport is owned"


def test_app_server_preserves_its_finite_deadline_requirement():
    with pytest.raises(ValueError, match="timeout_s"):
        CodexAppServerSession(model="gpt-6-astra", tools=("control_arm",), timeout_s=None)


@pytest.mark.parametrize("payload_size", [1, 256 * 1024])
def test_real_stdio_transport_json_rpc_and_process_cleanup(tmp_path, payload_size):
    code = """
import json, sys
for line in sys.stdin:
    call = json.loads(line)
    if 'id' in call:
        notice = {'method':'thread/started','params':{'thread':{'id':'t'}}}
        reply = {'id':call['id'],'result':{'echo':call['params']}}
        print(json.dumps(notice), flush=True)
        print(json.dumps(reply), flush=True)
"""
    transport = _StdioTransport([sys.executable, "-u", "-c", code], tmp_path)
    try:
        params = {"test": "x" * payload_size}
        assert transport.request("initialize", params, 2) == {"echo": params}
        assert transport.next_message(1)["method"] == "thread/started"
    finally:
        transport.close()
    assert transport.process.returncode is not None
    assert not transport._reader.is_alive()


@pytest.mark.parametrize("fragmented", [False, True])
def test_real_transport_preserves_json_frames_and_final_unterminated_line(tmp_path, fragmented):
    first = {"method": "message", "params": {"text": "机器人"}}
    second = {"method": "done", "params": {}}
    wire = (json.dumps(first, ensure_ascii=False) + "\n" + json.dumps(second)).encode()
    # Splitting inside a UTF-8 character exercises byte buffering as well as
    # multiple messages per read. EOF must still deliver the last JSON object.
    split = wire.index("机".encode()) + 1
    chunks = [wire[:split], wire[split:]] if fragmented else [wire]
    code = f"""
import os, time
for chunk in {chunks!r}:
    os.write(1, chunk)
    time.sleep(0.02)
os.close(1)
time.sleep(60)
"""
    transport = _StdioTransport([sys.executable, "-u", "-c", code], tmp_path)
    try:
        assert transport.next_message(2) == first
        assert transport.next_message(2) == second
        with pytest.raises(EOFError):
            transport.next_message(2)
    finally:
        transport.close()
    assert transport.process.stdout.closed


@pytest.mark.parametrize("wire", [b"[]\n", b"{\n", b"{"])
def test_real_transport_reports_invalid_json_output(tmp_path, wire):
    code = f"import os, time; os.write(1, {wire!r}); os.close(1); time.sleep(60)"
    transport = _StdioTransport([sys.executable, "-u", "-c", code], tmp_path)
    try:
        with pytest.raises((RuntimeError, json.JSONDecodeError)):
            transport.next_message(2)
    finally:
        transport.close()
    assert not transport._reader.is_alive()
    assert transport.process.stdout.closed


def test_real_transport_reaps_group_after_leader_exits(tmp_path):
    code = """
import json, subprocess, sys
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
print(json.dumps({'method':'child','params':{'pid':child.pid}}), flush=True)
"""
    transport = _StdioTransport([sys.executable, "-u", "-c", code], tmp_path)
    child = transport.next_message(2)["params"]["pid"]
    transport.close()
    assert transport.process.returncode is not None
    # Linux can retain an orphan zombie until init reaps it; it cannot execute.
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        try:
            state = Path(f"/proc/{child}/stat").read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):
            # Recheck liveness if the child disappeared while reading procfs.
            state = None
        if state == "Z":
            break
        time.sleep(0.02)
    else:
        pytest.fail("Codex descendant survived process-group cleanup")


@pytest.mark.parametrize("partial_line", [False, True])
def test_real_transport_close_is_bounded_when_detached_child_holds_stdout(tmp_path, partial_line):
    code = f"""
import json, subprocess, sys, time
child = subprocess.Popen(
    [sys.executable, '-c', 'import time; time.sleep(60)'],
    stdin=subprocess.DEVNULL, start_new_session=True,
)
print(json.dumps({{'method':'child','params':{{'pid':child.pid}}}}), flush=True)
if {partial_line!r}:
    sys.stdout.write('{{"unfinished":')
    sys.stdout.flush()
time.sleep(60)
"""
    transport = _StdioTransport([sys.executable, "-u", "-c", code], tmp_path)
    child = transport.next_message(2)["params"]["pid"]
    errors = []

    def close():
        try:
            transport.close()
        except Exception as exc:
            errors.append(exc)

    closer = threading.Thread(target=close, daemon=True)
    try:
        closer.start()
        closer.join(timeout=3)
        assert not closer.is_alive(), "transport close waited for a detached stdout writer"
        assert not errors
        assert transport.process.returncode is not None
        assert not transport._reader.is_alive()
        assert transport.process.stdin.closed
        assert transport.process.stdout.closed
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass
        closer.join(timeout=3)
        transport.close()


def test_real_transport_close_interrupts_send_when_detached_child_holds_stdin(tmp_path):
    code = """
import json, subprocess, sys, time
child = subprocess.Popen(
    [sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True,
)
print(json.dumps({'method':'child','params':{'pid':child.pid}}), flush=True)
time.sleep(60)
"""
    transport = _StdioTransport([sys.executable, "-u", "-c", code], tmp_path)
    child = transport.next_message(2)["params"]["pid"]
    sending = threading.Event()
    send_errors, close_errors = [], []

    def send():
        sending.set()
        try:
            # Larger than the pipe capacity: neither process reads stdin.
            transport.notify("test", {"data": "x" * (2 * 1024 * 1024)})
        except Exception as exc:
            send_errors.append(exc)

    def close():
        try:
            transport.close()
        except Exception as exc:
            close_errors.append(exc)

    sender = threading.Thread(target=send, daemon=True)
    closers = [threading.Thread(target=close, daemon=True) for _ in range(2)]
    try:
        sender.start()
        assert sending.wait(timeout=1)
        sender.join(timeout=0.1)
        assert sender.is_alive()
        for closer in closers:
            closer.start()
        deadline = time.monotonic() + 3
        for thread in [sender, *closers]:
            thread.join(timeout=max(0, deadline - time.monotonic()))
        assert not any(thread.is_alive() for thread in [sender, *closers]), (
            "send/close waited for a detached stdin reader"
        )
        assert not close_errors
        assert len(send_errors) == 1
        assert isinstance(send_errors[0], RuntimeError)
        assert "closed" in str(send_errors[0])
        assert transport.process.returncode is not None
        assert not transport._reader.is_alive()
        assert transport.process.stdin.closed
        assert transport.process.stdout.closed
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for thread in [sender, *closers]:
            if thread.ident is not None:
                thread.join(timeout=3)
        transport.close()


def test_task_subset_is_the_only_published_and_executable_grant(monkeypatch, tmp_path, task):
    transport = ScriptedTransport([tool_call()])
    bridge = Bridge([Result(terminal=True)])
    monkeypatch.setattr(module, "EnvironmentSocketToolBridge", lambda *a, **kw: bridge)
    agent = CodexAppServerSession(
        model=task.model,
        tools=("control_arm", "view_env_state"),
        transport_factory=lambda *a, **kw: transport,
    )
    outcome = agent.run(task, workspace=tmp_path)
    assert outcome.termination_reason == "final"
    assert [t["name"] for t in dict(transport.requests)["thread/start"]["dynamicTools"]] == [
        "control_arm"
    ]
    assert len(bridge.actions) == 1 and transport.closed


@pytest.mark.parametrize("grants", [("control_arm",), ()])
def test_allowed_but_ungranted_tools_are_not_exposed_or_dispatched(
    monkeypatch, tmp_path, task, grants
):
    transport = ScriptedTransport([tool_call(tool="view_env_state")])
    bridge = Bridge([])
    monkeypatch.setattr(module, "EnvironmentSocketToolBridge", lambda *a, **kw: bridge)
    agent = CodexAppServerSession(
        model=task.model,
        tools=("control_arm", "view_env_state"),
        transport_factory=lambda *a, **kw: transport,
    )
    outcome = agent.run(replace(task, tools=grants), workspace=tmp_path)
    assert outcome.termination_reason == "external_error"
    assert "ungranted" in outcome.provider_metadata["error"]
    assert [t["name"] for t in dict(transport.requests)["thread/start"]["dynamicTools"]] == list(
        grants
    )
    assert not bridge.actions and transport.closed


def test_task_grant_outside_runtime_capabilities_fails_before_transport(
    monkeypatch, tmp_path, task
):
    transport, bridge = ScriptedTransport(), Bridge([])
    agent = session(monkeypatch, transport, bridge)
    with pytest.raises(ValueError, match="exceed.*allowed Environment capabilities"):
        agent.run(replace(task, tools=("view_env_state",)), workspace=tmp_path)
    assert not transport.requests and not bridge.actions
