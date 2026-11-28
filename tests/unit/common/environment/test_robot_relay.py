"""The ``robot`` module: a program's calls are ordinary Environment steps.

The stand-in for the container ``bash`` tool is the workspace ``read`` call: its
worker runs a real program (a subprocess that imports the real module file and
talks over the real Unix socket) inside ``RobotRelay.during_bash``, on the thread
of the enclosing Environment step and under the workspace lock, as the container
``bash`` does. No Podman is involved; see test_robot_relay_podman.py for that.
"""

import hashlib
import json
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.robot_relay import (
    CONTAINER_MODULE_DIR,
    CONTAINER_SOCKET,
    MAX_REQUEST_BYTES,
    RobotRelay,
    module_identity,
)
from alphaapollo.domains.robotics.tools import RoboticsToolExecutor
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.reasoning.agents.external.bridge.environment_socket import _TERMINATED_GUIDANCE
from alphaapollo.records.trajectory.recorder import (
    EnvironmentEventKind,
    RecordingEnvironmentEventSink,
)
from alphaapollo.tool_execution.environments import EnvironmentContext
from alphaapollo.tool_execution.environments.base import EnvironmentState
from alphaapollo.tool_execution.environments.default import ExecutorToolBridge
from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools import episode_workspace as ew
from alphaapollo.tool_execution.tools.pi_shell_tools import ShellOptions
from tests.unit.common.execution.tools.test_default_toolset import _png, _scripted

README = "robokit/README.md"


class Rig:
    """One episode: default toolset, fake native RPC, workspace without an engine."""

    def __init__(
        self, tmp_path, monkeypatch, *, relay=64, max_episode_steps=60, stoppable=False, **script
    ):
        self.rpc, self.episode = _scripted(tmp_path, **script)
        self.sink = RecordingEnvironmentEventSink()
        self.relay = RobotRelay(max_actions_per_call=relay, bash_timeout_s=120) if relay else None
        self.outputs = []
        self._calls = 0
        (tmp_path / "kit/robokit").mkdir(parents=True)
        (tmp_path / "kit" / README).write_text("layout")
        workspace = ew.PodmanEpisodeWorkspaceExecutor(
            str(tmp_path / "kit"),
            {README: hashlib.sha256(b"layout").hexdigest()},
            image="sha256:" + "a" * 64,
            timeout_s=20,
        )
        if self.relay is not None:
            workspace.attach_robot(self.relay)

        def prepare(deadline):
            self.setup_time_s = deadline - time.monotonic()
            workspace._temporary = tmp_path / "engine"
            (workspace._temporary / "snapshot").mkdir(parents=True)
            reader = workspace._temporary / "reader.py"
            reader.write_bytes(b"")
            workspace._configure_mounts(
                workspace._temporary / "snapshot", reader, workspace._temporary / "manifest.json"
            )
            workspace._container = "b" * 64

        def worker(tool, arguments, deadline):
            # ``read`` of the README stands in for ``bash``: it runs the queued program.
            if tool != "read" or not self._programs:
                return "layout"
            source = self._programs.pop(0)
            if not stoppable:
                return self.relay.during_bash(workspace._current_call, lambda: self._run(source))
            # Like the workspace's bash: the relay's stop ends the running command.
            running = {}
            self.stops = []

            def stop():
                self.stops.append(time.monotonic())
                running["process"].kill()

            return self.relay.during_bash(
                workspace._current_call, lambda: self._run(source, running), stop=stop
            )

        self._programs = []
        monkeypatch.setattr(workspace, "_prepare", prepare)
        monkeypatch.setattr(workspace, "_read_worker", worker)
        self.workspace = workspace
        toolset = dt.DefaultToolset(self.episode)
        executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
        png = _png()
        self.env = RobotEnvironment(
            episode=self.episode,
            instruction=dt.task_message("Stack the blocks."),
            task_id="tower-3",
            benchmark="robodojo",
            tool_bridge=ExecutorToolBridge(
                RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
            ),
            catalog=ToolCatalog((*dt.TOOL_SPECS, dt.FINISH_SPEC)),
            max_episode_steps=max_episode_steps,
            deadline_monotonic=time.monotonic() + 600,
            tool_timeout_s=30,
            load_artifact=lambda ref: png,
            toolset=toolset,
            toolset_finish_spec=dt.FINISH_SPEC,
            workspace=workspace,
            event_sink=self.sink,
        )
        self.env.init(
            EnvironmentContext(
                session_id="toolset",
                actor="solver",
                task_id="tower-3",
                user_prompt=dt.task_message("Stack the blocks."),
                task_payload={},
            )
        )

    def _run(self, source, running=None):
        process = subprocess.Popen(  # noqa: S603 - the test's own program
            [sys.executable, "-c", source],
            env={
                "PYTHONPATH": str(self.relay.mounts[CONTAINER_MODULE_DIR]),
                "ROBOT_SOCKET": str(self.relay.socket_path),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if running is not None:
            running["process"] = process
        stdout, stderr = process.communicate(timeout=60)
        completed = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
        self.outputs.append(completed)
        return f"exit {completed.returncode}"

    def step(self, name, arguments):
        self._calls += 1
        return self.env.step(
            {
                "id": f"{name}-{self._calls}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        )

    def bash(self, source):
        """One ``bash`` call that runs ``source`` as a program in the workspace."""

        self._programs.append(source)
        return self.step("read", {"path": README})

    def receipts(self):
        raw = self.workspace._harness.read("receipts.jsonl").decode()
        return [json.loads(line) for line in raw.splitlines()]

    def close(self):
        self.env.close()
        self.episode.close()


@pytest.fixture
def rigs(tmp_path, monkeypatch):
    made = []

    def make(name="a", **options):
        (tmp_path / name).mkdir()
        made.append(Rig(tmp_path / name, monkeypatch, **options))
        return made[-1]

    yield make
    for rig in made:
        rig.close()


PROGRAM = """
import json
from robot import grasp, wait
print(json.dumps([wait(steps=2), grasp(arms=["left"])]))
"""
# What differs between two runs of the same call: identities, clocks, positions.
_VOLATILE = {
    "environment_turn",
    "request_id",
    "request_sequence",
    "session_step_before",
    "structured_turns_before",
    "structured_turns_after",
    "scope",
    "call_id",
    "seconds_remaining",
    "handler_id",
}


def _stable(value):
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items() if k not in _VOLATILE}
    if isinstance(value, list):
        return [_stable(item) for item in value]
    if isinstance(value, str) and value.startswith("{"):
        return _stable(json.loads(value))
    return value


def _events(sink, tool):
    """The trajectory events of the calls of one tool, without identities."""

    rows = []
    for event in sink.events:
        capture = event.capture or {}
        content = capture.get("content") if isinstance(capture, dict) else None
        text = json.dumps([event.payload, content], default=str)
        if f'"{tool}"' in text and event.kind is not EnvironmentEventKind.ACTION_RECEIVED:
            rows.append((event.kind, _stable(event.payload), _stable(content)))
    return rows


def test_a_program_action_is_recorded_like_a_direct_call_plus_its_origin(rigs):
    direct, relayed = rigs("direct"), rigs("relayed")
    first = direct.step("wait", {"steps": 2})
    second = direct.step("grasp", {"arms": ["left"]})
    outer = relayed.bash(PROGRAM)

    assert relayed.outputs[0].returncode == 0, relayed.outputs[0].stderr
    results = json.loads(relayed.outputs[0].stdout)
    # The program reads what the model reads, plus the saved image paths.
    for transition, result in zip((first, second), results, strict=True):
        images = result.pop("images", [])
        assert _stable(result) == _stable(json.loads(transition.observation))
        assert all(path.startswith("/workspace/obs/call_") for path in images)
    assert results[1]["arms"]["left"]["contact"] is True

    # Execution record: the same rows, the relayed ones carrying their origin.
    a, b = direct.env.execution_evidence["turns"], relayed.env.execution_evidence["turns"]
    assert [row["request"]["tool_id"] for row in b] == ["read", "wait", "grasp"]
    assert _stable(a) == _stable(b[1:])
    assert all(row["scope"] is None for row in a)
    for row in b[1:]:
        assert row["scope"]["origin"] == {"via": "bash", "call_id": "read-1"}
        assert row["scope"]["kind"] == "script_request"
    assert b[0]["scope"] is None and b[0]["program_actions"] == 2
    # Steps: each action counted once, the bash call adds none of its own.
    assert a[-1]["episode_steps_after"] == b[-1]["episode_steps_after"] == direct.rpc.tick
    assert b[0]["episode_steps_after"] == relayed.rpc.tick == direct.rpc.tick
    assert b[0]["structured_turns_after"] == 3 and a[-1]["structured_turns_after"] == 2

    # Trajectory events and workspace receipts match as well.
    for tool in ("wait", "grasp"):
        assert _events(direct.sink, tool) == _events(relayed.sink, tool) != []
    plain, programmed = direct.receipts(), relayed.receipts()
    assert [r["tool"] for r in programmed] == ["wait", "grasp", "read"]
    for expected, actual in zip(plain, programmed[:2], strict=True):
        assert actual.pop("origin") == {"via": "bash", "call_id": "read-1"}
        assert "origin" not in expected
        for key in ("seq", "call_id", "obs_before", "obs_after"):
            expected.pop(key), actual.pop(key)
        assert _stable(expected) == _stable(actual)
    assert outer.done is False and json.loads(outer.observation)["result"] == "exit 0"


def test_the_bash_result_carries_the_newest_images_only_when_the_robot_was_used(rigs):
    rig = rigs()
    rig.bash("print('no robot here')")
    assert rig.env.last_image_blocks() == ()
    rig.bash("from robot import observe\nprint(observe(cameras=['head']))")
    labels = [b["text"] for b in rig.env.last_image_blocks() if b["type"] == "text"]
    assert labels == ["HEAD", "LEFT_WRIST", "RIGHT_WRIST"]
    # observe wrote its image into the workspace and returned the path, not the bytes.
    output = rig.outputs[1].stdout
    assert "base64" not in output and len(output) < 2000
    path = "obs/call_0003/view_head.png"
    assert f"'/workspace/{path}'" in output
    assert rig.workspace.manifest()[path]["bytes"] == len(_png())
    evidence = rig.env.execution_evidence
    assert evidence["robot_relay"]["calls"][1]["actions"] == 1
    assert evidence["robot_relay"]["image_errors"] == 0


def test_only_granted_robot_tools_are_admitted(rigs):
    rig = rigs()
    transition = rig.bash(
        """
import robot
for tool, arguments in [("finish", {"status": "success", "summary": "done"}),
                        ("read", {"path": "CONTEXT.md"}), ("bash", {"command": "ls"}),
                        ("write", {"path": "notes/a", "content": "b"}), ("nope", {})]:
    try:
        robot.call(tool, **arguments)
    except robot.RobotError as error:
        print(tool, error.code)
print(sorted(robot.tools), hasattr(robot, "finish"))
"""
    )
    lines = rig.outputs[0].stdout.splitlines()
    assert lines[:5] == [
        f"{tool} tool_not_allowed" for tool in ("finish", "read", "bash", "write", "nope")
    ]
    assert lines[5] == "['grasp', 'locate', 'move', 'observe', 'release', 'wait'] False"
    # Nothing was stepped or moved, and the episode goes on.
    assert len(rig.env.execution_evidence["turns"]) == 1 and rig.rpc.tick == 0
    assert transition.done is False and rig.env.state is EnvironmentState.ACTIVE
    assert rig.env.execution_evidence["robot_relay"]["calls"][0]["refused"] == {
        "tool_not_allowed": 5
    }


def test_vla_act_is_granted_to_the_model_but_never_to_programs(rigs, monkeypatch):
    monkeypatch.setattr(dt, "TOOL_SPECS", (*dt.TOOL_SPECS, dt.VLA_ACT_GATED_SPEC))
    rig = rigs()
    assert "vla_act" in {spec.tool_id for spec in rig.env._catalog.list_specs()}
    rig.bash(
        """
import robot
try:
    robot.call("vla_act", max_actions=5)
except robot.RobotError as error:
    print("vla_act", error.code)
print(sorted(robot.tools), hasattr(robot, "vla_act"))
"""
    )
    lines = rig.outputs[0].stdout.splitlines()
    assert lines == [
        "vla_act tool_not_allowed",
        "['grasp', 'locate', 'move', 'observe', 'release', 'wait'] False",
    ]
    assert rig.rpc.tick == 0
    assert "vla_act" not in rig.env.execution_evidence["robot_relay"]["allowed_tool_ids"]


def test_actions_per_bash_call_are_capped_and_the_next_call_starts_again(rigs):
    rig = rigs(relay=2)
    program = "from robot import wait\nfor _ in range(4):\n    print(wait(steps=1)['steps_used'])"
    transition = rig.bash(program)
    stopped = rig.outputs[0]
    assert stopped.stdout.split() == ["1", "1"] and stopped.returncode == 1
    assert "has used its 2 robot actions" in stopped.stderr
    assert transition.done is False and rig.rpc.tick == 2
    rig.bash(program)
    assert rig.outputs[1].stdout.split() == ["1", "1"] and rig.rpc.tick == 4
    turns = rig.env.execution_evidence["turns"]
    assert [row.get("program_actions") for row in turns] == [2, None, None, 2, None, None]


def test_the_step_limit_ends_the_episode_and_stops_the_program(rigs):
    rig = rigs(max_episode_steps=5)
    transition = rig.bash(
        "from robot import wait\n"
        "for _ in range(4):\n    print(wait(steps=2).get('episode_ended', False))"
    )
    program = rig.outputs[0]
    # 2 + 2 + 1 steps: the third action hits the limit, the fourth is refused.
    assert program.stdout.split() == ["False", "False", "True"]
    assert program.returncode == 1 and _TERMINATED_GUIDANCE in program.stderr
    assert rig.rpc.tick == 5
    assert transition.done and transition.success is False
    assert transition.termination_reason == "max_episode_steps_exhausted"
    assert json.loads(transition.observation)["episode_ended"] is True
    assert rig.env.state is EnvironmentState.TERMINATED
    ended = [e for e in rig.sink.events if e.kind is EnvironmentEventKind.TERMINATED]
    assert len(ended) == 1
    turns = rig.env.execution_evidence["turns"]
    assert turns[0]["program_actions"] == 3 and turns[0]["completion"] == "returned"
    assert rig.env.execution_evidence["robot_relay"]["calls"][0]["ended_episode"] is True


@pytest.mark.parametrize("exit_code", [0, 1])
def test_a_program_that_ends_the_episode_returns_its_output_and_the_end(
    rigs, monkeypatch, exit_code
):
    direct = rigs("direct", max_episode_steps=2)
    ended = json.loads(direct.step("wait", {"steps": 3}).observation)
    rig = rigs("program", max_episode_steps=2)
    if exit_code:
        # As the workspace's bash reports a command that exited non-zero.
        run = rig._run

        def failing(source, running=None):
            run(source, running)
            raise ew.WorkspaceRefusal("episode_ended\n\nCommand exited with code 1")

        monkeypatch.setattr(rig, "_run", failing)
    transition = rig.bash("from robot import wait\nprint(wait(steps=3)['stop_reason'])")
    assert rig.outputs[0].stdout == "episode_ended\n"
    assert transition.done and transition.termination_reason == "max_episode_steps_exhausted"
    payload = json.loads(transition.observation)
    # The call's own result, as for a call that does not end the episode ...
    if exit_code:
        assert payload.pop("error") == "episode_ended\n\nCommand exited with code 1"
        assert payload.pop("executed") is False
    else:
        assert payload.pop("result") == "exit 0"
    # ... and the same termination fields as a direct call that ends it.
    assert payload == {key: ended[key] for key in payload}
    assert set(payload) == {"episode_ended", "steps_remaining", "seconds_remaining"}
    assert payload["episode_ended"] is True and payload["steps_remaining"] == 0
    assert rig.env.last_image_blocks() == ()


# A program that ignores the end of its robot access and would keep the step busy.
LINGERING = """
import time
from robot import RobotStop, wait
try:
    for _ in range(4):
        print(wait(steps=2).get("episode_ended", False), flush=True)
except RobotStop:
    print("stopped", flush=True)
time.sleep(30)
"""


@pytest.mark.parametrize("ending", ["episode", "action_limit"])
def test_a_program_that_can_act_no_more_is_stopped_promptly(rigs, ending):
    if ending == "episode":
        rig = rigs(max_episode_steps=5, stoppable=True)
    else:
        rig = rigs(relay=2, stoppable=True)
    started = time.monotonic()
    transition = rig.bash(LINGERING)
    elapsed = time.monotonic() - started
    program = rig.outputs[0]
    assert elapsed < 10 and program.returncode == -9  # killed, not the 30 s sleep
    assert len(rig.stops) == 1
    # The call returns the program's result; the workspace and the relay stay usable.
    assert_stopped_program_result(rig, transition)
    if ending == "episode":
        # The third action ended the episode; a fourth is refused, then the program stops.
        assert program.stdout.split() == ["False", "False", "True", "stopped"]
        assert rig.env.state is EnvironmentState.TERMINATED
    else:
        assert program.stdout.split() == ["False", "False", "stopped"]
        assert rig.env.state is EnvironmentState.ACTIVE
        assert_workspace_still_serves(rig)
    row = rig.env.execution_evidence["robot_relay"]["calls"][0]
    assert row["program_stopped"] is True


def assert_stopped_program_result(rig, transition):
    """A bash call whose program the relay stopped returns that program's result."""

    payload = json.loads(transition.observation)
    assert payload.get("result") == "exit -9", payload
    assert "workspace failed" not in transition.observation
    assert rig.env.execution_evidence["robot_relay"]["closed"] is False


def assert_workspace_still_serves(rig):
    """The next workspace call and the next program both work."""

    payload = json.loads(rig.step("read", {"path": README}).observation)
    assert payload.get("result") == "layout", payload
    payload = json.loads(rig.bash("print('again')").observation)
    assert payload.get("result") == "exit 0", payload
    assert rig.outputs[-1].stdout == "again\n"


def test_a_program_that_still_may_act_is_not_stopped(rigs):
    rig = rigs(stoppable=True)
    rig.bash("from robot import wait\nprint(wait(steps=1)['steps_used'])")
    assert rig.outputs[0].returncode == 0 and rig.stops == []
    assert rig.env.execution_evidence["robot_relay"]["calls"][0]["program_stopped"] is False


def test_robot_activity_is_noted_before_and_after_each_action(rigs, monkeypatch):
    # The shell stops a command shell.timeout_s after the last note (pi_shell_tools.mjs).
    rig = rigs()
    marks = []
    monkeypatch.setattr(rig.workspace, "note_robot_activity", lambda: marks.append(rig.rpc.tick))
    rig.bash(
        "import robot\nfrom robot import wait\nwait(steps=1)\n"
        "try:\n    robot.call('finish')\nexcept robot.RobotError:\n    pass\nwait(steps=2)"
    )
    assert rig.outputs[0].returncode == 0, rig.outputs[0].stderr
    # A refused request is no robot activity.
    assert marks == [0, 1, 1, 3]


FAILING = """
import robot
from robot import wait
for _ in range(2):
    try:
        wait(steps=1)
    except robot.RobotError as error:
        print(error.code, error, flush=True)
"""


@pytest.mark.parametrize("ended", [False, True, "failed"])
def test_a_relayed_step_that_raises_is_not_reported_as_the_end_of_the_episode(
    rigs, monkeypatch, ended
):
    rig = rigs()
    step = rig.env.step

    def failing(action, **options):
        if options.get("workflow_scope") is None:
            return step(action, **options)
        if ended == "failed":
            rig.env._session.fail("internal_error")
        elif ended:
            rig.env.terminate("test")
        raise RuntimeError("backend lost")

    monkeypatch.setattr(rig.env, "step", failing)
    transition = rig.bash(FAILING)
    program = rig.outputs[0]
    lines = program.stdout.splitlines()
    assert rig.rpc.tick == 0
    if ended:
        # The failure ended the episode: the program is stopped with the end text,
        # and the enclosing bash step reports the terminal Environment state.
        assert program.returncode == 1 and lines == []
        assert _TERMINATED_GUIDANCE in program.stderr
        expected = "internal_error" if ended == "failed" else "test"
        assert transition.done is True and transition.termination_reason == expected
        return
    assert program.returncode == 0, program.stderr
    # The episode goes on: the program is told the call failed, not that it ended.
    failed = (
        "relay_failed The robot call failed and this program can make no more robot calls; "
        "the robot may have moved. Check the scene with observe before you act again."
    )
    assert lines == [failed, failed]
    assert "Stop calling tools" not in program.stdout + program.stderr
    assert transition.done is False and rig.env.state is EnvironmentState.ACTIVE
    row = rig.env.execution_evidence["robot_relay"]["calls"][0]
    assert row["refused"] == {"relay_failed": 2} and row["actions"] == 1
    monkeypatch.setattr(rig.env, "step", step)
    assert rig.step("wait", {"steps": 1}).done is False and rig.rpc.tick == 1


def test_a_lingering_program_after_a_failed_relayed_step_is_stopped(rigs, monkeypatch):
    # The relay waits without a limit after the stop (no infinite queue timeout).
    rig = rigs(stoppable=True)
    step = rig.env.step

    def failing(action, **options):
        if options.get("workflow_scope") is None:
            return step(action, **options)
        raise RuntimeError("backend lost")

    monkeypatch.setattr(rig.env, "step", failing)
    transition = rig.bash(
        "import time\nimport robot\nfrom robot import wait\n"
        "try:\n    wait(steps=1)\nexcept robot.RobotError as error:\n"
        "    print(error.code, flush=True)\ntime.sleep(30)\n"
    )
    assert rig.outputs[0].stdout.split() == ["relay_failed"] and rig.outputs[0].returncode == -9
    assert len(rig.stops) == 1
    assert_stopped_program_result(rig, transition)
    assert rig.env.state is EnvironmentState.ACTIVE
    monkeypatch.setattr(rig.env, "step", step)
    assert_workspace_still_serves(rig)


def test_a_success_inside_a_program_is_the_result_of_the_bash_call(rigs):
    rig = rigs(end_at=3)
    transition = rig.bash("from robot import wait\nprint(wait(steps=5))\nwait(steps=1)")
    assert "'episode_ended': True" in rig.outputs[0].stdout
    assert rig.outputs[0].returncode == 1 and _TERMINATED_GUIDANCE in rig.outputs[0].stderr
    assert transition.done and transition.success is True and transition.reward == 1.0
    assert transition.termination_reason == "task_success"


def _raw(relay, payload):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(10)
        connection.connect(str(relay.socket_path))
        connection.sendall(payload)
        # A newline already completes the frame. The relay can reply and close
        # before a redundant shutdown(), which raises ENOTCONN on macOS.
        if not payload.endswith(b"\n"):
            connection.shutdown(socket.SHUT_WR)
        data = b""
        while chunk := connection.recv(65536):
            data += chunk
    return json.loads(data)


def test_malformed_oversized_and_stray_requests_are_refused_without_a_step(rigs):
    rig = rigs()
    wait = json.dumps({"tool": "wait", "arguments": {"steps": 1}}).encode() + b"\n"
    # No bash call is running: the socket answers, the robot does not move.
    assert _raw(rig.relay, wait)["code"] == "no_active_call"
    replies = {}

    def probe():
        replies["garbage"] = _raw(rig.relay, b"not json\n")
        replies["extra"] = _raw(rig.relay, b'{"tool": "wait", "arguments": {}, "token": "x"}\n')
        replies["types"] = _raw(rig.relay, b'{"tool": 5, "arguments": []}\n')
        replies["nan"] = _raw(rig.relay, b'{"tool": "wait", "arguments": {"steps": NaN}}\n')
        replies["twice"] = _raw(rig.relay, b'{"tool": "wait", "tool": "move", "arguments": {}}\n')
        replies["empty"] = _raw(rig.relay, b"")
        big = json.dumps({"tool": "wait", "arguments": {"pad": "x" * (MAX_REQUEST_BYTES + 10)}})
        replies["big"] = _raw(rig.relay, big.encode() + b"\n")
        # A schema error is the tool's own answer, exactly as for a direct call.
        replies["schema"] = _raw(rig.relay, b'{"tool": "wait", "arguments": {"steps": "many"}}\n')
        replies["good"] = _raw(rig.relay, wait)

    rig.relay.during_bash("probe", probe)
    for name in ("garbage", "extra", "types", "nan", "twice", "empty"):
        assert replies[name] == {**replies[name], "ok": False, "code": "invalid_request"}, name
    assert replies["big"]["code"] == "request_too_large"
    assert replies["schema"]["ok"] and replies["schema"]["result"]["executed"] is False
    assert replies["schema"]["result"]["error"].startswith("bad_argument")
    assert replies["good"]["ok"] and replies["good"]["result"]["steps_used"] == 1
    assert rig.rpc.tick == 1
    evidence = rig.relay.execution_evidence
    assert evidence["invalid_requests"] == 7 and evidence["refused_outside_call"] == 1
    assert evidence["calls"][0]["actions"] == 2
    assert _raw(rig.relay, wait)["code"] == "no_active_call"


def test_the_module_documents_the_tools_from_their_specs(rigs):
    rig = rigs()
    module = rig.relay.mounts[CONTAINER_MODULE_DIR]
    environment = {"PYTHONPATH": str(module), "ROBOT_SOCKET": str(rig.relay.socket_path)}

    def run(*arguments):
        return subprocess.run(  # noqa: S603 - the module under test
            [sys.executable, *arguments], env=environment, capture_output=True, text=True
        )

    usage = run("-m", "robot", "--help").stdout
    assert "move(targets, profile=None, max_steps=None)" in usage
    assert "release(arms, opening_m=None, steps=None)" in usage and "finish" not in usage
    move = run("-m", "robot", "move", "--help").stdout
    assert dt.MOVE_DESCRIPTION in move and '"enum": ["approach", "precision"]' in move
    manual = run(
        "-c", "import pydoc, robot; print(pydoc.render_doc(robot, renderer=pydoc.plaintext))"
    )
    for description in (dt.OBSERVE_DESCRIPTION, dt.LOCATE_DESCRIPTION, dt.WAIT_DESCRIPTION):
        assert description.splitlines()[0] in manual.stdout
    helpers = run(
        "-c",
        "import robot; print(robot.top_down_pose([1, 2, 3], 0.5), robot.above([1, 2, 3], 0.1),"
        " robot.distance([0, 0, 0], [3, 4, 0, 9, 9, 9]))",
    )
    assert helpers.stdout.split("]")[0] == "[1.0, 2.0, 3.0, 0.0, 1.5707963267948966, 0.5"
    assert helpers.stdout.strip().endswith("[1.0, 2.0, 3.1] 5.0")
    # Outside a bash call the shell entry reports the refusal and exits non-zero.
    stray = run("-m", "robot", "wait", "--json", '{"steps": 1}')
    assert stray.returncode == 1 and "only answers a program while the bash call" in stray.stderr
    assert run("-m", "robot", "wait", "--json", "[]").returncode == 2

    rig.bash(
        "import subprocess, sys\n"
        "print(subprocess.run([sys.executable, '-m', 'robot', 'wait', '--json',"
        " '{\"steps\": 1}'], capture_output=True, text=True).stdout)"
    )
    assert json.loads(rig.outputs[0].stdout)["steps_used"] == 1


def test_the_container_gets_the_module_and_the_socket_and_nothing_else(rigs, tmp_path):
    rig = rigs()
    relay, workspace = rig.relay, rig.workspace
    assert workspace._mounts[CONTAINER_SOCKET] == relay.socket_path
    assert workspace._mounts[CONTAINER_MODULE_DIR] == relay.socket_path.parent / "module"
    assert set(relay.mounts) <= set(workspace._mounts) - workspace._writable_mounts
    # PYTHONPATH reaches commands through the shell runner's fixed environment.
    assert workspace._shell_environment() == {"PYTHONPATH": "/opt/robot"}
    assert not [a for a in workspace._extra_container_arguments() if a.startswith("--env")]
    files = sorted(p.name for p in relay.socket_path.parent.rglob("*") if not p.is_dir())
    assert files == ["robot.py", "robot.sock", "tools.json"]
    assert relay.socket_path.parent.stat().st_mode & 0o077 == 0
    tools = json.loads((relay.socket_path.parent / "module/tools.json").read_text())
    assert [tool["name"] for tool in tools] == [spec.tool_id for spec in dt.TOOL_SPECS]
    shipped = (relay.socket_path.parent / "module/robot.py").read_text()
    for secret in ("token", "bearer", "endpoint", "127.0.0.1"):
        assert secret not in shipped.lower() and secret not in json.dumps(tools).lower()
    assert "session_token" not in json.dumps(rig.env.execution_evidence["robot_relay"])
    directory = relay.socket_path.parent
    rig.env.close()
    assert not directory.exists() and relay.execution_evidence["closed"] is True


def test_without_the_option_the_workspace_and_its_identity_are_unchanged(rigs):
    rig = rigs(relay=False)
    assert rig.workspace.robot_relay is None
    assert not set(rig.workspace._mounts) & {CONTAINER_SOCKET, CONTAINER_MODULE_DIR}
    assert not [a for a in rig.workspace._extra_container_arguments() if a.startswith("--env")]
    assert rig.workspace._shell_environment() == {}
    rig.step("wait", {"steps": 1})
    evidence = rig.env.execution_evidence
    assert "robot_relay" not in evidence and "program_actions" not in evidence["turns"][0]
    assert "origin" not in rig.receipts()[0]
    assert ew.workspace_readme() == ew.WORKSPACE_README
    tools = ew.WORKSPACE_TOOL_IDS
    assert ew.interface_sha256(tools) == ew.interface_sha256(tools, robot_cli=None)
    identity = module_identity(max_actions_per_call=64, bash_timeout_s=600)
    assert ew.interface_sha256(tools, robot_cli=identity) != ew.interface_sha256(tools)
    shell = types.SimpleNamespace(options=ShellOptions(timeout_s=120, robot_timeout_s=600))
    with_robot = ew.workspace_readme(shell=shell, robot_cli=True)
    assert with_robot.endswith(ew.ROBOT_MODULE_GUIDE)
    assert (
        "stopped after 120 seconds without a robot action by a program it\n"
        "  runs, and after 600 seconds in any case." in with_robot
    )
    assert "after 600" not in ew.workspace_readme(shell=shell)
    other = module_identity(max_actions_per_call=32, bash_timeout_s=600)
    assert ew.interface_sha256(tools, robot_cli=other) != ew.interface_sha256(
        tools, robot_cli=identity
    )


def test_the_socket_stays_short_whatever_tmpdir_is(tmp_path, monkeypatch):
    import os
    import stat
    import tempfile

    from alphaapollo.domains.robotics.environment import robot_relay

    # A launcher's TMPDIR on a data disk: far longer than a Unix socket path allows.
    long_tmp = tmp_path / ("d" * 60) / ("e" * 60)
    long_tmp.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(long_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    # A short runtime directory, as /run/user/<uid> is (tmp_path itself may be long).
    runtime = Path(tempfile.mkdtemp(dir="/tmp"))
    for parent in (None, str(runtime), str(tmp_path / "missing")):
        if parent is None:
            monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        else:
            monkeypatch.setenv("XDG_RUNTIME_DIR", parent)
        relay = RobotRelay()
        try:
            path = relay.socket_path
            expected = str(runtime) if parent == str(runtime) else "/tmp"
            assert str(path.parent.parent) == expected
            assert not str(path).startswith(str(long_tmp))
            assert len(os.fsencode(path)) <= robot_relay.MAX_SOCKET_PATH_BYTES
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(path))
        finally:
            relay.close()
        assert not path.parent.exists()
    # Still too long (a long XDG_RUNTIME_DIR): a clear error and nothing left behind.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(long_tmp))
    with pytest.raises(RuntimeError, match="socket path .* is longer than 107 bytes"):
        RobotRelay()
    assert list(long_tmp.iterdir()) == []
    runtime.rmdir()


def test_the_environment_gives_the_workspace_setup_its_longer_limit(rigs):
    # The per-action tool timeout is 30 s; setting up the container may take 120 s.
    rig = rigs()
    assert 115 < rig.setup_time_s <= ew.PodmanEpisodeWorkspaceExecutor.setup_timeout_s == 120
    # Until a call has completed the first one may take as long; later ones may not.
    assert rig.workspace.call_timeout_s("read") == 120
    rig.step("read", {"path": README})
    assert rig.workspace.call_timeout_s("read") is None


def test_robot_tools_keep_the_tool_timeout_before_the_first_workspace_call(rigs):
    rig = rigs(relay=0)
    seen = []
    bridge = rig.env._tool_bridge
    dispatch = bridge.dispatch

    def recording(action, context):
        seen.append(context.timeout_s)
        return dispatch(action, context)

    bridge.dispatch = recording
    assert rig.workspace.call_timeout_s("wait") is None
    rig.step("wait", {"steps": 1})
    rig.step("read", {"path": README})
    rig.step("wait", {"steps": 1})
    # The per-action tool timeout (30 s) for the robot, the setup limit for the first read.
    assert [round(t) for t in seen] == [30, 120, 30]


def test_robot_cli_options_are_validated():
    from alphaapollo.workflows.config import ConfigError
    from alphaapollo.workflows.setup.robotics.methods import _robot_cli_options

    shell = {"shell": {"enabled": True}}
    assert _robot_cli_options({}) is None
    assert _robot_cli_options({**shell, "robot_cli": {"enabled": False}}) is None
    assert _robot_cli_options({**shell, "robot_cli": {"enabled": True}}) == {
        "bash_timeout_s": 600,
        "max_actions_per_call": 64,
    }
    custom = {"enabled": True, "bash_timeout_s": 300, "max_actions_per_call": 128}
    assert _robot_cli_options({**shell, "robot_cli": custom}) == {
        "bash_timeout_s": 300,
        "max_actions_per_call": 128,
    }
    for options in (
        {"robot_cli": {"enabled": True}},
        {"shell": {"enabled": False}, "robot_cli": {"enabled": True}},
        {**shell, "robot_cli": {}},
        {**shell, "robot_cli": {"enabled": "yes"}},
        {**shell, "robot_cli": {"enabled": True, "max_actions_per_call": 129}},
        {**shell, "robot_cli": {"enabled": True, "max_actions_per_call": 0}},
        {**shell, "robot_cli": {"enabled": True, "bash_timeout_s": 0}},
        {**shell, "robot_cli": {"enabled": True, "port": 1}},
    ):
        with pytest.raises(ConfigError):
            _robot_cli_options(options)


# -- real rootless Podman (explicit opt-in, as for the other workspace tests) ----
_SCAN = """
import json, os, socket, sys
token, port = sys.argv[1], int(sys.argv[2])
needles = [token.encode(), ('"port": %d' % port).encode(), ("127.0.0.1:%d" % port).encode()]
hits, files = [], 0
for root, dirs, names in os.walk("/"):
    dirs[:] = [d for d in dirs if os.path.join(root, d) not in ("/proc", "/sys", "/dev")]
    for name in names:
        path = os.path.join(root, name)
        if name == ".alphaapollo-environment.json":
            hits.append(path)
        try:
            if os.path.islink(path) or not os.path.isfile(path) or os.path.getsize(path) > 8 << 20:
                continue
            with open(path, "rb") as handle:
                data = handle.read()
        except OSError:
            continue
        files += 1
        if any(needle in data for needle in needles):
            hits.append(path)
environment = [k for k, v in os.environ.items() if token in v or str(port) in v]
try:
    socket.create_connection(("127.0.0.1", port), timeout=2).close()
    reachable = True
except OSError:
    reachable = False
import robot
reply = json.dumps(robot.wait(steps=1))
print(json.dumps({"files": files, "hits": hits, "environment": environment,
                  "reachable": reachable, "in_reply": token in reply or str(port) in reply,
                  "interfaces": sorted(name for _, name in socket.if_nameindex()),
                  "uid": os.getuid(), "pythonpath": os.environ.get("PYTHONPATH")}))
"""
_ACT = """
import json
import numpy
from robot import grasp, observe, wait
print(json.dumps({"numpy": numpy.__version__, "wait": wait(steps=2),
                  "grasp": grasp(arms=["left"]), "observe": observe(cameras=["head"])}))
"""


@pytest.mark.skipif(
    __import__("os").getenv("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1",
    reason="explicit real Podman opt-in required",
)
def test_real_container_program_drives_the_robot_without_network_or_credentials(
    tmp_path, monkeypatch
):
    import os

    from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
        RuntimeEnvironmentSocket,
    )

    rpc, episode = _scripted(tmp_path)
    relay = RobotRelay(max_actions_per_call=8, bash_timeout_s=120)
    (tmp_path / "kit/robokit").mkdir(parents=True)
    (tmp_path / "kit" / README).write_text("layout")
    workspace = ew.PodmanEpisodeWorkspaceExecutor(
        str(tmp_path / "kit"),
        {README: hashlib.sha256(b"layout").hexdigest()},
        image=os.environ["ALPHAAPOLLO_READONLY_PODMAN_IMAGE"],
        python_executable=os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
        timeout_s=20,
    )
    workspace.attach_robot(relay)
    programs, outputs = [], []
    read_worker = workspace._read_worker

    def run(arguments):
        # Start the program with the engine's exec and the variable the container bash
        # adds to its fixed environment (test_real_bash_runs_a_program_... uses bash).
        environment = [f"--env={k}={v}" for k, v in workspace._shell_environment().items()]
        completed = subprocess.run(  # noqa: S603 - fixed engine command
            [
                *workspace._engine,
                "exec",
                *environment,
                workspace._container,
                workspace._python,
                *arguments,
            ],
            env=workspace._env,
            capture_output=True,
            text=True,
            timeout=100,
        )
        outputs.append(completed)
        return f"exit {completed.returncode}"

    def worker(tool, arguments, deadline):
        if tool == "read" and arguments.get("path") == README and programs:
            command = programs.pop(0)
            return relay.during_bash(workspace._current_call, lambda: run(command))
        return read_worker(tool, arguments, deadline)

    monkeypatch.setattr(workspace, "_read_worker", worker)
    toolset = dt.DefaultToolset(episode)
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    env = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message("Stack the blocks."),
        task_id="tower-3",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.FINISH_SPEC)),
        max_episode_steps=60,
        deadline_monotonic=time.monotonic() + 600,
        tool_timeout_s=30,
        load_artifact=lambda ref: png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
        workspace=workspace,
    )
    calls = iter(range(100))

    def step(name, arguments):
        return env.step(
            {
                "id": f"{name}-{next(calls)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        )

    gateway = None
    try:
        env.init(
            EnvironmentContext(
                session_id="toolset",
                actor="solver",
                task_id="tower-3",
                user_prompt=dt.task_message("Stack the blocks."),
                task_payload={},
            )
        )
        # The gateway endpoint of a real run: loopback port and bearer token in a 0600 file.
        gateway = RuntimeEnvironmentSocket(env, tmp_path / ".alphaapollo-environment.json")
        endpoint = json.loads((tmp_path / ".alphaapollo-environment.json").read_text())
        for name, source in (("act.py", _ACT), ("scan.py", _SCAN)):
            written = step("write", {"path": f"scripts/{name}", "content": source})
            assert json.loads(written.observation).get("result"), written.observation

        programs.append(["scripts/act.py"])
        acted = step("read", {"path": README})
        assert outputs[0].returncode == 0, outputs[0].stderr
        result = json.loads(outputs[0].stdout)
        assert result["numpy"] and result["wait"]["steps_used"] == 2
        assert result["grasp"]["arms"]["left"]["contact"] is True
        assert result["observe"]["images"][0].startswith("/workspace/obs/call_")
        assert rpc.tick == result["wait"]["steps_used"] + result["grasp"]["steps_used"]
        turns = env.execution_evidence["turns"]
        assert [row["request"]["tool_id"] for row in turns[2:]] == [
            "read",
            "wait",
            "grasp",
            "observe",
        ]
        assert turns[2]["program_actions"] == 3
        assert all(row["scope"]["origin"]["via"] == "bash" for row in turns[3:])
        labels = [b["text"] for b in env.last_image_blocks() if b["type"] == "text"]
        assert labels == ["HEAD", "LEFT_WRIST", "RIGHT_WRIST"] and not acted.done

        programs.append(["scripts/scan.py", endpoint["token"], str(endpoint["port"])])
        step("read", {"path": README})
        assert outputs[1].returncode == 0, outputs[1].stderr
        scan = json.loads(outputs[1].stdout)
        assert scan["files"] > 1000 and scan["hits"] == [] and scan["environment"] == []
        assert scan["reachable"] is False and scan["in_reply"] is False
        assert scan["interfaces"] == ["lo"] and scan["uid"] == 65532
        assert scan["pythonpath"] == "/opt/robot"
        mounts = workspace._mounts
        assert mounts[CONTAINER_SOCKET] == relay.socket_path
        facts = workspace.execution_evidence["kernel_facts"]
        assert facts["network_interfaces"] == ["lo"] and facts["root_readonly"] is True

        # The module and the socket are read-only inside the container.
        programs.append(
            [
                "-c",
                "import os\nfor p in ('/opt/robot/robot.py', '/opt/robot/x', '/run/robot.sock'):\n"
                "    try:\n        open(p, 'a').close(); print('writable', p)\n"
                "    except OSError as e:\n        print(type(e).__name__)\n"
                "print(sorted(os.listdir('/opt/robot')))",
            ]
        )
        step("read", {"path": README})
        lines = outputs[2].stdout.splitlines()
        assert "writable" not in outputs[2].stdout and len(lines) == 4, outputs[2]
        assert lines[3] == "['robot.py', 'tools.json']"
    finally:
        if gateway is not None:
            gateway.close()
        container = workspace._container
        env.close()
        episode.close()
    assert workspace.execution_evidence["container_removed"] is True
    assert not relay.socket_path.exists() and container is not None


# -- the integrated path: Pi's bash in the container drives the robot -------------
_PROGRAM = """
import json
import numpy
from robot import grasp, observe, wait
print(json.dumps({"numpy": numpy.__version__, "wait": wait(steps=2)["steps_used"],
                  "grasp": grasp(arms=["left"])["arms"]["left"]["contact"],
                  "images": observe(cameras=["head"])["images"]}))
"""
# Acts on the robot every argv[2] seconds for argv[1] seconds.
_ACTIVE = """
import sys, time
from robot import wait
total, every = float(sys.argv[1]), float(sys.argv[2])
end = time.monotonic() + total
wait(steps=1)
while time.monotonic() < end:
    time.sleep(min(every, max(0.0, end - time.monotonic())))
    wait(steps=1)
print("active program done")
"""


def _last_json_line(text):
    return [line for line in text.splitlines() if line.startswith("{")][-1]


@pytest.mark.skipif(
    __import__("os").getenv("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1"
    or __import__("shutil").which("node") is None
    or not __import__("os").getenv("ALPHAAPOLLO_PI_PACKAGE"),
    reason="explicit real Podman opt-in, node and ALPHAAPOLLO_PI_PACKAGE required",
)
def test_real_bash_runs_a_program_that_drives_the_robot(tmp_path):
    """The real pieces without a simulator: Pi's ``bash`` in the episode container runs
    a program whose ``robot`` calls are Environment steps of a scripted episode.

    The limits are those of the v1 recipes (120 s, 600 s) unless
    ALPHAAPOLLO_TEST_SHELL_TIMEOUTS="<timeout_s>,<bash_timeout_s>" shortens them.
    """

    import os
    import shutil

    from alphaapollo.domains.robotics.skills import skill_files
    from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
        RuntimeEnvironmentSocket,
    )
    from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools
    from alphaapollo.tool_execution.tools.pi_shell_tools import PiShellTools

    plain_s, robot_s = (
        float(v) for v in os.getenv("ALPHAAPOLLO_TEST_SHELL_TIMEOUTS", "120,600").split(",")
    )
    tool_timeout_s = min(30.0, robot_s / 4)
    rpc, episode = _scripted(tmp_path)
    relay = RobotRelay(max_actions_per_call=64, bash_timeout_s=robot_s)
    pi = PiFileTools(shutil.which("node"), os.environ["ALPHAAPOLLO_PI_PACKAGE"])
    shell = PiShellTools(pi, ShellOptions(timeout_s=plain_s, robot_timeout_s=robot_s))
    readme = ew.workspace_readme(shell=shell, robot_cli=True)
    files = {README: readme, **skill_files()}
    for name, text in files.items():
        (tmp_path / "kit" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "kit" / name).write_text(text)
    workspace = ew.PodmanEpisodeWorkspaceExecutor(
        str(tmp_path / "kit"),
        {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()},
        image=os.environ["ALPHAAPOLLO_READONLY_PODMAN_IMAGE"],
        python_executable=os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
        timeout_s=30,
        pi_tools=pi,
        shell=shell,
    )
    workspace.attach_robot(relay)
    toolset = dt.DefaultToolset(episode)
    executors = {tool_id: toolset for tool_id in dt.EXECUTABLE_TOOL_IDS}
    png = _png()
    env = RobotEnvironment(
        episode=episode,
        instruction=dt.task_message("Stack the blocks."),
        task_id="tower-3",
        benchmark="robodojo",
        tool_bridge=ExecutorToolBridge(
            RoboticsToolExecutor(executors), allowed_tool_ids=tuple(executors)
        ),
        catalog=ToolCatalog((*dt.TOOL_SPECS, dt.FINISH_SPEC)),
        max_episode_steps=200,
        deadline_monotonic=time.monotonic() + 3 * robot_s + 600,
        tool_timeout_s=tool_timeout_s,
        load_artifact=lambda ref: png,
        toolset=toolset,
        toolset_finish_spec=dt.FINISH_SPEC,
        workspace=workspace,
    )
    calls = iter(range(1000))

    def step(name, arguments):
        return env.step(
            {
                "id": f"{name}-{next(calls)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        )

    def bash(command):
        started = time.monotonic()
        transition = step("bash", {"command": command})
        payload = json.loads(transition.observation)
        return transition, payload, time.monotonic() - started

    def turns_since(count):
        return env.execution_evidence["turns"][count:]

    gateway = None
    try:
        env.init(
            EnvironmentContext(
                session_id="toolset",
                actor="solver",
                task_id="tower-3",
                user_prompt=dt.task_message("Stack the blocks."),
                task_payload={},
            )
        )
        gateway = RuntimeEnvironmentSocket(env, tmp_path / ".alphaapollo-environment.json")
        endpoint = json.loads((tmp_path / ".alphaapollo-environment.json").read_text())
        for name, source in (("p.py", _PROGRAM), ("scan.py", _SCAN), ("active.py", _ACTIVE)):
            written = step("write", {"path": f"scripts/{name}", "content": source})
            assert "error" not in json.loads(written.observation), written.observation

        # 1. A program imports numpy and the robot module; its actions are steps.
        before, tick = len(env.execution_evidence["turns"]), rpc.tick
        transition, payload, _ = bash("python scripts/p.py")
        assert not transition.done, transition.observation
        output = json.loads(_last_json_line(payload["result"]))
        assert output["numpy"] and output["wait"] == 2 and output["grasp"] is True, output
        assert output["images"][0].startswith("/workspace/obs/call_")
        rows = turns_since(before)
        assert [row["request"]["tool_id"] for row in rows] == ["bash", "wait", "grasp", "observe"]
        bash_call = rows[0]["request"]["call_id"]
        assert rows[0]["program_actions"] == 3
        for row in rows[1:]:
            assert row["scope"]["origin"] == {"via": "bash", "call_id": bash_call}
        assert rpc.tick > tick
        # The bash result carries the program output and the current camera images.
        labels = [b["text"] for b in env.last_image_blocks() if b["type"] == "text"]
        images = [b for b in env.last_image_blocks() if b["type"] == "image_url"]
        assert labels == ["HEAD", "LEFT_WRIST", "RIGHT_WRIST"] and len(images) == 3
        receipts = [
            json.loads(line)
            for line in workspace._harness.read("receipts.jsonl").decode().splitlines()
        ]
        relayed = [r for r in receipts if r.get("origin")]
        assert [r["tool"] for r in relayed] == ["wait", "grasp", "observe"]
        assert all(r["origin"]["call_id"] == bash_call for r in relayed)

        # 2. No gateway token or endpoint is visible in the container.
        transition, payload, _ = bash(
            f"python scripts/scan.py {endpoint['token']} {endpoint['port']}"
        )
        scan = json.loads(_last_json_line(payload["result"]))
        assert scan["files"] > 1000 and scan["hits"] == [] and scan["environment"] == []
        assert scan["reachable"] is False and scan["in_reply"] is False
        assert scan["interfaces"] == ["lo"] and scan["uid"] == 65532
        assert scan["pythonpath"] == "/opt/robot"

        # 3. A skill script runs through bash against the same Environment.
        before = len(env.execution_evidence["turns"])
        transition, payload, _ = bash(
            "python /workspace/skills/pick_and_place/scripts/pick_place.py --arm left"
            " --pick -0.12 0.05 0.79 --place -0.20 0.10 0.80 --yaw 0 | tail -n 1"
        )
        rows = turns_since(before)
        assert rows[0]["request"]["tool_id"] == "bash" and rows[0]["program_actions"] >= 1
        summary = json.loads(_last_json_line(payload.get("result") or payload.get("error")))
        assert isinstance(summary, dict), payload

        # 4. Acting on the robot all along: allowed past the plain limit, up to the robot
        #    limit (a program idle for the plain limit is stopped, as in 5).
        every = plain_s / 4
        transition, payload, elapsed = bash(f"python scripts/active.py {plain_s + 5:g} {every:g}")
        assert "active program done" in payload.get("result", ""), payload
        assert elapsed > plain_s
        assert workspace.execution_evidence["calls"][-1]["shell"]["timeout_extended"] is True

        # 5. Idle: stopped at the plain limit; the episode and the workspace go on.
        transition, payload, elapsed = bash(f"sleep {plain_s + 30:g}; echo late")
        assert f"Command timed out after {plain_s:g} seconds" in json.dumps(payload), payload
        assert plain_s <= elapsed < plain_s + 25 and not transition.done
        assert workspace.execution_evidence["calls"][-1]["shell"]["timeout_extended"] is False

        # 6. Active, but past the robot limit: stopped there (short timers only), by the
        #    shell or, when an action would not fit before it, by the relay refusing it.
        if robot_s <= 120:
            transition, payload, elapsed = bash(
                f"python scripts/active.py {robot_s + 30:g} {every:g}"
            )
            text = json.dumps(payload)
            assert (
                f"Command timed out after {robot_s:g} seconds" in text
                or "Too little time is left in this bash call" in text
            ), text
            assert robot_s - tool_timeout_s - every <= elapsed < robot_s + 25
            assert not transition.done

        # 7. Orphans re-parented to the container's PID 1 are reaped, not left as zombies.
        for _ in range(5):
            subprocess.run(  # noqa: S603 - fixed engine command
                [
                    *workspace._engine,
                    "exec",
                    workspace._container,
                    "sh",
                    "-c",
                    "sleep 0.2 & exit 0",
                ],
                env=workspace._env,
                check=True,
                timeout=30,
            )
        time.sleep(2)
        transition, payload, _ = bash(
            "grep -l '^State:.*Z' /proc/[0-9]*/status 2>/dev/null | wc -l"
        )
        assert payload["result"].strip().splitlines()[0] == "0", payload

        transition, payload, _ = bash("echo still here")
        assert "still here" in payload.get("result", ""), payload
    finally:
        if gateway is not None:
            gateway.close()
        env.close()
        episode.close()
    assert workspace.execution_evidence["container_removed"] is True
    assert not relay.socket_path.exists()
