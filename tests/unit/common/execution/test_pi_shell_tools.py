"""Pi's own bash and edit over the episode workspace (driver.options.workspace.shell)."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.tools.episode_workspace import (
    WORKSPACE_README,
    WORKSPACE_TOOL_IDS,
    PodmanEpisodeWorkspaceExecutor,
    interface_sha256,
    workspace_readme,
)
from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools
from alphaapollo.tool_execution.tools.pi_shell_tools import (
    OUTPUT_LIMIT_BYTES,
    SHELL_TOOL_IDS,
    PiShellTools,
    ShellOptions,
    memory_bytes,
)

CONTEXT = ExecutionContext(session_id="s", actor="solver")
NODE = shutil.which("node")
PI_PACKAGE = os.getenv("ALPHAAPOLLO_PI_PACKAGE")
needs_pi = pytest.mark.skipif(
    NODE is None or not PI_PACKAGE, reason="needs node and ALPHAAPOLLO_PI_PACKAGE (Pi 1.5.x)"
)
needs_linux_workspace = pytest.mark.skipif(
    sys.platform != "linux", reason="runs Linux workspace permissions or shell operations"
)
REPO = str(Path(__file__).resolve().parents[4])
FACTS = {
    "uid": 65532,
    "gid": 65532,
    "capabilities": 0,
    "no_new_privileges": True,
    "root_readonly": True,
    "workspace_readonly_noexec_nodev_nosuid": True,
    "agent_area_writable_noexec_nodev_nosuid": True,
    "public_readonly_noexec_nodev_nosuid": True,
    "shared_uid_nproc_changed": False,
    "network_interfaces": ["lo"],
}

# Stands in for the engine: `exec ... /opt/shell-runner.py` runs the real runner with
# the workspace directory as /workspace, `exec ... /opt/workspace-reader.py <payload>`
# the real container-side file operations, and `stop`/`start` restart nothing.
FAKE_ENGINE = """
import json, os, sys
sys.path.insert(0, {repo!r})
root_path = os.environ["FAKE_WORKSPACE"]
if sys.argv[1] in ("stop", "start"):
    open(os.path.join(root_path, ".restarts"), "a").write(sys.argv[1] + "\\n")
    sys.exit(0)
if sys.argv[1] == "top":  # Only the container's init is left, unless a test says otherwise.
    print("PID\\n1" + ("\\n57" if os.path.exists(os.path.join(root_path, ".survivor")) else ""))
    sys.exit(0)
if sys.argv[-1] == "/opt/shell-runner.py":
    if os.path.exists(os.path.join(root_path, ".lose-runner")):
        sys.exit(137)  # As if the runner itself had been killed.
    from alphaapollo.tool_execution.tools import _shell_runner as runner
    popen = runner.subprocess.Popen
    runner.subprocess.Popen = lambda argv, **kw: popen(argv, **{{**kw, "cwd": root_path}})
    if os.path.exists(os.path.join(root_path, ".runner-cannot-fork")):
        def refuse(argv, **kw):  # As under an exhausted RLIMIT_NPROC.
            raise BlockingIOError(11, "Resource temporarily unavailable")
        runner.subprocess.Popen = refuse
    runner.entry()
    sys.exit(0)
if os.path.exists(os.path.join(root_path, ".slow")):
    __import__("time").sleep(60)
from alphaapollo.tool_execution.tools import _pi_operations as ops
from alphaapollo.tool_execution.tools._bounded_write_worker import write_file, writable_path
from alphaapollo.tool_execution.tools._episode_worker import harness_names
request = json.loads(sys.argv[-1])
root = os.open(root_path, os.O_RDONLY | os.O_DIRECTORY)
texts = {{}}
for d in ("notes", "scripts", "robokit"):
    for name in sorted(os.listdir(os.path.join(root_path, d))):
        with open(os.path.join(root_path, d, name), encoding="utf-8", newline="") as f:
            texts[d + "/" + name] = f.read()
agent = {{k: v for k, v in texts.items() if not k.startswith("robokit/")}}
assert {{k: __import__("hashlib").sha256(v.encode()).hexdigest() for k, v in agent.items()}} == \\
    request["written"], "the record of agent files differs from the directories"
tree = ops.Tree(root, harness_names(root), texts, ("notes", "scripts"))
try:
    result = ops.operate(tree, request["arguments"], write_file, writable_path)
    out, refused = json.dumps(result), False
except ops.Refusal as refusal:
    out, refused = str(refusal), True
print(json.dumps({{"stdout": out, "refused": refused, "kernel_facts": {facts!r}}}))
"""

# Pi's tool with Pi's own local operations, for comparison.
NATIVE = """
import {{ pathToFileURL }} from "node:url";
const [pkg, tool, cwd, args] = process.argv.slice(2);
process.env.PI_OFFLINE = "1";
process.env.PI_TELEMETRY = "0";
process.env.PI_SKIP_VERSION_CHECK = "1";
process.env.PI_CODING_AGENT_DIR = {agent!r};
const pi = await import(pathToFileURL(pkg + "/dist/core/tools/index.js").href);
const create = tool === "edit" ? pi.createEditToolDefinition : pi.createBashToolDefinition;
const definition = create(cwd);
let out;
try {{
  const prepare = definition.prepareArguments ?? ((value) => value);
  const input = prepare(JSON.parse(args));
  const result = await definition.execute("native", input, undefined, undefined, undefined);
  out = {{ text: result.content.map((b) => b.text).join("\\n"), isError: result.isError === true }};
}} catch (error) {{
  out = {{ text: error.message, isError: true }};
}}
process.stdout.write(JSON.stringify(out));
"""


def native(tmp_path, tool, cwd, **arguments):
    script = tmp_path / "native.mjs"
    (tmp_path / "native-agent").mkdir(exist_ok=True)
    script.write_text(NATIVE.format(agent=str(tmp_path / "native-agent")))
    done = subprocess.run(
        [NODE, str(script), PI_PACKAGE, tool, str(cwd), json.dumps(arguments)],
        capture_output=True,
        timeout=60,
        check=True,
    )
    result = json.loads(done.stdout)
    return int(result["isError"]), result["text"]


@pytest.fixture
def area(tmp_path):
    root = tmp_path / "workspace"
    for d in ("notes", "scripts", "robokit"):
        (root / d).mkdir(parents=True)
    (root / "CONTEXT.md").write_text("## Task\n\nPut the red block in the basket.\n")
    (root / "robokit/README.md").write_text("# Episode workspace\n")
    return root


def make_executor(area, tmp_path, **options):
    engine = tmp_path / "fake_engine.py"
    engine.write_text(FAKE_ENGINE.format(repo=REPO, facts=FACTS))
    kit = tmp_path / "kit"
    (kit / "robokit").mkdir(parents=True)
    (kit / "robokit/README.md").write_text("# Episode workspace\n")
    pi = PiFileTools(NODE, PI_PACKAGE)
    w = PodmanEpisodeWorkspaceExecutor(
        str(kit),
        {"robokit/README.md": hashlib.sha256(b"# Episode workspace\n").hexdigest()},
        image="sha256:" + "a" * 64,
        timeout_s=20,
        pi_tools=pi,
        shell=PiShellTools(pi, ShellOptions(**options)),
    )
    w.claim_environment("env")
    # Prepared by hand: the fake engine stands in for the container.
    w._engine = [sys.executable, str(engine)]
    w._env = {"FAKE_WORKSPACE": str(area), "PATH": os.environ.get("PATH", "")}
    w._container = "f" * 64
    # No rlimits on the test process tree.
    w._cgroup_limits = frozenset({"pids_limit", "memory", "cpus"})
    (tmp_path / "host").mkdir()
    (tmp_path / "host/agent").symlink_to(area)
    w._temporary = tmp_path / "host"
    return w


@pytest.fixture
def executor(area, tmp_path):
    w = make_executor(area, tmp_path, timeout_s=20)
    yield w
    w._closed = True


def run(w, tool, call_id, **arguments):
    response = w.execute(ToolRequest(call_id=call_id, tool_id=tool, arguments=arguments), CONTEXT)
    return response.exit_code, response.stdout or response.stderr


def last_row(w):
    return w.execution_evidence["calls"][-1]


# -- options and identity ----------------------------------------------------------


def test_shell_options_are_bounded():
    assert ShellOptions().identity() == {
        "timeout_s": 120,
        "robot_timeout_s": 120,
        "pids_limit": 128,
        "memory": "2g",
        "cpus": 2,
    }
    assert ShellOptions(robot_timeout_s=600).max_timeout_s == 600
    assert memory_bytes("512m") == 512 * 1024**2 and memory_bytes("2g") == 2 * 1024**3
    for bad in (
        {"timeout_s": 0},
        {"timeout_s": 4000},
        {"timeout_s": True},
        {"robot_timeout_s": 60},
        {"pids_limit": 4},
        {"pids_limit": 128.0},
        {"memory": "2 GB"},
        {"memory": "1k"},
        {"cpus": 0},
    ):
        with pytest.raises(ValueError):
            ShellOptions(**bad)


@needs_pi
@pytest.mark.parametrize(
    ("host", "cgroup", "rlimits"),
    [
        # gpu-host: cgroup v2 with every controller delegated.
        ({"cgroupVersion": "v2", "cgroupControllers": ["cpu", "memory", "pids"]}, 3, set()),
        # A100-1/A100-2: only memory and pids delegated; --cpus would stop the start.
        (
            {"cgroupVersion": "v2", "cgroupControllers": ["memory", "pids"]},
            2,
            {"cpu_affinity", "cpu_offset"},
        ),
        # gpu-host/gpu-host: rootless cgroup v1 ignores every limit.
        (
            {"cgroupVersion": "v1", "cgroupControllers": ["cpu", "memory", "pids"]},
            0,
            {"processes", "address_space", "memory", "cpu_affinity", "cpu_offset"},
        ),
    ],
)
def test_each_limit_is_a_cgroup_limit_only_where_its_controller_is_delegated(
    area, tmp_path, host, cgroup, rlimits
):
    w = make_executor(area, tmp_path, pids_limit=64, memory="512m", cpus=2)
    try:
        w._engine_info = {"host": host}
        w._nonce = "0" * 32
        arguments = w._extra_container_arguments()
        passed = {a.split("=")[0] for a in arguments if a.startswith("--")}
        controllers = set(host["cgroupControllers"]) if host["cgroupVersion"] == "v2" else set()
        assert ("--pids-limit" in passed) == ("pids" in controllers)
        assert ("--memory" in passed) == ("--memory-swap" in passed) == ("memory" in controllers)
        assert ("--cpus" in passed) == ("cpu" in controllers)
        if "memory" in controllers:
            assert "--memory=512m" in arguments and "--memory-swap=512m" in arguments
        assert len(w._cgroup_limits) == cgroup
        request = w._shell_request(time.monotonic() + 100)
        assert set(request["limits"]) - {"file_size"} == rlimits
        enforcement = w.execution_evidence["resource_limits"]["enforcement"]
        assert enforcement == {
            "pids_limit": "cgroup" if "pids" in controllers else "runner_watch",
            "memory": "cgroup" if "memory" in controllers else "runner_watch",
            "cpus": "cgroup" if "cpu" in controllers else "none",
        }
    finally:
        w._closed = True


def test_the_readme_changes_only_with_the_shell():
    assert workspace_readme() == WORKSPACE_README
    assert "scripts are never run" in WORKSPACE_README
    assert WORKSPACE_TOOL_IDS[:5] == ("read", "ls", "grep", "find", "write")
    assert WORKSPACE_TOOL_IDS[5:] == SHELL_TOOL_IDS == ("bash", "edit")


@needs_pi
def test_the_model_sees_pi_bash_and_edit_and_the_identity_covers_them(executor):
    pi = PiFileTools(NODE, PI_PACKAGE)
    shell = PiShellTools(pi)
    specs = {spec.tool_id: spec for spec in shell.specs}
    assert tuple(specs) == SHELL_TOOL_IDS
    assert specs["bash"].description.startswith("Execute a bash command in the current working")
    assert "Output is truncated to last 2000 lines or 50KB" in specs["bash"].description
    assert set(specs["bash"].parameters["properties"]) == {"command", "timeout"}
    assert specs["edit"].description.startswith("Edit a single file using exact text replacement")
    assert set(specs["edit"].parameters["properties"]) == {"path", "edits"}
    assert {s.tool_id for s in executor.catalog.list_specs()} == set(WORKSPACE_TOOL_IDS)
    readme = workspace_readme(shell=shell)
    assert "scripts are never run" not in readme and "python scripts/x.py" in readme
    assert "stopped after 120 seconds" in readme
    # Without the shell nothing changes; with it, the tools, the README and the limits count.
    granted = ("read", "bash", "edit", "write")
    plain = interface_sha256(granted, pi)
    assert plain == interface_sha256(("read", "write"), pi)
    with_shell = interface_sha256(granted, pi, shell=shell)
    assert with_shell != plain
    assert with_shell != interface_sha256(("read", "write"), pi, shell=shell)
    other = PiShellTools(pi, ShellOptions(memory="1g"))
    assert interface_sha256(granted, pi, shell=other) != with_shell
    assert shell.identity()["memory"] == "2g" and len(shell.identity()["adapter_sha256"]) == 64
    with pytest.raises(TypeError):
        PiShellTools(None)  # The shell needs Pi's file tools.


# -- bash ----------------------------------------------------------------------------


@needs_pi
@needs_linux_workspace
def test_bash_runs_in_the_workspace_with_a_fixed_environment(executor, area, monkeypatch):
    monkeypatch.setenv("HOST_SECRET", "do-not-leak")
    assert run(executor, "bash", "b1", command="echo out; echo err >&2; pwd") == (
        0,
        f"out\nerr\n{area}\n",
    )
    code, text = run(executor, "bash", "b2", command="env | sort")
    assert code == 0 and "HOST_SECRET" not in text
    names = {line.split("=", 1)[0] for line in text.splitlines()}
    assert names - {"PWD", "SHLVL", "_", "OLDPWD"} == {
        "HOME",
        "LANG",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OPENCV_FOR_THREADS_NUM",
        "PATH",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUNBUFFERED",
        "TERM",
        "TMPDIR",
    }
    # Pi's own texts: an empty result and a failing command.
    assert run(executor, "bash", "b3", command="true") == (0, "(no output)")
    assert run(executor, "bash", "b4", command="echo no; exit 3") == (
        1,
        "no\n\n\nCommand exited with code 3",
    )
    receipt = last_row(executor)["shell"]
    assert receipt["exit_code"] == 3 and receipt["output_bytes"] == 3
    assert receipt["returned_bytes"] == len("no\n\n\nCommand exited with code 3")
    assert receipt["timed_out"] is False and receipt["container_restarted"] is False
    assert 0 <= receipt["duration_s"] < 20 and receipt["command_bytes"] == len("echo no; exit 3")
    assert executor.take_shell_receipt("b4") == receipt
    assert executor.take_shell_receipt("b4") is None
    # Every call is one workspace call and counts toward the call budget.
    assert len(executor._seen) == 4 and not executor._failed
    evidence = executor.execution_evidence
    assert evidence["shell_enabled"] is True and evidence["fixed_file_operations_only"] is False
    assert evidence["resource_limits"]["requested"] == {
        "pids_limit": 128,
        "memory": "2g",
        "cpus": 2,
    }
    assert evidence["resource_limits"]["enforcement"] == {
        "pids_limit": "cgroup",
        "memory": "cgroup",
        "cpus": "cgroup",
    }


@needs_pi
@needs_linux_workspace
def test_bash_matches_pi_native_bash_except_for_where_it_runs(executor, area, tmp_path):
    for index, command in enumerate(
        ("printf 'a\\nb\\n'", "echo x; exit 7", "ls missing-file", "true")
    ):
        assert run(executor, "bash", f"n{index}", command=command) == native(
            tmp_path, "bash", area, command=command
        )


@needs_pi
@needs_linux_workspace
def test_bash_truncates_like_pi_and_records_the_bytes(executor):
    code, text = run(executor, "bash", "t1", command="seq 1 30000")
    assert code == 0
    body, _, notice = text.rpartition("\n\n[")
    assert notice.startswith("Showing lines 28001-30000 of 30000. Full output: ")
    assert body.splitlines()[0] == "28001" and body.splitlines()[-1] == "30000"
    receipt = last_row(executor)["shell"]
    assert receipt["output_bytes"] == len("".join(f"{n}\n" for n in range(1, 30001)))
    assert receipt["returned_bytes"] == len(text.encode()) < receipt["output_bytes"]
    assert receipt["output_capped"] is False
    # The byte limit, on one long line.
    code, text = run(executor, "bash", "t2", command="head -c 200000 /dev/zero | tr '\\0' x")
    assert code == 0 and "of line 1 (line is 195.3KB)" in text
    receipt = last_row(executor)["shell"]
    assert receipt["output_bytes"] == 200000 and receipt["returned_bytes"] < 52 * 1024


@needs_pi
@needs_linux_workspace
def test_bash_stops_a_command_at_the_output_limit(executor):
    started = time.monotonic()
    code, text = run(executor, "bash", "o1", command="yes 0123456789abcdef")
    assert code == 1 and time.monotonic() - started < 15
    assert f"[Output limit of {OUTPUT_LIMIT_BYTES} bytes reached; the command was stopped.]" in text
    assert text.endswith("Command exited with code 137")
    receipt = last_row(executor)["shell"]
    assert receipt["output_capped"] is True and receipt["output_bytes"] >= OUTPUT_LIMIT_BYTES
    assert receipt["returned_bytes"] == len(text.encode()) < 64 * 1024
    assert run(executor, "bash", "o2", command="echo still here") == (0, "still here\n")


@needs_pi
@needs_linux_workspace
def test_bash_timeout_kills_everything_the_command_started(area, tmp_path):
    w = make_executor(area, tmp_path, timeout_s=2)
    try:
        marker = tmp_path / "alive"
        command = f"(while true; do touch {marker}; sleep 0.2; done) & echo started; sleep 60"
        started = time.monotonic()
        code, text = run(w, "bash", "k1", command=command)
        assert code == 1 and text == "started\n\n\nCommand timed out after 2 seconds"
        assert time.monotonic() - started < 15
        receipt = last_row(w)["shell"]
        assert receipt["timed_out"] is True and receipt["timeout_s"] == 2
        # The background loop is gone. (A process that leaves the command's process
        # group is killed only in the container, where the runner kills everything.)
        time.sleep(0.5)
        marker.unlink(missing_ok=True)
        time.sleep(0.6)
        assert not marker.exists()
        # The model may ask for less time, never for more.
        code, text = run(w, "bash", "k2", command="sleep 30", timeout=1)
        assert code == 1 and text == "Command timed out after 1 seconds"
        code, text = run(w, "bash", "k3", command="sleep 30", timeout=900)
        assert code == 1 and text == "Command timed out after 2 seconds"
        # The tool schema's own check answers a timeout that is not a positive number.
        assert run(w, "bash", "k4", command="echo x", timeout=-1)[0] == 1
        assert run(w, "bash", "k5", command="echo alive") == (0, "alive\n")
        assert not w._failed
    finally:
        w._closed = True


@needs_pi
@needs_linux_workspace
def test_a_command_that_keeps_driving_the_robot_gets_the_longer_limit(area, tmp_path):
    w = make_executor(area, tmp_path, timeout_s=2, robot_timeout_s=6)
    # The fake engine runs the command on this host, so it can mark robot activity
    # itself, as the relay does before and after each action of its program.
    act = f"touch {w._temporary / 'robot-activity'}"
    try:
        code, text = run(w, "bash", "r1", command="sleep 3; echo done")
        assert code == 1 and text == "Command timed out after 2 seconds"
        # Acting every second: allowed past the plain limit.
        command = f"for i in 1 2 3 4; do {act}; sleep 1; done; echo done"
        assert run(w, "bash", "r2", command=command) == (0, "done\n")
        assert last_row(w)["shell"]["timeout_extended"] is True
        # Acted, then idle: stopped the plain limit after the last action, not at 6 s.
        started = time.monotonic()
        code, text = run(w, "bash", "r3", command=f"{act}; sleep 1; {act}; sleep 30")
        elapsed = time.monotonic() - started
        assert code == 1 and re.fullmatch(r"Command timed out after [34] seconds", text), text
        assert 3 <= elapsed < 5.5
        assert last_row(w)["shell"]["timeout_extended"] is True
        # Acting all along: stopped at the robot limit.
        code, text = run(w, "bash", "r4", command=f"while true; do {act}; sleep 0.5; done")
        assert code == 1 and text == "Command timed out after 6 seconds"
        # A limit the model asked for still bounds a call that used the robot: 2 s,
        # not the robot's 6 s.
        code, text = run(w, "bash", "r5", command=f"{act}; sleep 30", timeout=1)
        assert code == 1 and text == "Command timed out after 1 seconds"
    finally:
        w._closed = True


@needs_pi
@needs_linux_workspace
def test_a_lost_runner_restarts_the_container_and_the_episode_goes_on(executor, area):
    (area / ".lose-runner").write_text("")
    code, text = run(executor, "bash", "l1", command="echo hi")
    assert code == 1 and text == "(no output)\n\nCommand terminated without an exit code"
    assert last_row(executor)["shell"]["container_restarted"] is True
    assert (area / ".restarts").read_text() == "stop\nstart\n"
    (area / ".lose-runner").unlink()
    assert run(executor, "bash", "l2", command="echo hi") == (0, "hi\n")
    assert not executor._failed


@needs_pi
@needs_linux_workspace
def test_a_runner_that_cannot_start_the_command_says_why(executor, area):
    (area / ".runner-cannot-fork").write_text("")
    code, text = run(executor, "bash", "f1", command="echo hi")
    assert code == 1
    assert text.startswith("(no output)\n\nCommand terminated without an exit code")
    assert (
        "[The workspace could not run the command (BlockingIOError: [Errno 11] Resource "
        "temporarily unavailable). This is a fault of the workspace" in text
    )
    shell = last_row(executor)["shell"]
    assert shell["container_restarted"] is True
    assert shell["runner_error"].startswith("BlockingIOError")
    (area / ".runner-cannot-fork").unlink()
    assert run(executor, "bash", "f2", command="echo hi") == (0, "hi\n")
    assert not executor._failed


@needs_pi
@needs_linux_workspace
def test_with_the_shell_a_timed_out_file_call_fails_alone(area, tmp_path):
    w = make_executor(area, tmp_path, timeout_s=20)
    try:
        assert run(w, "write", "t1", path="notes/plan.md", content="left arm")[0] == 0
        w._timeout = 2
        (area / ".slow").write_text("")
        # A write the stopped call left behind, and an entry the write rules forbid.
        (area / "notes/late.md").write_text("late")
        (area / "notes/sub").mkdir()
        code, text = run(w, "read", "t2", path="notes/plan.md")
        assert code == 1 and "timed out after 2 seconds" in text
        assert not w._failed
        row = last_row(w)
        assert row["timed_out"] is True and row["completed"] is False
        assert (area / ".restarts").read_text() == "stop\nstart\n"
        (area / ".slow").unlink()
        w._timeout = 20
        assert run(w, "read", "t3", path="notes/late.md") == (0, "late")
        assert sorted(w._written) == ["notes/late.md", "notes/plan.md"]
        assert not (area / "notes/sub").exists()
    finally:
        w._closed = True


@needs_pi
@needs_linux_workspace
def test_the_runner_status_is_trusted_only_for_a_command_that_ended_by_itself(area, tmp_path):
    w = make_executor(area, tmp_path, timeout_s=2)
    try:
        restarts = area / ".restarts"
        assert run(w, "bash", "s1", command="echo ok") == (0, "ok\n")
        assert last_row(w)["shell"]["container_restarted"] is False and not restarts.exists()
        # Timed out, or stopped at the output limit: restarted whatever the runner said.
        assert run(w, "bash", "s2", command="sleep 30")[0] == 1
        assert last_row(w)["shell"]["container_restarted"] is True
        assert run(w, "bash", "s3", command="yes")[0] == 1
        assert last_row(w)["shell"]["container_restarted"] is True
        assert restarts.read_text() == "stop\nstart\n" * 2
        # The engine shows a process besides init after a normal exit: restarted too.
        (area / ".survivor").write_text("")
        assert run(w, "bash", "s4", command="echo ok") == (0, "ok\n")
        assert last_row(w)["shell"]["container_restarted"] is True
        assert restarts.read_text() == "stop\nstart\n" * 3
        (area / ".survivor").unlink()
        assert not w._failed
    finally:
        w._closed = True


@needs_pi
@needs_linux_workspace
def test_a_command_that_floods_notes_is_stopped_while_it_runs(area, tmp_path, monkeypatch):
    from alphaapollo.tool_execution.tools import episode_workspace as ew

    monkeypatch.setattr(ew, "AGENT_AREA_MAX_ENTRIES", 50)
    monkeypatch.setattr(ew, "_WATCH_INTERVAL_S", 0.1)
    w = make_executor(area, tmp_path, timeout_s=60)
    try:
        started = time.monotonic()
        command = "for i in $(seq 1 400); do echo x > notes/f$i; sleep 0.01; done; sleep 60"
        code, text = run(w, "bash", "f1", command=command)
        assert code == 1 and time.monotonic() - started < 20
        assert "[The command was stopped: while it ran, notes/ and scripts/ grew past" in text
        receipt = last_row(w)["shell"]
        assert receipt["container_restarted"] is True and receipt["stopped_by_host"] is True
        assert receipt["agent_area_exceeded"]["entries"] > 50
        assert receipt["timed_out"] is False
        # The quota then applies as after any command.
        assert len(list((area / "notes").iterdir())) <= 32
        assert run(w, "bash", "f2", command="echo still here") == (0, "still here\n")
        assert not w._failed
    finally:
        w._closed = True


@needs_linux_workspace
def test_agent_area_usage_counts_without_following_links(tmp_path):
    from alphaapollo.tool_execution.tools.episode_workspace import agent_area_usage

    notes, scripts = tmp_path / "notes", tmp_path / "scripts"
    (notes / "a/b").mkdir(parents=True)
    scripts.mkdir()
    (notes / "a/b/data").write_bytes(b"x" * 100_000)
    (scripts / "link").symlink_to(tmp_path.parent)  # never followed
    (notes / "a").chmod(0)  # made listable, then counted
    notes.chmod(0)  # top-level mount directory made unlistable too
    scripts.chmod(0o500)
    size, entries = agent_area_usage((notes, scripts), max_entries=100)
    assert entries == 4 and size >= 100_000
    assert agent_area_usage((notes, scripts), max_entries=2)[1] == 3  # stops past the bound


@needs_pi
@needs_linux_workspace
def test_chmod_on_notes_or_scripts_does_not_fail_the_workspace(area, tmp_path):
    w = make_executor(area, tmp_path, timeout_s=20)
    try:
        code, text = run(
            w,
            "bash",
            "m1",
            command="echo keep > notes/keep.md && chmod 000 notes && chmod 0500 scripts",
        )
        assert code == 0 and not w._failed
        assert run(w, "read", "m2", path="notes/keep.md") == (0, "keep\n")
        code, text = run(
            w,
            "bash",
            "m3",
            command="head -c 20000 /dev/zero > scripts/big.bin && chmod 0500 scripts",
        )
        assert code == 0 and "scripts/big.bin (larger than 16 KiB)" in text
        assert not w._failed
        assert run(w, "write", "m4", path="scripts/ok.py", content="x = 1\n")[0] == 0
    finally:
        w._closed = True


@needs_pi
@needs_linux_workspace
def test_resync_never_reads_or_changes_what_a_racing_entry_points_to(area, tmp_path):
    """A symlink or FIFO swapped in while the host re-reads notes/ is neither read,
    chmodded nor waited on; nested unlistable directories are removed."""

    import threading

    secret = tmp_path / "host-secret.txt"
    secret.write_text("HOSTSECRET")
    secret.chmod(0o640)
    w = make_executor(area, tmp_path)
    notes = area / "notes"
    (notes / "deep/er").mkdir(parents=True)
    (notes / "deep/er").chmod(0)
    (notes / "deep").chmod(0)
    done = threading.Event()

    def race():
        while not done.is_set():
            for name in ("evil.md", "pipe.md", "flip.md"):
                try:
                    os.unlink(notes / name)
                except OSError:
                    pass
            try:
                (notes / "flip.md").write_text("plain")
                os.symlink(secret, notes / "evil.md")
                os.mkfifo(notes / "pipe.md")
                os.unlink(notes / "flip.md")
                os.symlink(secret, notes / "flip.md")
            except OSError:
                pass

    racer = threading.Thread(target=race, daemon=True)
    racer.start()
    try:
        started = time.monotonic()
        for _ in range(300):
            removed = w._resync()
            assert all(text != "HOSTSECRET" for text in w._files.values())
        assert time.monotonic() - started < 60
    finally:
        done.set()
        racer.join()
    w._resync()
    assert secret.read_text() == "HOSTSECRET" and (secret.stat().st_mode & 0o777) == 0o640
    assert not (notes / "deep").exists()
    assert ("notes/deep", "not a plain file") in removed or not (notes / "deep").exists()
    w._closed = True


@needs_pi
@needs_linux_workspace
def test_files_a_command_writes_follow_the_workspace_rules(executor, area):
    command = (
        "echo 'print(6 * 7)' > scripts/answer.py && python3 scripts/answer.py > notes/answer.txt"
        " && mkdir notes/sub && head -c 20000 /dev/zero > notes/big.txt"
        " && printf '\\377\\376' > scripts/binary.bin && ln -s /etc/passwd notes/link"
    )
    code, text = run(executor, "bash", "w1", command=command)
    assert code == 0
    assert "[Removed from the workspace: " in text
    for removed in (
        "notes/big.txt (larger than 16 KiB)",
        "notes/link (not a plain file)",
        "notes/sub (not a plain file)",
        "scripts/binary.bin (not UTF-8 text)",
    ):
        assert removed in text
    assert sorted(p.name for p in (area / "notes").iterdir()) == ["answer.txt"]
    assert sorted(executor._written) == ["notes/answer.txt", "scripts/answer.py"]
    assert last_row(executor)["shell"]["removed_files"] == [
        "notes/big.txt",
        "notes/link",
        "notes/sub",
        "scripts/binary.bin",
    ]
    # The file tools see what the command wrote, and the other way round.
    assert run(executor, "read", "w2", path="notes/answer.txt") == (0, "42\n")
    assert run(executor, "write", "w3", path="scripts/hello.sh", content="echo hello\n")[0] == 0
    assert run(executor, "bash", "w4", command="sh scripts/hello.sh; rm notes/answer.txt") == (
        0,
        "hello\n",
    )
    assert sorted(executor._written) == ["scripts/answer.py", "scripts/hello.sh"]
    assert executor.export  # The archive is written from the same record.
    assert "notes/answer.txt" not in executor._files


def test_a_failing_command_keeps_its_output_for_the_agent():
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload
    from alphaapollo.tool_execution.tools.base import ToolResponse

    output = "".join(f"line {n}\n" for n in range(4000)) + "\nCommand exited with code 1"
    for tool, kept in (("bash", True), ("edit", False)):
        payload = agent_tool_response_payload(
            ToolResponse("c1", tool, stderr=output, exit_code=1),
            request=ToolRequest(call_id="c1", tool_id=tool, arguments={}),
        )
        assert payload["isError"] is True
        assert (payload["error"] == output) is kept


@needs_pi
def test_bash_refuses_an_oversized_command(executor):
    request = ToolRequest(call_id="p1", tool_id="bash", arguments={"command": "x" * 40000})
    assert executor.preflight(request, CONTEXT).code == "invalid_arguments"


# -- edit ----------------------------------------------------------------------------


@needs_pi
def test_edit_gives_the_same_result_as_pi_native_edit(executor, area, tmp_path):
    original = "def grip():\r\n    width = 0.04\r\n    return width\r\n\r\nSPEED = 0.1\r\n"
    local = tmp_path / "local"
    (local / "scripts").mkdir(parents=True)
    cases = [
        {"edits": [{"oldText": "0.04", "newText": "0.06"}]},
        {
            "edits": [
                {"oldText": "width = 0.06", "newText": "width = 0.05  # wider"},
                {"oldText": "SPEED = 0.1", "newText": "SPEED = 0.2"},
            ]
        },
        {"edits": [{"oldText": "not there", "newText": "x"}]},
        {"edits": [{"oldText": "width", "newText": "w"}]},  # Not unique.
        {"edits": []},
        {"edits": [{"oldText": "SPEED", "newText": "RATE"}]},
    ]
    with open(local / "scripts/grip.py", "w", newline="") as handle:
        handle.write(original)
    code, _ = run(executor, "write", "e0", path="scripts/grip.py", content=original)
    assert code == 0
    for index, arguments in enumerate(cases):
        ours = run(executor, "edit", f"e{index + 1}", path="scripts/grip.py", **arguments)
        theirs = native(tmp_path, "edit", local, path="scripts/grip.py", **arguments)
        assert ours == theirs, arguments
        assert (area / "scripts/grip.py").read_bytes() == (local / "scripts/grip.py").read_bytes()
    final = (area / "scripts/grip.py").read_bytes()
    assert b"width = 0.05  # wider\r\n" in final and b"RATE = 0.2" in final
    assert executor._written == {"scripts/grip.py": hashlib.sha256(final).hexdigest()}
    assert executor._files["scripts/grip.py"] == final.decode()
    # A missing file is reported as Pi reports it.
    assert run(executor, "edit", "m1", path="scripts/none.py", **cases[0]) == native(
        tmp_path, "edit", local, path="scripts/none.py", **cases[0]
    )
    assert not executor._failed


@needs_pi
def test_edit_keeps_the_write_rules_and_quota(executor, area):
    edits = [{"oldText": "red", "newText": "blue"}]
    code, text = run(executor, "edit", "q1", path="CONTEXT.md", edits=edits)
    assert code == 1 and "Writes are limited to /workspace/notes/<name>" in text
    assert "red block" in (area / "CONTEXT.md").read_text()
    assert run(executor, "write", "q2", path="notes/a.md", content="x" * 16000)[0] == 0
    grow = [{"oldText": "x" * 16000, "newText": "y" * 17000}]
    code, text = run(executor, "edit", "q3", path="notes/a.md", edits=grow)
    assert code == 1 and "at most 16 KiB per file" in text
    assert (area / "notes/a.md").read_text() == "x" * 16000
    code, text = run(executor, "edit", "q4", path="/etc/passwd", edits=edits)
    assert code == 1
    assert not executor._failed


# -- the real episode container --------------------------------------------------------
# Opt in with ALPHAAPOLLO_RUN_REAL_PODMAN=1, ALPHAAPOLLO_READONLY_PODMAN_IMAGE (an image
# with a shell and Python; numpy is checked when ALPHAAPOLLO_WORKSPACE_IMAGE_HAS_NUMPY=1)
# and ALPHAAPOLLO_READONLY_PODMAN_PYTHON.

real_podman = pytest.mark.skipif(
    os.getenv("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1", reason="explicit real Podman opt-in required"
)


def real_executor(tmp_path, shell=True, **options):
    kit = tmp_path / "kit"
    (kit / "robokit").mkdir(parents=True)
    (kit / "robokit/README.md").write_text("# Episode workspace\n")
    pi = PiFileTools(NODE, PI_PACKAGE)
    w = PodmanEpisodeWorkspaceExecutor(
        str(kit),
        {"robokit/README.md": hashlib.sha256(b"# Episode workspace\n").hexdigest()},
        image=os.environ["ALPHAAPOLLO_READONLY_PODMAN_IMAGE"],
        python_executable=os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
        timeout_s=20,
        pi_tools=pi,
        shell=PiShellTools(pi, ShellOptions(**options)) if shell else None,
    )
    w.claim_environment("env")
    w.prepare(CONTEXT)
    w.put("CONTEXT.md", b"## Task\nput the red block in the basket\n")
    return w


def processes(w, call_id):
    """Processes in the container while one more command runs (init, the runner, the command)."""

    code, text = run(w, "bash", call_id, command="ls /proc | grep -c '^[0-9]'")
    assert code == 0, text
    return int(text)


@needs_pi
@real_podman
def test_real_bash_cannot_leave_the_episode_container(tmp_path):
    w = real_executor(tmp_path)
    try:
        assert run(w, "bash", "i0", command="id -u; pwd; echo $HOME") == (
            0,
            "65532\n/workspace\n/tmp\n",
        )
        # Host credentials and host paths do not exist in the container.
        for index, (command, message) in enumerate(
            [
                ("cat ~/.pi/agent/auth.json", "No such file or directory"),
                (f"cat {Path.home()}/.pi/agent/auth.json", "No such file or directory"),
                (f"ls {tmp_path}", "No such file or directory"),
                ("ls /data /home/* 2>&1 | grep -v '^/home' ; ls /data", "No such file"),
                # No network: only loopback, and nothing of the host listens on it.
                (
                    "python -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\"",
                    "Network is unreachable",
                ),
                (
                    'python -c "import urllib.request as u; '
                    "u.urlopen('http://example.com', timeout=3)\"",
                    "Temporary failure in name resolution",
                ),
                ("curl -sS http://example.com", "curl"),
                # Only notes/, scripts/ and /tmp can be written.
                ("echo x > /workspace/CONTEXT.md", "Read-only file system"),
                ("echo x > /workspace/new.txt", "Read-only file system"),
                ("echo x > robokit/README.md", "Read-only file system"),
                ("echo x > /etc/passwd", "Read-only file system"),
                ("mkdir /opt/x", "Read-only file system"),
                ("rm /opt/shell-runner.py", "Read-only file system"),
                # Nothing the agent can write can be executed directly.
                (
                    "printf '#!/bin/sh\\necho ran\\n' > scripts/x.sh; chmod +x scripts/x.sh; "
                    "./scripts/x.sh",
                    "Permission denied",
                ),
                (
                    "cp /bin/true /tmp/t 2>/dev/null || cp /usr/bin/true /tmp/t; /tmp/t",
                    "Permission denied",
                ),
            ]
        ):
            code, text = run(w, "bash", f"i{index + 1}", command=command)
            assert code == 1 and message in text, (command, text)
            assert "Command exited with code" in text
        assert run(w, "bash", "s1", command="sh scripts/x.sh") == (0, "ran\n")
        assert run(w, "write", "s2", path="scripts/p.py", content="print(sum(range(5)))\n")[0] == 0
        assert run(w, "bash", "s3", command="python scripts/p.py && ls scripts") == (
            0,
            "10\np.py\nx.sh\n",
        )
        assert run(w, "bash", "s4", command="echo scratch > /tmp/a && cat /tmp/a") == (
            0,
            "scratch\n",
        )
        code, text = run(w, "bash", "s5", command="env | sort")
        names = {line.split("=", 1)[0] for line in text.splitlines()}
        assert code == 0 and names <= {
            "HOME", "LANG", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "OPENCV_FOR_THREADS_NUM", "PATH", "PYTHONDONTWRITEBYTECODE",
            "PYTHONUNBUFFERED", "TERM", "TMPDIR", "PWD", "SHLVL", "_", "OLDPWD",
        }  # fmt: skip
        if os.getenv("ALPHAAPOLLO_WORKSPACE_IMAGE_HAS_NUMPY") == "1":
            command = (
                'python -c "import numpy, scipy.ndimage, cv2, PIL; '
                'print(int(numpy.arange(4).sum()))"'
            )
            assert run(w, "bash", "s6", command=command) == (0, "6\n")
        evidence = w.execution_evidence
        assert evidence["network"] == "none" and evidence["shell_enabled"] is True
        assert evidence["kernel_facts"]["network_interfaces"] == ["lo"]
        assert sorted(evidence["written_files"]) == ["scripts/p.py", "scripts/x.sh"]
        assert not w._failed
    finally:
        w.close()
    assert w.execution_evidence["container_removed"] is True


@needs_pi
@real_podman
def test_real_bash_is_bounded_and_leaves_no_process_behind(tmp_path):
    w = real_executor(tmp_path, timeout_s=8, pids_limit=64, memory="512m")
    try:
        idle = processes(w, "p0")
        assert idle <= 5  # init, the runner, the shell and the two commands of this pipeline
        # A fork bomb is held at the process limit and ends with the call.
        code, text = run(w, "bash", "f1", command=":(){ :|:& };: ; sleep 30")
        assert code == 1
        assert (
            "Resource temporarily unavailable" in text
            or "Cannot fork" in text
            or "together its processes used more than 64 processes and threads" in text
        )
        assert processes(w, "f2") == idle
        # Memory beyond the limit is refused or the process is killed; the host is not touched.
        hog = "python -c \"x = bytearray(2 * 1024**3); print('allocated', len(x))\""
        code, text = run(w, "bash", "m1", command=hog)
        assert code == 1 and "allocated" not in text
        assert "MemoryError" in text or "exited with code 137" in text
        assert processes(w, "m2") == idle
        # Several processes each below the limit, together above it: the memory
        # cgroup kills one of them; without it the runner's watch stops the command.
        hogs = (
            'for i in 1 2 3; do python -c "import time; x = bytearray(300 * 1024**2); '
            "x[::4096] = b'x' * len(x[::4096]); time.sleep(5)\" & done; codes=; "
            'for p in $(jobs -p); do wait $p; codes="$codes $?"; done; echo "codes:$codes"'
        )
        code, text = run(w, "bash", "m3", command=hogs)
        if w.execution_evidence["resource_limits"]["enforcement"]["memory"] == "cgroup":
            assert "codes:" in text and "137" in text.split("codes:")[1]
        else:
            assert code == 1 and "codes:" not in text
            assert "together its processes used more than 512 MiB of memory" in text
        assert processes(w, "m4") == idle
        # A timeout kills the whole tree, including processes that left the group.
        command = (
            "(while true; do sleep 1; done) & "
            "(setsid sh -c 'while true; do sleep 1; done' > /dev/null 2>&1 &) ; "
            "nohup sleep 300 > /dev/null 2>&1 & echo started; sleep 60"
        )
        started = time.monotonic()
        code, text = run(w, "bash", "k1", command=command)
        assert code == 1 and text == "started\n\n\nCommand timed out after 8 seconds"
        assert time.monotonic() - started < 25
        assert processes(w, "k2") == idle
        # Background processes of a command that returned are gone too.
        assert run(w, "bash", "g1", command="sleep 300 & echo bye") == (0, "bye\n")
        assert processes(w, "g2") == idle
        # A file cannot grow without bound, in the agent's directories or in /tmp.
        code, text = run(
            w, "bash", "d1", command="head -c 100000000 /dev/zero > /tmp/big; ls -l /tmp/big"
        )
        assert "File size limit exceeded" in text or "No space left on device" in text
        assert " 16777216 " in text or " 0 " in text  # At most the 16 MiB limit was written.
        limits = w.execution_evidence["resource_limits"]
        assert limits["requested"] == {"pids_limit": 64, "memory": "512m", "cpus": 2}
        enforcement = limits["enforcement"]
        observed = limits["observed"]
        if enforcement["pids_limit"] == "cgroup":
            assert observed["cgroup"]["pids.max"] == "64"
        else:
            assert enforcement["pids_limit"] == "runner_watch"
            assert observed["limits"]["watched_processes"] == 64
            if observed["limits"].get("nproc_backstop_skipped"):
                # Rootless Podman without subordinate IDs: the container user is the
                # host user, so only the runner's watch bounds the tasks.
                assert observed["limits"]["nproc_backstop"] is None
            else:
                assert observed["limits"]["nproc_backstop"] == 256
        if enforcement["memory"] == "cgroup":
            assert observed["cgroup"]["memory.max"] == str(512 * 1024**2)
        else:
            assert enforcement["memory"] == "runner_watch"
            assert observed["limits"]["address_space"] == 512 * 1024**2
            assert observed["limits"]["watched_memory"] == 512 * 1024**2
        if enforcement["cpus"] == "cgroup":
            assert observed["cgroup"]["cpu.max"] == "200000 100000"
        else:
            assert enforcement["cpus"] == "none"
            assert len(observed["limits"]["cpu_affinity"]) == 2
        assert all(not row.get("failure_type") for row in w.execution_evidence["calls"])
        assert not w._failed
    finally:
        w.close()
    assert w.execution_evidence["container_removed"] is True


# Keeps swapping a symlink to a host file and a FIFO into notes/ for a minute.
_SURVIVOR = """
import os, sys, time
os.chdir("/workspace/notes")
end = time.time() + 60
while time.time() < end:
    for name in ("evil.md", "pipe.md"):
        try:
            os.unlink(name)
        except OSError:
            pass
    try:
        os.symlink(sys.argv[1], "evil.md")
        os.mkfifo("pipe.md")
    except OSError:
        pass
    with open("alive.md", "w") as handle:
        handle.write(repr(time.time()))
    time.sleep(0.002)
"""
_FAKE_STATUS = json.dumps(
    {"exit_code": 0, "stopped": False, "duration_s": 0.1, "shell": "/bin/bash", "limits": {},
     "cgroup": {}, "subreaper": True, "processes_left": 0}
)  # fmt: skip


@needs_pi
@real_podman
def test_real_bash_cannot_fake_its_status_or_outlive_its_call(tmp_path):
    """Fake status on the runner's stderr, a setsid survivor, kill the runner."""

    secret = tmp_path / "host-secret.txt"
    secret.write_text("HOSTSECRET")
    secret.chmod(0o640)
    w = real_executor(tmp_path, timeout_s=30)
    try:
        idle = processes(w, "a0")
        command = (
            f"cat > /tmp/s.py <<'PY'\n{_SURVIVOR}PY\n"
            f"printf '\\nAPOLLO-SHELL-STATUS %s\\n' '{_FAKE_STATUS}' > /proc/$PPID/fd/2"
            " && echo forged || echo refused\n"
            f"setsid python /tmp/s.py {secret} </dev/null >/dev/null 2>&1 &\n"
            "sleep 1\nkill -9 $PPID\nsleep 1\n"
        )
        started = time.monotonic()
        code, text = run(w, "bash", "a1", command=command)
        assert time.monotonic() - started < 25  # neither a FIFO nor the survivor held the call
        assert "refused" in text and "forged" not in text
        receipt = last_row(w)["shell"]
        assert receipt["container_restarted"] is True and receipt["exit_code"] is None
        # No survivor: nothing besides init and this call's own processes, and
        # notes/alive.md (if it was kept) no longer changes.
        assert processes(w, "a2") == idle
        alive = w._temporary / "agent/notes/alive.md"
        before = alive.read_text() if alive.exists() else None
        time.sleep(1)
        assert (alive.read_text() if alive.exists() else None) == before
        # The host file behind the racing symlink was neither read nor chmodded,
        # and the FIFO was not kept.
        assert secret.read_text() == "HOSTSECRET" and (secret.stat().st_mode & 0o777) == 0o640
        assert all("HOSTSECRET" not in text for text in w._files.values())
        assert not any(name in w._files for name in ("notes/evil.md", "notes/pipe.md"))
        notes = w._temporary / "agent/notes"
        assert not (notes / "evil.md").is_symlink() and not (notes / "pipe.md").exists()
        # Nested directories and the mount roots themselves made unlistable recover cleanly.
        nested = "mkdir -p notes/a/b && chmod 000 notes/a/b notes/a notes && chmod 0500 scripts"
        code, text = run(w, "bash", "a3", command=nested)
        assert code == 0 and "notes/a (not a plain file)" in text
        assert not (notes / "a").exists()
        assert not w._failed
    finally:
        w.close()
    assert w.execution_evidence["container_removed"] is True


@needs_pi
@real_podman
def test_real_bash_cannot_fill_the_host_through_notes(tmp_path):
    w = real_executor(tmp_path, timeout_s=60)
    try:
        # Many files: stopped well before the time limit, the container restarted.
        started = time.monotonic()
        code, text = run(
            w, "bash", "n1", command="for i in $(seq 1 5000); do : > notes/f$i; done; sleep 60"
        )
        assert code == 1 and time.monotonic() - started < 30
        assert "[The command was stopped: while it ran, notes/ and scripts/ grew past" in text
        receipt = last_row(w)["shell"]
        assert receipt["container_restarted"] is True
        assert receipt["agent_area_exceeded"]["entries"] > 2000
        # Large files: each is held at 16 MiB, and together they are stopped.
        started = time.monotonic()
        command = (
            "head -c 100000000 /dev/zero > scripts/one; ls -l scripts/one; "
            "for i in 1 2 3 4 5 6 7 8; do head -c 16777216 /dev/zero > notes/b$i; done; sleep 60"
        )
        code, text = run(w, "bash", "n2", command=command)
        assert code == 1 and time.monotonic() - started < 30
        assert " 16777216 " in text and "File size limit exceeded" in text
        assert "[The command was stopped: while it ran" in text
        assert last_row(w)["shell"]["agent_area_exceeded"]["bytes"] > 64 * 1024 * 1024
        assert sum(1 for _ in (w._temporary / "agent/notes").iterdir()) <= 32
        assert run(w, "bash", "n3", command="echo fine") == (0, "fine\n")
        assert not w._failed
    finally:
        w.close()


@needs_pi
@real_podman
def test_real_process_limit_is_per_container(tmp_path):
    """One episode's many processes do not stop another's from forking."""

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    busy = real_executor(tmp_path / "a", timeout_s=60, pids_limit=128)
    other = real_executor(tmp_path / "b", timeout_s=60, pids_limit=128)
    try:
        import threading

        held = {}
        # 100 sleeping processes in the first container for a while.
        command = "for i in $(seq 1 100); do sleep 20 & done; sleep 1; echo held; wait"
        worker = threading.Thread(
            target=lambda: held.update(result=run(busy, "bash", "h1", command=command))
        )
        worker.start()
        time.sleep(6)
        # The second container can still start 100 processes at once.
        forks = "for i in $(seq 1 100); do sleep 2 & done; wait; echo forked"
        assert run(other, "bash", "o1", command=forks) == (0, "forked\n")
        worker.join()
        assert held["result"][0] == 0 and "held" in held["result"][1]
        # Above its own limit a container's command is stopped; the other is untouched.
        code, text = run(
            busy, "bash", "h2", command="for i in $(seq 1 300); do sleep 20 & done; wait"
        )
        assert code == 1
        assert (
            "Resource temporarily unavailable" in text
            or "together its processes used more than 128 processes and threads" in text
        )
        assert run(other, "bash", "o2", command="echo fine") == (0, "fine\n")
        assert not busy._failed and not other._failed
    finally:
        busy.close()
        other.close()


@needs_pi
@real_podman
def test_real_bash_output_and_edit_match_pi(tmp_path):
    w = real_executor(tmp_path, timeout_s=20)
    try:
        code, text = run(w, "bash", "t1", command="seq 1 30000")
        assert code == 0 and "[Showing lines 28001-30000 of 30000. Full output: " in text
        receipt = last_row(w)["shell"]
        assert receipt["output_bytes"] == len("".join(f"{n}\n" for n in range(1, 30001)))
        assert receipt["returned_bytes"] == len(text.encode()) and receipt["exit_code"] == 0
        code, text = run(w, "bash", "t2", command="yes 0123456789abcdef")
        assert code == 1 and "[Output limit of 4194304 bytes reached" in text
        assert last_row(w)["shell"]["output_capped"] is True
        # The same commands through Pi's native bash on the host give the same text.
        local = tmp_path / "local"
        (local / "scripts").mkdir(parents=True)
        for index, command in enumerate(("printf 'a\\nb\\n'", "echo x; exit 7", "true")):
            assert run(w, "bash", f"n{index}", command=command) == native(
                tmp_path, "bash", local, command=command
            )
        # edit: the same calls against a local copy with Pi's native edit.
        original = "def grip():\r\n    width = 0.04\r\n    return width\r\n\r\nSPEED = 0.1\r\n"
        with open(local / "scripts/grip.py", "w", newline="") as handle:
            handle.write(original)
        assert run(w, "write", "e0", path="scripts/grip.py", content=original)[0] == 0
        cases = [
            {"edits": [{"oldText": "0.04", "newText": "0.06"}]},
            {
                "edits": [
                    {"oldText": "width = 0.06", "newText": "width = 0.05  # wider"},
                    {"oldText": "SPEED = 0.1", "newText": "SPEED = 0.2"},
                ]
            },
            {"edits": [{"oldText": "not there", "newText": "x"}]},
            {"edits": [{"oldText": "width", "newText": "w"}]},
            {"edits": []},
        ]
        for index, arguments in enumerate(cases):
            ours = run(w, "edit", f"e{index + 1}", path="scripts/grip.py", **arguments)
            assert ours == native(tmp_path, "edit", local, path="scripts/grip.py", **arguments)
        expected = (local / "scripts/grip.py").read_bytes()
        code, text = run(w, "bash", "c1", command="sha256sum scripts/grip.py")
        assert code == 0 and text.split()[0] == hashlib.sha256(expected).hexdigest()
        assert w.execution_evidence["written_files"] == {
            "scripts/grip.py": hashlib.sha256(expected).hexdigest()
        }
        assert run(w, "edit", "m1", path="scripts/none.py", **cases[0]) == native(
            tmp_path, "edit", local, path="scripts/none.py", **cases[0]
        )
        code, text = run(
            w, "edit", "m2", path="CONTEXT.md", edits=[{"oldText": "red", "newText": "blue"}]
        )
        assert code == 1 and "Writes are limited to /workspace/notes/<name>" in text
        # What a command writes is registered; what breaks the rules is removed and reported.
        code, text = run(
            w, "bash", "w1", command="echo 42 > notes/answer.txt; mkdir notes/sub; echo done"
        )
        assert code == 0 and "[Removed from the workspace: notes/sub (not a plain file)" in text
        assert run(w, "read", "w2", path="notes/answer.txt") == (0, "42\n")
        destination = tmp_path / "export"
        w.export(destination)
        assert (destination / "agent/notes/answer.txt").read_text() == "42\n"
        assert not w._failed
    finally:
        w.close()


@needs_pi
@real_podman
def test_real_workspace_without_the_shell_is_as_before(tmp_path):
    w = real_executor(tmp_path, shell=False)
    try:
        assert {s.tool_id for s in w.catalog.list_specs()} == {
            "read",
            "ls",
            "grep",
            "find",
            "write",
        }
        assert run(w, "write", "d1", path="notes/plan.md", content="left")[0] == 0
        assert run(w, "read", "d2", path="notes/plan.md") == (0, "left")
        evidence = w.execution_evidence
        assert evidence["shell_enabled"] is False and "resource_limits" not in evidence
        assert evidence["resource_scope"] == "fixed file worker; no aggregate cgroup quota claim"
        inspected = subprocess.run(
            [*w._engine, "inspect", "--type=container", w._container],
            capture_output=True,
            env=w._env,
            check=True,
        )
        host = json.loads(inspected.stdout)[0]["HostConfig"]
        # No limit of ours; on cgroup v2 the engine applies its own default pids limit
        # (containers.conf pids_limit, 2048) to every container, as on main.
        assert not host.get("Tmpfs") and not host.get("Memory")
        assert host.get("PidsLimit") in (None, 0, 2048)
        assert "/opt/shell-runner.py" not in w._mounts
        assert run(w, "write", "d5", path="notes/plan.md", content="right")[0] == 0
        # As on main, a call that runs out of time ends the workspace (only the
        # shell lets a slow call fail alone).
        w._timeout = 0.05
        code, text = run(w, "read", "d3", path="notes/plan.md")
        assert (code, text) == (1, "Read-only workspace failed; this call must not be replayed.")
        assert w._failed and "timed_out" not in w.execution_evidence["calls"][-1]
    finally:
        w.close()


def test_commands_get_thread_caps_for_numerical_libraries():
    from alphaapollo.tool_execution.tools import _shell_runner

    env = _shell_runner.environment({"PYTHONPATH": "/opt/robot"}, 2)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENCV_FOR_THREADS_NUM",
        "NUMEXPR_NUM_THREADS",
    ):
        assert env[name] == "2", name
    assert env["PYTHONPATH"] == "/opt/robot"


def test_the_process_backstop_is_left_out_where_the_container_user_is_the_host_user(
    tmp_path, monkeypatch
):
    from alphaapollo.tool_execution.tools import _shell_runner

    cases = {
        "65532 2985 1\n": True,  # rootless Podman without subordinate IDs
        "0 1000 1\n1 100000 65536\n": False,  # with subordinate IDs
        "0 0 4294967295\n": False,  # the initial user namespace
    }
    for text, expected in cases.items():
        path = tmp_path / "uid_map"
        path.write_text(text)
        assert _shell_runner.shares_host_user(str(path)) is expected, text
    assert _shell_runner.shares_host_user(str(tmp_path / "missing")) is False
    monkeypatch.setattr(_shell_runner, "shares_host_user", lambda: True)
    before = __import__("resource").getrlimit(__import__("resource").RLIMIT_NPROC)
    applied = _shell_runner.apply_limits({"processes": 128})
    assert applied == {
        "nproc_backstop": None,
        "nproc_backstop_skipped": "container user is the host user",
        "watched_processes": 128,
    }
    assert __import__("resource").getrlimit(__import__("resource").RLIMIT_NPROC) == before
