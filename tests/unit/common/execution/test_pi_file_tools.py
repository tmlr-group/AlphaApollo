"""Pi's own file tools over the episode workspace (driver.options.workspace.file_tools: pi)."""

import base64
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from alphaapollo.tool_execution.tools import _pi_operations as ops
from alphaapollo.tool_execution.tools._bounded_write_worker import writable_path, write_file
from alphaapollo.tool_execution.tools._episode_worker import harness_names
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.tools.episode_workspace import (
    PodmanEpisodeWorkspaceExecutor,
    interface_sha256,
)
from alphaapollo.tool_execution.tools.pi_file_tools import PI_TOOL_IDS, PiFileTools

CONTEXT = ExecutionContext(session_id="s", actor="solver")
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
NODE = shutil.which("node")
PI_PACKAGE = os.getenv("ALPHAAPOLLO_PI_PACKAGE")
needs_pi = pytest.mark.skipif(
    NODE is None or not PI_PACKAGE, reason="needs node and ALPHAAPOLLO_PI_PACKAGE (Pi 1.5.x)"
)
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

# Stands in for `podman exec <container> python /opt/workspace-reader.py <payload>`:
# the same container-side operations, over a host directory.
FAKE_ENGINE = """
import json, os, sys, time
if sys.argv[1] in ("stop", "start"):  # restarting the container after a timed-out call
    sys.exit(0)
if os.path.exists(os.environ["FAKE_WORKSPACE"] + "/.slow"):
    time.sleep(60)
sys.path.insert(0, {repo!r})
from alphaapollo.tool_execution.tools import _pi_operations as ops
from alphaapollo.tool_execution.tools._bounded_write_worker import write_file, writable_path
from alphaapollo.tool_execution.tools._episode_worker import harness_names
request = json.loads(sys.argv[-1])
root = os.open(os.environ["FAKE_WORKSPACE"], os.O_RDONLY | os.O_DIRECTORY)
texts = {{}}
for d in ("notes", "scripts", "robokit"):
    for name in sorted(os.listdir(os.path.join(os.environ["FAKE_WORKSPACE"], d))):
        with open(os.path.join(os.environ["FAKE_WORKSPACE"], d, name), encoding="utf-8") as f:
            texts[d + "/" + name] = f.read()
tree = ops.Tree(root, harness_names(root), texts, ("notes", "scripts"))
try:
    result = ops.operate(tree, request["arguments"], write_file, writable_path)
    out, refused = json.dumps(result), False
except ops.Refusal as refusal:
    out, refused = str(refusal), True
print(json.dumps({{"stdout": out, "refused": refused, "kernel_facts": {facts!r}}}))
"""


@pytest.fixture
def area(tmp_path):
    root = tmp_path / "workspace"
    for d in ("notes", "scripts", "robokit", "obs/call_0000"):
        (root / d).mkdir(parents=True)
    (root / "CONTEXT.md").write_text("## Task\n\nPut the red block in the basket.\n")
    rows = [{"seq": s, "tool": "pick_place", "status": "grasp_slipped" if s % 7 == 3 else "ok"}
            for s in range(300)]  # fmt: skip
    (root / "receipts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "obs/call_0000/fixed_camera.png").write_bytes(PNG)
    (root / "obs/call_0000/state.json").write_text('{"episode_steps_used": 0}')
    (root / "robokit/README.md").write_text("# Episode workspace\n")
    return root


def tree(root):
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    texts = {
        f"{d}/{p.name}": p.read_text() for d in ("notes", "scripts", "robokit")
        for p in sorted((root / d).iterdir())
    }  # fmt: skip
    return ops.Tree(descriptor, harness_names(descriptor), texts, ("notes", "scripts"))


def operate(root, **request):
    return ops.operate(tree(root), request, write_file, writable_path)


# -- container-side operations -------------------------------------------------


def test_paths_stay_inside_the_workspace():
    assert ops.workspace_name("/workspace") == "."
    assert ops.workspace_name("/workspace/obs/") == "obs"
    for path in ["/etc/passwd", "/workspacex", "/workspace/../etc", "relative", ""]:
        with pytest.raises(ops.Refusal):
            ops.workspace_name(path)


def test_operations_answer_what_pi_asks(area):
    assert operate(area, op="stat", path="/workspace/obs")["kind"] == "dir"
    assert operate(area, op="stat", path="/workspace/missing")["kind"] is None
    assert operate(area, op="mime", path="/workspace/obs/call_0000/fixed_camera.png") == {
        "mime": "image/png"
    }
    assert operate(area, op="mime", path="/workspace/CONTEXT.md") == {"mime": None}
    data = base64.b64decode(operate(area, op="read", path="/workspace/CONTEXT.md")["base64"])
    assert data.startswith(b"## Task")
    entries = operate(area, op="readdir", path="/workspace")["entries"]
    assert ("CONTEXT.md", False) in entries and ("notes", True) in entries
    with pytest.raises(ops.Refusal, match="ENOENT"):
        operate(area, op="access", path="/workspace/summary.md")


def test_find_follows_fd_glob_semantics(area):
    def find(pattern, cwd="/workspace"):
        return operate(area, op="glob", pattern=pattern, cwd=cwd, limit=100)["paths"]

    assert find("state.json") == ["/workspace/obs/call_0000/state.json"]
    assert find("*.json") == ["/workspace/obs/call_0000/state.json"]
    assert find("obs/*/*.png") == ["/workspace/obs/call_0000/fixed_camera.png"]
    assert find("**/*.{md,jsonl}") == [
        "/workspace/CONTEXT.md",
        "/workspace/receipts.jsonl",
        "/workspace/robokit/README.md",
    ]
    assert find("*.md", cwd="/workspace/robokit") == ["/workspace/robokit/README.md"]


def test_search_accepts_only_the_argument_list_pi_uses(area):
    fixed = list(ops.RG_FIXED)
    result = operate(
        area, op="search", argv=[*fixed, "--", "grasp_slipped", "/workspace/receipts.jsonl"]
    )
    events = [json.loads(line) for line in result["stdout"].splitlines()]
    assert result["code"] == 0 and len(events) == len([s for s in range(300) if s % 7 == 3])
    assert events[0]["data"]["line_number"] == 4
    assert events[0]["data"]["path"]["text"] == "/workspace/receipts.jsonl"
    found = operate(
        area,
        op="search",
        argv=[*fixed, "--ignore-case", "--glob", "*.json", "--", "EPISODE_STEPS", "/workspace"],
    )
    assert json.loads(found["stdout"])["data"]["path"]["text"].endswith("state.json")
    none = operate(area, op="search", argv=[*fixed, "--fixed-strings", "--", "a.b", "/workspace"])
    assert none["code"] == 1
    bad = operate(area, op="search", argv=[*fixed, "--", "(", "/workspace"])
    assert bad["code"] == 2 and "regex parse error" in bad["stderr"]
    # Any other ripgrep option (for example --pre, which runs a command) is refused.
    for argv in (
        [*fixed, "--pre", "sh", "--", "x", "/workspace"],
        [*fixed[:-1], "--", "x", "/workspace"],
        [*fixed, "--", "x", "/etc"],
    ):
        with pytest.raises(ops.Refusal):
            operate(area, op="search", argv=argv)


def test_writes_keep_the_workspace_rules(area):
    first = operate(area, op="write", path="/workspace/notes/plan.md", content="left arm")
    assert first["written"]["path"] == "notes/plan.md"
    # Pi's write replaces a file without a digest; the worker supplies it.
    second = operate(area, op="write", path="/workspace/notes/plan.md", content="right arm")
    assert second["written"]["sha256"] == hashlib.sha256(b"right arm").hexdigest()
    for path in ["/workspace/receipts.jsonl", "/workspace/notes/a/b.md", "/workspace/x.md"]:
        with pytest.raises(ops.Refusal, match="Writes are limited"):
            operate(area, op="write", path=path, content="x")
    with pytest.raises(ops.Refusal, match="Writes are limited"):
        operate(area, op="write", path="/workspace/notes/big.md", content="x" * 20000)
    assert operate(area, op="mkdir", path="/workspace/notes") == {}
    with pytest.raises(ops.Refusal):
        operate(area, op="mkdir", path="/workspace/obs/new")


# -- Pi's tool code with these operations (node + Pi, no Podman) ---------------


@pytest.fixture
def executor(area, tmp_path, monkeypatch):
    engine = tmp_path / "fake_engine.py"
    repo = str(Path(__file__).resolve().parents[4])
    engine.write_text(FAKE_ENGINE.format(repo=repo, facts=FACTS))
    kit = tmp_path / "kit"
    (kit / "robokit").mkdir(parents=True)
    (kit / "robokit/README.md").write_text("# Episode workspace\n")
    w = PodmanEpisodeWorkspaceExecutor(
        str(kit),
        {"robokit/README.md": hashlib.sha256(b"# Episode workspace\n").hexdigest()},
        image="sha256:" + "a" * 64,
        timeout_s=20,
        pi_tools=PiFileTools(NODE, PI_PACKAGE),
    )
    w.claim_environment("env")
    # Prepared by hand: the fake engine stands in for the container.
    w._engine = [sys.executable, str(engine)]
    w._env = {"FAKE_WORKSPACE": str(area), "PATH": os.environ.get("PATH", "")}
    w._container = "f" * 64
    # The agent's directories as the host sees them (bind-mount sources).
    (tmp_path / "host").mkdir()
    (tmp_path / "host/agent").symlink_to(area)
    w._temporary = tmp_path / "host"
    yield w
    w._closed = True


def run(w, tool, call_id, **arguments):
    response = w.execute(ToolRequest(call_id=call_id, tool_id=tool, arguments=arguments), CONTEXT)
    return response.exit_code, response.stdout or response.stderr


@needs_pi
def test_the_model_sees_pi_tool_definitions(executor):
    specs = {spec.tool_id: spec for spec in executor.catalog.list_specs()}
    assert tuple(specs) == PI_TOOL_IDS or set(specs) == set(PI_TOOL_IDS)
    assert "offset" in specs["read"].parameters["properties"]
    assert "expected_sha256" not in specs["write"].parameters["properties"]
    pi = PiFileTools(NODE, PI_PACKAGE)
    assert interface_sha256(["read"], pi) != interface_sha256(["read"])
    assert pi.identity()["pi_version"].startswith("1.")


@needs_pi
def test_pi_tools_run_against_the_workspace(executor):
    assert run(executor, "ls", "c1") == (
        0,
        "CONTEXT.md\nnotes/\nobs/\nreceipts.jsonl\nrobokit/\nscripts/",
    )
    code, text = run(executor, "read", "c2", path="receipts.jsonl", offset=299, limit=1)
    assert code == 0 and '"seq": 298' in text and "Use offset=300 to continue" in text
    code, text = run(executor, "read", "c3", path="/workspace/obs/call_0000/fixed_camera.png")
    assert code == 0 and text.startswith("Read image file [image/png]")
    assert executor.take_image("c3") == ("image/png", PNG)
    code, text = run(
        executor, "grep", "c4", pattern="grasp_slip+ed", path="receipts.jsonl", limit=2
    )
    assert code == 0 and text.startswith('receipts.jsonl:4: {"seq": 3')
    assert "2 matches limit reached" in text
    assert run(executor, "find", "c5", pattern="*.json") == (0, "obs/call_0000/state.json")
    assert run(executor, "write", "c6", path="notes/plan.md", content="left arm")[0] == 0
    assert run(executor, "write", "c7", path="/workspace/notes/plan.md", content="right")[0] == 0
    assert executor._written == {"notes/plan.md": hashlib.sha256(b"right").hexdigest()}
    assert run(executor, "read", "c8", path="notes/plan.md") == (0, "right")
    # Mistakes come back as Pi's own error text and leave the workspace usable.
    code, text = run(executor, "read", "c9", path="summary.md")
    assert code == 1 and "ENOENT" in text
    assert (
        executor.preflight(
            ToolRequest(call_id="c10", tool_id="read", arguments={"path": "/etc/passwd"}), CONTEXT
        ).code
        == "path_forbidden"
    )
    code, text = run(executor, "write", "c11", path="receipts.jsonl", content="x")
    assert code == 1 and "notes/name or scripts/name" in text
    assert run(executor, "ls", "c12", path="notes")[0] == 0
    assert not executor._failed


@needs_pi
def test_a_timed_out_call_fails_alone_and_the_workspace_stays_usable(executor, area):
    assert run(executor, "write", "t1", path="notes/plan.md", content="left arm")[0] == 0
    executor._timeout = 2
    (area / ".slow").write_text("")
    # A write the stopped call left behind, and an entry the write rules forbid.
    (area / "notes/late.md").write_text("late")
    (area / "notes/sub").mkdir()
    code, text = run(executor, "read", "t2", path="notes/plan.md")
    assert code == 1 and "timed out after 2 seconds" in text
    assert not executor._failed
    row = executor.execution_evidence["calls"][-1]
    assert row["timed_out"] is True and row["completed"] is False
    (area / ".slow").unlink()
    executor._timeout = 20
    assert run(executor, "read", "t3", path="notes/late.md") == (0, "late")
    assert sorted(executor._written) == ["notes/late.md", "notes/plan.md"]
    assert not (area / "notes/sub").exists()


@needs_pi
def test_notes_written_with_pi_choose_key_frames(executor):
    note = "- [obs/call_0001] red block under the left cup | cup moves\n"
    assert run(executor, "write", "k1", path="notes/facts.md", content=note)[0] == 0
    # protect_key_frames reads the same record of agent files that Pi's write updates.
    assert executor._cited_calls() == {1}


@needs_pi
@pytest.mark.skipif(
    os.getenv("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1", reason="explicit real Podman opt-in required"
)
def test_real_pi_tools_in_the_episode_container(tmp_path):
    (tmp_path / "robokit").mkdir()
    (tmp_path / "robokit/README.md").write_text("# Episode workspace\n")
    w = PodmanEpisodeWorkspaceExecutor(
        str(tmp_path),
        {"robokit/README.md": hashlib.sha256(b"# Episode workspace\n").hexdigest()},
        image=os.environ["ALPHAAPOLLO_READONLY_PODMAN_IMAGE"],
        python_executable=os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
        timeout_s=20,
        pi_tools=PiFileTools(NODE, PI_PACKAGE),
    )
    w.claim_environment("env")
    try:
        w.prepare(CONTEXT)  # Runs Pi's ls once to check the whole path.
        w.put("CONTEXT.md", b"## Task\nput the red block in the basket\n")
        for seq in range(1, 4):
            w.append("receipts.jsonl", {"seq": seq, "tool": "act", "verdict": "moved"})
        w.put("obs/call_0003/fixed_camera.png", PNG)
        assert run(w, "read", "r1", path="CONTEXT.md")[1].startswith("## Task")
        assert run(w, "read", "r2", path="obs/call_0003/fixed_camera.png")[0] == 0
        assert w.take_image("r2") == ("image/png", PNG)
        code, text = run(w, "grep", "r3", pattern='"seq": [23]')
        assert code == 0 and text.count("receipts.jsonl:") == 2
        assert run(w, "find", "r4", pattern="*.png") == (0, "obs/call_0003/fixed_camera.png")
        assert run(w, "write", "r5", path="notes/plan.md", content="left")[0] == 0
        assert run(w, "write", "r6", path="notes/plan.md", content="right")[0] == 0
        assert run(w, "read", "r7", path="/workspace/notes/plan.md") == (0, "right")
        assert run(w, "ls", "r8", path="notes") == (0, "plan.md")
        assert run(w, "write", "r9", path="CONTEXT.md", content="x")[0] == 1
        evidence = w.execution_evidence
        assert evidence["written_files"] == {"notes/plan.md": hashlib.sha256(b"right").hexdigest()}
        assert evidence["kernel_facts"]["network_interfaces"] == ["lo"]
    finally:
        w.close()
    assert w.execution_evidence["container_removed"] is True
