"""Episode workspace: harness-owned files, agent notes and public snapshots."""

import hashlib
import json
import os
import shutil
import subprocess

import pytest

from alphaapollo.tool_execution.tools import _harness_area
from alphaapollo.tool_execution.tools._harness_area import HarnessArea, harness_path
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.tools.episode_workspace import PodmanEpisodeWorkspaceExecutor

CONTEXT = ExecutionContext(session_id="s", actor="solver")


def test_harness_paths_follow_the_fixed_layout():
    for path in ["CONTEXT.md", "receipts.jsonl", "obs/index.jsonl", "obs/call_0017/head.jpg"]:
        assert harness_path(path) == path
    for path in [
        "notes/a.md",
        "../x",
        "obs/call_17/head.jpg",
        "obs/call_0017/../x.jpg",
        "obs/call_0017/run.sh",
        "obs/call_0017/sub/x.jpg",
        "/workspace/CONTEXT.md",
    ]:
        with pytest.raises(ValueError):
            harness_path(path)


def test_put_append_manifest_and_export(tmp_path):
    area = HarnessArea(tmp_path / "harness")
    assert {p.name for p in area.root.iterdir()} == {
        "notes", "scripts", "robokit", "skills", "memory", "obs",
    }  # fmt: skip
    area.put("CONTEXT.md", b"## Task\nsort the blocks\n")
    area.append("receipts.jsonl", {"seq": 1, "tool": "act"})
    area.append("receipts.jsonl", {"seq": 2, "tool": "read"})
    area.put("obs/call_0001/head.jpg", b"\xff\xd8jpeg")
    lines = area.read("receipts.jsonl").decode().splitlines()
    assert [json.loads(line)["seq"] for line in lines] == [1, 2]
    manifest = area.manifest()
    assert manifest["obs/call_0001/head.jpg"] == {
        "sha256": hashlib.sha256(b"\xff\xd8jpeg").hexdigest(),
        "bytes": 6,
    }
    digest = area.export(tmp_path / "archive")
    assert (tmp_path / "archive/obs/call_0001/head.jpg").read_bytes() == b"\xff\xd8jpeg"
    assert digest == area.export(tmp_path / "archive2")
    with pytest.raises(ValueError):
        area.append("CONTEXT.md", {"x": 1})
    with pytest.raises(ValueError):
        area.append("receipts.jsonl", {"x": "y" * 20000})
    with pytest.raises(UnicodeDecodeError):
        area.put("summary.md", b"\xff")
    assert not list(area.root.glob("**/.harness-*"))  # No temporary file survives.


def test_old_observations_are_evicted_first(tmp_path, monkeypatch):
    monkeypatch.setattr(_harness_area, "OBS_EVICT_BYTES", 25)
    area = HarnessArea(tmp_path / "harness")
    area.put("receipts.jsonl", b"{}\n")
    for call in range(1, 5):
        area.put(f"obs/call_{call:04d}/head.jpg", b"x" * 10)
        area.append("obs/index.jsonl", {"seq": call, "dir": f"obs/call_{call:04d}"})
    assert area.evicted_calls == [1, 2]
    index = [json.loads(line)["dir"] for line in area.read("obs/index.jsonl").splitlines()]
    assert index == ["obs/call_0003", "obs/call_0004"]
    assert sorted(p for p in area.manifest() if p.startswith("obs/call_")) == [
        "obs/call_0003/head.jpg",
        "obs/call_0004/head.jpg",
    ]
    assert not (area.root / "obs/call_0001").exists()
    assert "receipts.jsonl" in area.manifest()


def test_observations_are_also_evicted_by_file_count(tmp_path, monkeypatch):
    from alphaapollo.tool_execution.tools._episode_worker import MAX_HARNESS_ENTRIES

    # Every harness file must stay within the worker's directory-walk bound.
    assert _harness_area.MAX_OBS_FILES + len(_harness_area.TEXT_FILES) < MAX_HARNESS_ENTRIES
    monkeypatch.setattr(_harness_area, "MAX_OBS_FILES", 4)
    area = HarnessArea(tmp_path / "harness")
    for call in range(1, 4):
        area.put(f"obs/call_{call:04d}/head.jpg", b"x")
        area.put(f"obs/call_{call:04d}/state.json", b"{}")
    assert area.evicted_calls == [1]
    assert sorted({p.split("/")[1] for p in area.manifest() if p.startswith("obs/")}) == [
        "call_0002",
        "call_0003",
    ]


def _obs_calls(area):
    return sorted({int(p[9:13]) for p in area.manifest() if p.startswith("obs/call_")})


def test_key_frames_are_evicted_last(tmp_path, monkeypatch):
    monkeypatch.setattr(_harness_area, "OBS_EVICT_BYTES", 35)
    cited = {2, 9}  # call 9 never exists; it takes no place among the kept.
    area = HarnessArea(tmp_path / "harness", cited_calls=lambda: cited)
    for call in range(6):
        area.put(f"obs/call_{call:04d}/head.jpg", b"x" * 10)
        area.append("obs/index.jsonl", {"seq": call, "dir": f"obs/call_{call:04d}"})
    # The initial and the cited frames stay; the others go oldest first.
    assert area.evicted_calls == [1, 3, 4] and _obs_calls(area) == [0, 2, 5]
    index = [json.loads(line)["seq"] for line in area.read("obs/index.jsonl").splitlines()]
    assert index == [0, 2, 5]
    # Citations are read again at each eviction.
    cited.clear()
    area.put("obs/call_0006/head.jpg", b"x" * 10)
    assert area.evicted_calls == [1, 3, 4, 2] and _obs_calls(area) == [0, 5, 6]


def test_kept_key_frames_are_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(_harness_area, "MAX_CITED_KEY_FRAMES", 1)
    monkeypatch.setattr(_harness_area, "OBS_EVICT_BYTES", 35)
    area = HarnessArea(tmp_path / "harness", cited_calls=lambda: {0, 2, 3})
    for call in range(5):
        area.put(f"obs/call_{call:04d}/head.jpg", b"x" * 10)
    # Call 0 is always kept and is not counted; only the earliest other citation is.
    assert area.evicted_calls == [1, 3] and _obs_calls(area) == [0, 2, 4]
    # When key frames alone exceed the bound, they go too, but the newest frames stay.
    monkeypatch.setattr(_harness_area, "OBS_EVICT_BYTES", 15)
    area.put("obs/call_0005/head.jpg", b"x" * 10)
    assert area.evicted_calls == [1, 3, 4, 0, 2] and _obs_calls(area) == [5]


def test_appended_lines_keep_the_manifest_equal_to_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(_harness_area, "OBS_EVICT_BYTES", 15)
    area = HarnessArea(tmp_path / "harness")

    def matches(path):
        data = (area.root / path).read_bytes()
        return area.manifest()[path] == {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }

    for seq in range(1, 4):
        area.append("receipts.jsonl", {"seq": seq, "text": "红色方块"})
        area.put(f"obs/call_{seq:04d}/head.jpg", b"x" * 10)
        area.append("obs/index.jsonl", {"seq": seq, "dir": f"obs/call_{seq:04d}"})
        assert matches("receipts.jsonl") and matches("obs/index.jsonl")
    # Eviction rewrote the index; later appends extend the rewritten file.
    index = [json.loads(line)["seq"] for line in area.read("obs/index.jsonl").splitlines()]
    assert index == [3]
    area.put("receipts.jsonl", b"")  # Replacing a jsonl file restarts its digest.
    area.append("receipts.jsonl", {"seq": 4})
    assert area.read("receipts.jsonl") == b'{"seq": 4}\n' and matches("receipts.jsonl")
    monkeypatch.setattr(_harness_area, "MAX_TEXT_BYTES", len(b'{"seq": 4}\n') + 5)
    with pytest.raises(ValueError):
        area.append("receipts.jsonl", {"seq": 5})
    assert area.read("receipts.jsonl") == b'{"seq": 4}\n' and matches("receipts.jsonl")


def test_interface_digest_follows_the_granted_contract():
    from alphaapollo.tool_execution.tools import episode_workspace

    digest = episode_workspace.interface_sha256(("read", "ls"))
    assert digest == episode_workspace.interface_sha256(["ls", "read"])
    assert digest != episode_workspace.interface_sha256(("read", "ls", "write"))
    # The facts guide is part of what the agent is told.
    assert digest == episode_workspace.interface_sha256(("read", "ls"), facts_guide=False)
    assert digest != episode_workspace.interface_sha256(("read", "ls"), facts_guide=True)
    # So is the focus its context summaries are written with.
    guided = episode_workspace.interface_sha256(("read", "ls"), compaction=True)
    assert guided != digest
    both = episode_workspace.interface_sha256(("read", "ls"), facts_guide=True, compaction=True)
    assert both not in {digest, guided}


def test_compaction_guide_is_the_same_for_every_task():
    from alphaapollo.tool_execution.tools.episode_workspace import (
        COMPACTION_GUIDE,
        compaction_guide,
    )

    assert compaction_guide() == COMPACTION_GUIDE
    assert "/workspace/receipts.jsonl" in COMPACTION_GUIDE and "stale" in COMPACTION_GUIDE
    assert "facts.md" not in COMPACTION_GUIDE
    assert compaction_guide(facts_guide=True).endswith("/workspace/notes/facts.md.")


def test_facts_guide_extends_the_same_readme_for_every_task():
    from alphaapollo.tool_execution.tools.episode_workspace import (
        FACTS_GUIDE,
        WORKSPACE_README,
        workspace_readme,
    )

    assert workspace_readme() == WORKSPACE_README
    guided = workspace_readme(facts_guide=True)
    assert guided.startswith(WORKSPACE_README) and guided.endswith(FACTS_GUIDE)
    assert "notes/facts.md" in FACTS_GUIDE and "[obs/call_N]" in FACTS_GUIDE


real = pytest.mark.skipif(
    os.getenv("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1", reason="explicit real Podman opt-in required"
)


def workspace(tmp_path, **options):
    (tmp_path / "robokit").mkdir(parents=True)
    (tmp_path / "robokit/robot.md").write_text("public robot card")
    return PodmanEpisodeWorkspaceExecutor(
        str(tmp_path),
        {"robokit/robot.md": hashlib.sha256(b"public robot card").hexdigest()},
        image=os.environ.get("ALPHAAPOLLO_READONLY_PODMAN_IMAGE", "sha256:" + "a" * 64),
        python_executable=os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
        timeout_s=20,
        **options,
    )


def call(w, tool, call_id, **arguments):
    response = w.execute(ToolRequest(call_id=call_id, tool_id=tool, arguments=arguments), CONTEXT)
    return response.exit_code, response.stdout or response.stderr


def test_directory_paths_may_end_with_a_slash():
    from alphaapollo.tool_execution.tools._readonly_worker import normalized_path

    assert normalized_path("/workspace/obs/") == normalized_path("obs/") == "obs"
    for path in ["obs//", "/", "//", "obs/../"]:
        with pytest.raises(ValueError):
            normalized_path(path)


def test_closed_workspace_takes_no_more_harness_writes(tmp_path):
    w = workspace(tmp_path / "kit")
    (tmp_path / "run").mkdir()
    w._harness = HarnessArea(tmp_path / "run" / "harness")
    w.put("summary.md", b"before")
    shutil.rmtree(tmp_path / "run")  # What closing does with the temporary directory.
    w._closed = True
    for write in (
        lambda: w.put("obs/call_0001/head.png", b"x"),
        lambda: w.put("summary.md", b"x"),
        lambda: w.append("receipts.jsonl", {"seq": 1}),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            write()
    # The area itself never recreates a removed root either.
    with pytest.raises(FileNotFoundError):
        HarnessArea.put(w._harness, "obs/call_0002/head.png", b"x")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("keep", [False, True])
def test_notes_choose_the_key_frames_only_when_enabled(tmp_path, monkeypatch, keep):
    monkeypatch.setattr(_harness_area, "OBS_EVICT_BYTES", 45)
    w = workspace(tmp_path / "kit", keep_key_frames=keep)
    w._temporary = tmp_path / "run"
    w._temporary.mkdir()
    (tmp_path / "reader.py").write_bytes(b"")
    w._configure_mounts(tmp_path / "kit", tmp_path / "reader.py", tmp_path / "meta.json")
    w._files["notes/facts.md"] = "- [obs/call_0001] red block left | cup covers it\n"
    w._files["notes/plan.md"] = "compare with /workspace/obs/call_0002/head.png"
    w._files["scripts/check.py"] = "# obs/call_0003"  # Only notes/ choose key frames.
    assert w._cited_calls() == {1, 2}
    for call in range(5):
        w.put(f"obs/call_{call:04d}/head.jpg", b"x" * 10)
    kept = [0, 1, 2, 4] if keep else [1, 2, 3, 4]
    assert _obs_calls(w._harness) == kept
    with pytest.raises(TypeError):
        workspace(tmp_path / "kit2", keep_key_frames="yes")


def test_summary_write_never_raises():
    from alphaapollo.domains.robotics.environment._harness_journal import HarnessJournal

    written = {}

    class Area:
        def put(self, path, data):
            written[path] = data.decode("utf-8")

    journal = HarnessJournal(Area(), load_artifact=None, image_frame="upright")
    assert journal.summary("plan \ud800 done") is True  # A lone surrogate from the runtime.
    assert written["summary.md"] == "plan ? done" and not journal.errors

    class Broken:
        def put(self, path, data):
            raise OSError("disk full")

    journal = HarnessJournal(Broken(), load_artifact=None, image_frame="upright")
    assert journal.summary("plan") is False
    assert journal.errors == [{"error": "OSError: disk full", "count": 1}]


def test_catalog_and_preflight_without_engine(tmp_path):
    w = workspace(tmp_path)
    w.claim_environment("env")
    assert {s.tool_id for s in w.catalog.list_specs()} == {"read", "ls", "grep", "find", "write"}
    for path in ["receipts.jsonl", "CONTEXT.md", "/workspace/summary.md"]:
        request = ToolRequest(
            call_id="w", tool_id="write", arguments={"path": path, "content": "x"}
        )
        assert w.preflight(request, CONTEXT).code == "path_forbidden"
    request = ToolRequest(
        call_id="w", tool_id="write", arguments={"path": "/workspace/notes/a.md", "content": "x"}
    )
    assert w.preflight(request, CONTEXT) is None  # Same file as notes/a.md.
    with pytest.raises(RuntimeError):
        w.put("CONTEXT.md", b"x")  # Not prepared yet.
    w.close()


@real
def test_real_harness_files_are_readable_but_not_writable_by_the_agent(tmp_path):
    w = workspace(tmp_path)
    w.claim_environment("env")
    try:
        w.prepare(CONTEXT)
        w.put("CONTEXT.md", b"## Task\nput the red block in the basket\n")
        for seq in range(1, 4):
            w.append("receipts.jsonl", {"seq": seq, "tool": "act", "verdict": "moved"})
        w.put("obs/call_0003/head.jpg", b"\xff\xd8\xff\xe0fake-jpeg")
        w.put("obs/call_0003/state.json", b'{"gripper": 0.02}')
        assert call(w, "ls", "c1") == (
            0,
            "CONTEXT.md\nnotes/\nobs/\nreceipts.jsonl\nrobokit/\nscripts/",
        )
        assert call(w, "ls", "c2", path="obs/call_0003") == (0, "head.jpg\nstate.json")
        assert call(w, "ls", "c2s", path="/workspace/obs/") == (0, "call_0003/")
        code, text = call(w, "read", "c3", path="receipts.jsonl", offset=2, limit=1)
        assert code == 0 and json.loads(text.splitlines()[0])["seq"] == 2
        assert "next offset: 3" in text
        code, text = call(w, "read", "c4", path="obs/call_0003/head.jpg")
        assert code == 0 and "Attached image" in text
        assert w.take_image("c4") == ("image/jpeg", b"\xff\xd8\xff\xe0fake-jpeg")
        assert w.take_image("c4") is None
        assert call(w, "write", "c5", path="notes/plan.md", content="try left arm")[0] == 0
        assert call(w, "write", "c5a", path="/workspace/notes/abs.md", content="x")[0] == 0
        assert call(w, "grep", "c6", pattern="left arm") == (0, "notes/plan.md:1:try left arm")
        assert call(w, "grep", "c7", pattern="red block") == (
            0,
            "CONTEXT.md:2:put the red block in the basket",
        )
        assert call(w, "find", "c8", pattern="obs/*/*.json") == (0, "obs/call_0003/state.json")
        # Mistakes are refused without closing the workspace.
        assert call(w, "read", "c9", path="summary.md") == (1, "No such file: summary.md")
        assert call(w, "read", "c10", path="obs/call_0009/head.jpg")[0] == 1
        # Harness updates are visible to the next call.
        w.put("summary.md", b"## Done\nlocated basket\n")
        assert call(w, "read", "c11", path="summary.md") == (0, "## Done\nlocated basket")
        cid = w.execution_evidence["container_id"]
        # The kernel refuses container writes to the harness area.
        probe = subprocess.run(
            ["podman", "--remote=false", "exec", cid, "/bin/sh", "-c",
             "echo x > /workspace/receipts.jsonl; echo x > /workspace/new.txt"],
            capture_output=True, text=True, timeout=20,
        )  # fmt: skip
        assert probe.returncode != 0 and "Read-only file system" in probe.stderr
        assert w.manifest()["receipts.jsonl"]["bytes"] > 0
        evidence = w.execution_evidence
        assert evidence["kind"] == "rootless_podman_episode_workspace"
        assert evidence["harness_files"] == 5 and evidence["written_files"]
        digest = w.export(tmp_path / "archive")
        assert (tmp_path / "archive/harness/summary.md").exists()
        assert (tmp_path / "archive/agent/notes/plan.md").read_text() == "try left arm"
        assert w.execution_evidence["export_sha256"] == digest
    finally:
        w.close()
    assert w.execution_evidence["container_removed"] is True


@real
def test_real_concurrent_episode_workspaces_are_isolated(tmp_path):
    first, second = workspace(tmp_path / "a"), workspace(tmp_path / "b")
    first.claim_environment("a")
    second.claim_environment("b")
    try:
        first.prepare(CONTEXT)
        second.prepare(ExecutionContext(session_id="other", actor="solver"))
        first.put("summary.md", b"episode a only")
        assert call(first, "write", "w", path="notes/a.md", content="secret a")[0] == 0
        other = second.execute(ToolRequest(call_id="r", tool_id="grep", arguments={"pattern": "a"}),
                               ExecutionContext(session_id="other", actor="solver"))  # fmt: skip
        assert "episode a only" not in other.stdout and "secret a" not in other.stdout
    finally:
        first.close()
        second.close()


def test_workspace_text_and_refusals_reach_the_model():
    from alphaapollo.domains.robotics.environment.projection import agent_tool_response_payload
    from alphaapollo.tool_execution import ToolResponse

    page = "line\n" * 1500  # An 8 KiB page survives the payload bound.
    shown = agent_tool_response_payload(ToolResponse(call_id="c1", tool_id="read", stdout=page))
    assert shown["result"] == {"text": page}
    refused = agent_tool_response_payload(
        ToolResponse(call_id="c2", tool_id="read", stderr="No such file: notes/x.md", exit_code=1)
    )
    assert refused["error"] == "No such file: notes/x.md" and refused["isError"] is True
    from alphaapollo.tool_execution import ToolError

    message = "Use the current file SHA-256 to replace it."
    rejected = ToolError("policy", "snapshot_mismatch", message, "c5", "write")
    assert agent_tool_response_payload(rejected)["error"] == message
    robot = ToolError("policy", "busy", "private detail", "c6", "vla_act")
    assert agent_tool_response_payload(robot)["error"] == "robotics tool request rejected"
    # Only reviewed workspace refusal codes pass their message through.
    unlisted = ToolError("policy", "budget_exhausted", "private detail", "c7", "read")
    assert agent_tool_response_payload(unlisted)["error"] == "robotics tool request rejected"
    # Robot tools keep their allowlisted JSON projection.
    robot = agent_tool_response_payload(
        ToolResponse(call_id="c3", tool_id="vla_act", stdout='{"secret": 1}')
    )
    assert "result" not in robot


def test_journal_decodes_the_model_visible_payload():
    from alphaapollo.domains.robotics.environment._harness_journal import public_payload

    assert public_payload('{"tool": {"ok": true}}') == {"tool": {"ok": True}}
    assert public_payload('<tool_response>\n{"a": 1}\n</tool_response>') == {"a": 1}
    assert public_payload("plain prose") == {"text": "plain prose"}
    assert public_payload(None) == {}
