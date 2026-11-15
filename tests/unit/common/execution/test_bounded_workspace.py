"""Fixed writable capability, with real rootless operations under explicit opt-in."""

import hashlib
import json
import os
import subprocess

import pytest

from alphaapollo.tool_execution.tools._bounded_write_worker import write_file
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.tools.bounded_workspace import PodmanBoundedWorkspaceExecutor


def workspace(tmp_path):
    (tmp_path / "robokit").mkdir()
    (tmp_path / "robokit/robot.md").write_text("public robot card")
    return PodmanBoundedWorkspaceExecutor(
        str(tmp_path),
        {"robokit/robot.md": hashlib.sha256(b"public robot card").hexdigest()},
        image=os.getenv("ALPHAAPOLLO_READONLY_PODMAN_IMAGE", "sha256:" + "a" * 64),
        python_executable=os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
        timeout_s=20,
    )


def request(tool="write", args=None, call_id="w1"):
    return ToolRequest(
        call_id=call_id,
        tool_id=tool,
        arguments={"path": "notes/plan.txt", "content": "public plan"} if args is None else args,
    )


CONTEXT = ExecutionContext(session_id="s", actor="solver")


def test_write_grant_path_content_and_compare_swap(tmp_path):
    w = workspace(tmp_path)
    w.claim_environment("owner")
    assert {s.tool_id for s in w.catalog.list_specs()} == {"read", "ls", "grep", "find", "write"}
    assert w.preflight(request(), CONTEXT) is None
    for path in [
        "robokit/robot.md",
        "../escape",
        "/etc/passwd",
        "/workspace/notes/p",
        "notes/a/b",
        "notes/.x",
    ]:
        assert w.preflight(request(args={"path": path, "content": "x"}), CONTEXT)
    for content in ["x" * 16385, "界" * 6000, "\ud800"]:
        assert w.preflight(request(args={"path": "notes/p", "content": content}), CONTEXT)
    w._written["notes/plan.txt"] = hashlib.sha256(b"old").hexdigest()
    w._files["notes/plan.txt"] = "old"
    assert w.preflight(request(), CONTEXT).code == "snapshot_mismatch"
    assert (
        w.preflight(
            request(
                args={
                    "path": "notes/plan.txt",
                    "content": "new",
                    "expected_sha256": hashlib.sha256(b"old").hexdigest(),
                }
            ),
            CONTEXT,
        )
        is None
    )
    assert w.preflight(request("bash", {"command": "true"}), CONTEXT)
    assert w.execution_evidence["shell_enabled"] is False
    assert w.execution_evidence["fixed_reader_only"] is False
    assert w.execution_evidence["fixed_file_operations_only"] is True
    w.close()


@pytest.mark.parametrize("attack", ["symlink", "hardlink", "directory"])
def test_atomic_write_rejects_foreign_destination_types(tmp_path, attack):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes").mkdir()
    outside = tmp_path / "outside"
    outside.write_text("protected")
    target = root / "notes/p"
    if attack == "symlink":
        target.symlink_to(outside)
    elif attack == "hardlink":
        os.link(outside, target)
    else:
        target.mkdir()
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(ValueError):
            write_file(fd, {}, {"path": "notes/p", "content": "bad"})
    finally:
        os.close(fd)
    assert outside.read_text() == "protected"


def test_atomic_failure_keeps_old_file_and_cleans_temporary(tmp_path, monkeypatch):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes/p").write_text("old")
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)

    def fail(*args, **kwargs):
        raise OSError("injected rename failure")

    monkeypatch.setattr(os, "replace", fail)
    try:
        with pytest.raises(OSError, match="injected"):
            write_file(
                fd,
                {"notes/p": "old"},
                {
                    "path": "notes/p",
                    "content": "new",
                    "expected_sha256": hashlib.sha256(b"old").hexdigest(),
                },
            )
    finally:
        os.close(fd)
    assert (tmp_path / "notes/p").read_text() == "old"
    assert [p.name for p in (tmp_path / "notes").iterdir()] == ["p"]


real = pytest.mark.skipif(
    os.getenv("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1", reason="explicit real Podman opt-in required"
)


@real
def test_real_write_read_cas_kit_protection_and_cleanup(tmp_path):
    w = workspace(tmp_path)
    w.claim_environment("owner")
    try:
        w.prepare(CONTEXT)
        cid = w.execution_evidence["container_id"]
        original = w.execute(request("read", {"path": "robokit/robot.md"}, "r0"), CONTEXT)
        assert original.stdout == "public robot card"
        result = w.execute(request(), CONTEXT)
        assert result.exit_code == 0, result.stderr
        receipt = json.loads(result.stdout)
        assert receipt["sha256"] == hashlib.sha256(b"public plan").hexdigest()
        assert (
            w.execute(request("read", {"path": "notes/plan.txt"}, "r1"), CONTEXT).stdout
            == "public plan"
        )
        assert w.preflight(request(call_id="w2"), CONTEXT).code == "snapshot_mismatch"
        changed = w.execute(
            request(
                args={
                    "path": "notes/plan.txt",
                    "content": "revised",
                    "expected_sha256": receipt["sha256"],
                },
                call_id="w3",
            ),
            CONTEXT,
        )
        assert changed.exit_code == 0, changed.stderr
        assert (
            w.execute(request("read", {"path": "notes/plan.txt"}, "r2"), CONTEXT).stdout
            == "revised"
        )
        assert w.preflight(request(args={"path": "robokit/robot.md", "content": "bad"}), CONTEXT)
        facts = w.execution_evidence["kernel_facts"]
        assert facts["robokit_readonly_noexec_nodev_nosuid"]
        assert facts["workspace_writable_noexec_nodev_nosuid"]
        assert facts["shared_uid_nproc_changed"] is False
        assert w.execution_evidence["container_id"] == cid
        # Trusted fault probe, never a model-visible code route.
        probe = "import os;print(os.getuid());open('/workspace/robokit/robot.md','w').write('bad')"
        denied = subprocess.run(
            ["podman", "exec", cid, w._python, "-I", "-S", "-c", probe],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert denied.returncode != 0 and denied.stdout.strip() == "65532"
    finally:
        w.close()
    assert w.execution_evidence["container_removed"]
    assert not w._temporary.exists()


@real
def test_real_unexpected_link_is_refused_without_touching_host(tmp_path):
    w = workspace(tmp_path)
    w.claim_environment("owner")
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o755)
    try:
        w.prepare(CONTEXT)
        (w._mounts["/workspace"] / "notes/foreign").symlink_to(outside)
        result = w.execute(request("ls", {}, "read-after-fault"), CONTEXT)
        assert result.exit_code != 0 and result.stdout == ""
        assert w.execution_evidence["container_removed"]
        assert outside.stat().st_mode & 0o777 == 0o755
    finally:
        w.close()


def test_host_and_worker_quotas_refuse_before_any_write(tmp_path):
    w = workspace(tmp_path)
    w.claim_environment("owner")
    files = {f"notes/n{i}": "x" * 8192 for i in range(32)}
    w._files.update(files)
    w._written.update(
        {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}
    )
    assert (
        w.preflight(request(args={"path": "notes/new", "content": "x"}), CONTEXT).code
        == "workspace_quota"
    )
    replacing = {
        "path": "notes/n0",
        "content": "y" * 16384,
        "expected_sha256": w._written["notes/n0"],
    }
    assert w.preflight(request(args=replacing), CONTEXT).code == "workspace_quota"
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(ValueError, match="quota"):
            write_file(fd, files, replacing)
    finally:
        os.close(fd)
    assert not (tmp_path / "notes").exists()
    w.close()


@real
@pytest.mark.parametrize("content", ["\n" * 16384, "\x00" * 16384])
def test_real_maximum_escaped_utf8_write_and_cas_remain_available(tmp_path, content):
    from alphaapollo.tool_execution.tools._bounded_write_worker import MAX_REQUEST_BYTES

    w = workspace(tmp_path)
    w.claim_environment("owner")
    try:
        w.prepare(CONTEXT)
        cid = w.execution_evidence["container_id"]
        args = {"path": "notes/escaped.txt", "content": content}
        encoded = w._worker_payload("write", args).encode("utf-8")
        assert 32768 < len(encoded) <= MAX_REQUEST_BYTES < 131072
        assert w.preflight(request(args=args), CONTEXT) is None
        result = w.execute(request(args=args), CONTEXT)
        assert result.exit_code == 0, result.stderr
        receipt = json.loads(result.stdout)
        assert receipt["bytes"] == 16384
        assert receipt["sha256"] == hashlib.sha256(content.encode()).hexdigest()
        readback = w.execute(
            request("read", {"path": "notes/escaped.txt"}, "escaped-read"), CONTEXT
        )
        assert readback.exit_code == 0 and readback.stdout.startswith(content[:10])
        changed = w.execute(
            request(
                args={
                    "path": "notes/escaped.txt",
                    "content": "still available",
                    "expected_sha256": receipt["sha256"],
                },
                call_id="escaped-cas",
            ),
            CONTEXT,
        )
        assert changed.exit_code == 0, changed.stderr
        assert w.execution_evidence["container_id"] == cid
    finally:
        w.close()
    assert w.execution_evidence["container_removed"]


def test_encoded_protocol_refusal_is_preflight_and_keeps_workspace_open(tmp_path, monkeypatch):
    import alphaapollo.tool_execution.tools.bounded_workspace as module

    w = workspace(tmp_path)
    w.claim_environment("owner")
    monkeypatch.setattr(module, "MAX_REQUEST_BYTES", 1)
    assert w.preflight(request(), CONTEXT).code == "protocol_limit"
    assert not w._failed and not w._closed and w._seen == set()
    w.close()


def test_maximum_inventory_and_control_escaped_content_fit_single_argv(tmp_path):
    from alphaapollo.tool_execution.tools._bounded_write_worker import MAX_REQUEST_BYTES

    w = workspace(tmp_path)
    w.claim_environment("owner")
    w._written = {"scripts/" + "n" * 78 + f"{i:02d}": "a" * 64 for i in range(32)}
    path = next(iter(w._written))
    payload = w._worker_payload(
        "write", {"path": path, "content": "\x00" * 16384, "expected_sha256": "a" * 64}
    )
    assert 98304 < len(payload.encode("utf-8")) <= MAX_REQUEST_BYTES < 131072
    w.close()
