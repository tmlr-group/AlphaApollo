"""Contracts for the optional fixed-reader rootless workspace."""

import hashlib
import json
import os
import socket
import subprocess
import time

import pytest

from alphaapollo.tool_execution.tools._readonly_worker import execute, normalized_path
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest
from alphaapollo.tool_execution.tools.readonly_podman import (
    SETUP_TIMEOUT_S,
    PodmanReadOnlyWorkspaceExecutor,
    WorkspaceSetupError,
)

IMAGE = "sha256:" + "a" * 64


def workspace(tmp_path, **options):
    path = tmp_path / "robokit"
    path.mkdir(exist_ok=True)
    text = options.pop("text", "public robot skill\nmove cautiously\n")
    (path / "robot.md").write_text(text)
    return PodmanReadOnlyWorkspaceExecutor(
        str(tmp_path),
        {"robokit/robot.md": hashlib.sha256(text.encode()).hexdigest()},
        image=options.pop("image", IMAGE),
        python_executable=os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
        **options,
    )


def request(tool="read", arguments=None, call_id="c1"):
    return ToolRequest(
        call_id=call_id,
        tool_id=tool,
        arguments={"path": "robokit/robot.md"} if arguments is None else arguments,
    )


def test_closed_catalog_and_snapshot_validation(tmp_path):
    w = workspace(tmp_path)
    c = ExecutionContext(session_id="s", actor="solver")
    assert w.preflight(request(), c).code == "environment_unbound"
    w.claim_environment("env")
    assert {s.tool_id for s in w.catalog.list_specs()} == {"read", "ls", "grep", "find"}
    for tool in ("bash", "write", "edit", "calculate"):
        assert w.preflight(request(tool, {}), c) is not None
    for path in ("../robot.md", "/etc/passwd", "robokit//robot.md", "robokit/../robot.md"):
        assert w.preflight(request(arguments={"path": path}), c) is not None
    assert w.preflight(request(arguments={"path": "robokit/robot.md", "limit": True}), c)
    assert w.preflight(request(arguments={"path": "robokit/robot.md", "extra": 1}), c)
    with pytest.raises(ValueError):
        w.claim_environment("another")
    w.close()
    assert w.execution_evidence["container_removed"]


def test_stable_session_and_at_most_once_budget(tmp_path, monkeypatch):
    w = workspace(tmp_path, max_calls=2)
    w.claim_environment("env")
    monkeypatch.setattr(w, "_prepare", lambda deadline: setattr(w, "_container", "b" * 64))
    seen = []
    monkeypatch.setattr(w, "_read_worker", lambda tool, args, deadline: seen.append(args) or "ok")
    c = ExecutionContext(session_id="s", actor="solver", timeout_s=1, max_steps=10)
    assert w.execute(request(), c).stdout == "ok"
    changed_budget = ExecutionContext(session_id="s", actor="solver", timeout_s=2, max_steps=9)
    assert w.execute(request(call_id="c2"), changed_budget).stdout == "ok"
    assert w.preflight(request(call_id="c3"), c).code == "tool_call_limit"
    assert w.preflight(request(), c).code == "duplicate_call"
    assert (
        w.preflight(request(), ExecutionContext(session_id="other", actor="solver")).code
        == "session_mismatch"
    )
    assert len(seen) == 2
    w.close()


def test_failure_preserves_primary_and_cleanup_uncertainty(tmp_path, monkeypatch):
    w = workspace(tmp_path)
    w.claim_environment("env")

    def failed_prepare(deadline):
        raise TimeoutError("first failure")

    def failed_close():
        raise RuntimeError("secondary cleanup failure")

    monkeypatch.setattr(w, "_prepare", failed_prepare)
    monkeypatch.setattr(w, "_close", failed_close)
    # Reported as an infrastructure failure of the setup, with the primary cause.
    with pytest.raises(
        WorkspaceSetupError, match=r"setup failed \(infrastructure\).*TimeoutError: first failure"
    ) as failure:
        w.prepare(ExecutionContext(session_id="s", actor="solver"))
    assert isinstance(failure.value.__cause__, TimeoutError)
    assert w.execution_evidence["cleanup_unconfirmed"]


def test_setup_gets_its_own_longer_deadline(tmp_path, monkeypatch):
    """A loaded host may need longer than one tool call to create and start the container."""

    seen = []
    w = workspace(tmp_path, timeout_s=20)
    w.claim_environment("env")
    monkeypatch.setattr(w, "_prepare", lambda deadline: seen.append(deadline - time.monotonic()))

    def first_call(tool, arguments, deadline):
        seen.append(deadline - time.monotonic())
        w._container = "c" * 64

    monkeypatch.setattr(w, "_read_worker", first_call)
    monkeypatch.setattr(w, "_close", lambda: None)
    w.prepare(ExecutionContext(session_id="s", actor="solver", timeout_s=200))
    assert w.setup_timeout_s == SETUP_TIMEOUT_S == 120
    assert all(115 < left <= 120 for left in seen) and len(seen) == 2
    # The caller's own limit still bounds it.
    seen.clear()
    (tmp_path / "second").mkdir()
    w2 = workspace(tmp_path / "second", timeout_s=20)
    w2.claim_environment("env2")
    monkeypatch.setattr(w2, "_prepare", lambda deadline: seen.append(deadline - time.monotonic()))
    monkeypatch.setattr(w2, "_read_worker", lambda *a: None)
    w2.prepare(ExecutionContext(session_id="s", actor="solver", timeout_s=30))
    assert 25 < seen[0] <= 30


def test_owner_mismatch_never_removes_container(tmp_path, monkeypatch):
    w = workspace(tmp_path)
    w._attempted_create = True
    w._container = "b" * 64
    calls = []

    def runner(args, *unused, **kwargs):
        calls.append(args)
        return (
            (
                0,
                json.dumps(
                    [
                        {
                            "Id": "b" * 64,
                            "Image": "a" * 64,
                            "Config": {
                                "Labels": {"io.alphaapollo.readonly": "foreign"},
                                "User": "65532:65532",
                            },
                            "HostConfig": {
                                "NetworkMode": "none",
                                "ReadonlyRootfs": True,
                                "Privileged": False,
                            },
                            "Mounts": [],
                        }
                    ]
                ),
            )
            if args[0] == "inspect"
            else (0, "")
        )

    monkeypatch.setattr(w, "_run", runner)
    with pytest.raises(RuntimeError, match="ownership"):
        w.close()
    assert all(args[0] != "rm" for args in calls)
    assert not w.execution_evidence["container_removed"]


@pytest.mark.parametrize("value", ["../x", "/etc/passwd", "a//b", "a/./b", "a\\b", "", "\0"])
def test_reader_rejects_paths(value):
    with pytest.raises(ValueError):
        normalized_path(value)


def test_fixed_reader_queries_are_data_and_bounded():
    files = {"robokit/robot.md": "one\na.*literal\nthree", "robokit/skills.json": "{}"}
    assert execute(files, "grep", {"pattern": "a.*"}) == "robokit/robot.md:2:a.*literal"
    assert execute(files, "find", {"pattern": "*.json"}) == "robokit/skills.json"
    assert execute(files, "read", {"path": "robokit/robot.md", "offset": 2, "limit": 1}).startswith(
        "a.*literal"
    )
    assert len(execute({"long": "界" * 2000}, "read", {"path": "long"}).encode()) <= 1024
    for tool, args in [
        ("bash", {"command": "id"}),
        ("ls", {"extra": 1}),
        ("read", {"path": "/etc/passwd"}),
    ]:
        with pytest.raises(ValueError):
            execute(files, tool, args)


def test_bounded_read_pages_at_line_boundaries_with_a_continuation_offset():
    text = "".join(f"line {index:03d} " + "x" * 50 + "\n" for index in range(40))
    files = {"robokit/robot.md": text}
    lines = text.splitlines()
    offset, seen = 1, []
    while True:
        output = execute(files, "read", {"path": "robokit/robot.md", "offset": offset})
        assert len(output.encode()) <= 1024 and "[Output truncated" not in output
        body, _, note = output.partition("\n[More lines available; next offset: ")
        seen += body.split("\n")
        if not note:
            break
        offset = int(note.removesuffix(".]"))
    assert seen == lines  # Every line exactly once, none cut mid-line.
    long = {"long": "a" * 3000 + "\nnext"}
    first = execute(long, "read", {"path": "long"})
    assert len(first.encode()) <= 1024 and "[line truncated]" in first
    assert first.endswith("next offset: 2.]")
    assert execute(long, "read", {"path": "long", "offset": 2}) == "next"


def test_empty_native_catalog_keeps_close_ownership_and_retry(tmp_path):
    from alphaapollo.domains.robotics.environment._environment.workspace import workspace_routes
    from alphaapollo.tool_execution.tools import ToolCatalog

    class Native:
        calls = 0

        def dispatch(self, action, context):
            raise AssertionError("empty catalog must never dispatch")

        def close(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("retry cleanup")

    native = Native()
    w = workspace(tmp_path)
    routed, catalog = workspace_routes(native, ToolCatalog(()), w)
    w.claim_environment("owner")
    assert len(catalog.list_specs()) == 4
    with pytest.raises(RuntimeError, match="retry cleanup"):
        routed.close()
    assert not routed.closed
    assert w.execution_evidence["container_removed"]
    routed.close()
    routed.close()
    assert routed.closed and native.calls == 2


def test_empty_native_without_close_remains_compatible(tmp_path):
    from alphaapollo.domains.robotics.environment._environment.workspace import workspace_routes
    from alphaapollo.tool_execution.tools import ToolCatalog

    class Native:
        def dispatch(self, action, context):
            raise AssertionError("empty catalog must never dispatch")

    w = workspace(tmp_path)
    routed, _ = workspace_routes(Native(), ToolCatalog(()), w)
    w.claim_environment("owner")
    routed.close()
    assert routed.closed


def test_empty_native_double_cleanup_failure_keeps_first_error(tmp_path, monkeypatch):
    from alphaapollo.domains.robotics.environment._environment.workspace import workspace_routes
    from alphaapollo.tool_execution.tools import ToolCatalog

    calls = []

    class Native:
        def dispatch(self, action, context):
            raise AssertionError("empty catalog must never dispatch")

        def close(self):
            calls.append("native")
            raise RuntimeError("second failure")

    w = workspace(tmp_path)

    def close_workspace():
        calls.append("workspace")
        raise ValueError("first failure")

    monkeypatch.setattr(w, "close", close_workspace)
    routed, _ = workspace_routes(Native(), ToolCatalog(()), w)
    w.claim_environment("owner")
    with pytest.raises(ValueError, match="first failure"):
        routed.close()
    assert calls == ["workspace", "native"]
    assert not routed.closed


real = pytest.mark.skipif(
    os.getenv("ALPHAAPOLLO_RUN_REAL_PODMAN") != "1", reason="explicit real Podman opt-in required"
)


def podman(*args):
    return subprocess.run(
        ["podman", "--remote=false", *args], text=True, capture_output=True, timeout=20
    )


@real
def test_real_rootless_workspace_isolation_and_cleanup(tmp_path):
    image = os.environ["ALPHAAPOLLO_READONLY_PODMAN_IMAGE"]
    w = workspace(tmp_path, image=image, timeout_s=20)
    other_root = tmp_path / "other-episode"
    other_root.mkdir()
    other = workspace(other_root, image=image, timeout_s=20, text="other episode public skill")
    context = ExecutionContext(session_id="episode1", actor="solver")
    w.claim_environment("episode1")
    other.claim_environment("episode2")
    canary = socket.socket()
    canary.bind(("127.0.0.1", 0))
    canary.listen()
    port = canary.getsockname()[1]
    os.environ["ALPHAAPOLLO_TEST_SECRET"] = "synthetic-host-only-test-token"
    try:
        w.prepare(context)
        cid = w.execution_evidence["container_id"]
        for index, (tool, args) in enumerate(
            [
                ("read", {"path": "robokit/robot.md"}),
                ("ls", {}),
                ("grep", {"pattern": "cautiously"}),
                ("find", {"pattern": "*.md"}),
            ]
        ):
            response = w.execute(request(tool, args, str(index)), context)
            assert response.exit_code == 0, response.stderr
            assert w.execution_evidence["container_id"] == cid
        facts = w.execution_evidence["kernel_facts"]
        assert facts["uid"] == 65532 and facts["capabilities"] == 0
        assert facts["no_new_privileges"] and facts["root_readonly"]
        assert facts["workspace_readonly_noexec_nodev_nosuid"]
        assert facts["network_interfaces"] == ["lo"]
        # Operator-only probe: no such executable/code entry is model-visible.
        probe = """import os,socket,json
results={}
paths=['/tmp/escape','/workspace/new',
       '/workspace/robokit/robot.md','/opt/workspace-reader.py']
for name in paths:
 try:
  open(name,'w').write('bad');results[name]=False
 except OSError:results[name]=True
results['gpu_absent']=not os.path.exists('/dev/nvidiactl')
results['secret_absent']='ALPHAAPOLLO_TEST_SECRET' not in os.environ
s=socket.socket();s.settimeout(.2)
try:s.connect(('127.0.0.1',HOST_CANARY_PORT));results['network_blocked']=False
except OSError:results['network_blocked']=True
print(json.dumps(results))"""
        probe = probe.replace("HOST_CANARY_PORT", str(port))
        result = podman(
            "exec",
            cid,
            os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
            "-I",
            "-S",
            "-c",
            probe,
        )
        assert result.returncode == 0, result.stderr
        assert all(json.loads(result.stdout).values()), result.stdout
        other.prepare(ExecutionContext(session_id="episode2", actor="solver"))
        assert other.execution_evidence["container_id"] != cid
        other_response = other.execute(
            request(), ExecutionContext(session_id="episode2", actor="solver")
        )
        assert other_response.stdout == "other episode public skill"
        assert (
            w.execute(request(call_id="own-again"), context).stdout
            == "public robot skill\nmove cautiously"
        )
        assert (
            w.preflight(
                request(call_id="foreign"), ExecutionContext(session_id="episode2", actor="solver")
            ).code
            == "session_mismatch"
        )
        # Real per-worker address-space and CPU limits, independent of inspect.
        limit_probe = (
            "import runpy; x=runpy.run_path('/opt/workspace-reader.py'); x['kernel_facts'](); "
        )
        memory = podman(
            "exec",
            cid,
            os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
            "-I",
            "-S",
            "-c",
            limit_probe + "bytes(512*1024*1024)",
        )
        assert memory.returncode != 0 and "MemoryError" in memory.stderr
        cpu = podman(
            "exec",
            cid,
            os.getenv("ALPHAAPOLLO_READONLY_PODMAN_PYTHON", "/usr/bin/python3"),
            "-I",
            "-S",
            "-c",
            limit_probe + "exec('while True: pass')",
        )
        assert cpu.returncode == 137, (cpu.returncode, cpu.stderr)
    finally:
        canary.close()
        os.environ.pop("ALPHAAPOLLO_TEST_SECRET", None)
        w.close()
        other.close()
    for item in (w, other):
        assert item.execution_evidence["container_removed"]
        assert (
            podman("container", "exists", item.execution_evidence["container_id"]).returncode == 1
        )


@real
def test_real_expired_operation_removes_only_owned_workspace(tmp_path):
    w = workspace(tmp_path, image=os.environ["ALPHAAPOLLO_READONLY_PODMAN_IMAGE"], timeout_s=20)
    w.claim_environment("env")
    w.prepare(ExecutionContext(session_id="s", actor="solver"))
    cid = w.execution_evidence["container_id"]
    response = w.execute(
        request(), ExecutionContext(session_id="s", actor="solver", timeout_s=0.000001)
    )
    assert response.exit_code != 0
    assert w.execution_evidence["container_removed"]
    assert podman("container", "exists", cid).returncode == 1


@real
def test_real_snapshot_identity_failure_is_closed_without_partial_output(tmp_path):
    w = workspace(tmp_path, image=os.environ["ALPHAAPOLLO_READONLY_PODMAN_IMAGE"], timeout_s=20)
    w.claim_environment("env")
    context = ExecutionContext(session_id="s", actor="solver")
    try:
        w.prepare(context)
        cid = w.execution_evidence["container_id"]
        staged = w._mounts["/workspace"] / "robokit/robot.md"
        staged.chmod(0o644)
        staged.write_text("tampered by operator-only fault injection")
        response = w.execute(request(), context)
        assert response.exit_code != 0 and response.stdout == ""
        assert w.execution_evidence["container_removed"]
        assert podman("container", "exists", cid).returncode == 1
        assert (
            tmp_path / "robokit/robot.md"
        ).read_text() == "public robot skill\nmove cautiously\n"
    finally:
        w.close()
