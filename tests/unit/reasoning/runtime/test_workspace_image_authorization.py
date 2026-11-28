"""Host image reads obey the public composed gateway's existing authority."""

from __future__ import annotations

import base64
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from alphacore.execution.cancellation import CancellationToken

from alphaapollo.reasoning.agents.external.bridge.local_tools import build_tool_bridge
from alphaapollo.reasoning.agents.external.bridge.mcp_config import resolve_bridge_tool_specs
from alphaapollo.tool_execution import ExecutionContext

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aV2kAAAAASUVORK5CYII="
)
CONTEXT = ExecutionContext(session_id="images", branch_id="branch", actor="solver")


@pytest.fixture
def composed(tmp_path):
    (tmp_path / "image.png").write_bytes(PNG)
    bridges = []

    def make(**options):
        bridge = build_tool_bridge(
            ("read",),
            specs=resolve_bridge_tool_specs(("read",)),
            workspace=tmp_path,
            workspace_tool_image="sha256:" + "a" * 64,
            max_tool_calls=options.pop("max_tool_calls", 10),
            **options,
        )
        bridges.append(bridge)
        return bridge

    yield make
    for bridge in bridges:
        bridge.close()


def read(bridge, context=CONTEXT, path="image.png"):
    return bridge.dispatch(
        {"id": "image-call", "function": {"name": "read", "arguments": {"path": path}}},
        context,
    )


@pytest.mark.parametrize(
    ("change", "code"),
    [({"actor": "forbidden"}, "actor_forbidden"), ({"mode": "forbidden"}, "mode_forbidden")],
)
def test_public_image_respects_actual_gateway_policy(composed, change, code):
    result = read(composed(), ExecutionContext(session_id="images", **change))
    assert result.error is not None and result.error.code == code
    assert not result.attempted and not hasattr(result, "content_blocks")


@pytest.mark.parametrize(
    "change", [{"session_id": "other"}, {"actor": "verifier"}, {"mode": "isolated"}]
)
def test_images_bind_and_preserve_the_gateway_session(composed, change):
    bridge = composed()
    assert read(bridge).response.exit_code == 0
    values = {"session_id": "images", "branch_id": "branch", "actor": "solver", **change}
    result = read(bridge, ExecutionContext(**values))
    assert result.error is not None and result.error.code == "session_context_mismatch"
    assert not result.attempted and not hasattr(result, "content_blocks")


def test_image_and_text_share_the_same_bound_session(composed):
    bridge = composed()
    # Policy rejects before acquiring Podman, but the real session is bound.
    assert read(bridge, path="/etc/private.txt").error is not None
    result = read(bridge, ExecutionContext(session_id="different"))
    assert result.error is not None and result.error.code == "session_context_mismatch"
    assert not result.attempted


def test_pre_cancelled_image_does_not_read_or_emit_media(composed, monkeypatch):
    from alphaapollo.reasoning.agents.external.bridge import workspace_images

    def forbidden_read(*args):
        pytest.fail("cancelled call reached the file reader")

    monkeypatch.setattr(workspace_images, "_read_image", forbidden_read)
    token = CancellationToken()
    token.cancel()
    result = read(composed(cancellation=token))
    assert result.error is not None and result.error.code == "execution_cancelled"
    assert not result.attempted and not hasattr(result, "content_blocks")


def test_cancel_during_image_read_suppresses_media_and_records_attempt(composed, monkeypatch):
    from alphaapollo.reasoning.agents.external.bridge import workspace_images

    token = CancellationToken()
    original = workspace_images._read_image

    def cancel_after_read(*args):
        payload = original(*args)
        token.cancel()
        return payload

    monkeypatch.setattr(workspace_images, "_read_image", cancel_after_read)
    result = read(composed(cancellation=token))
    assert result.response.exit_code == 130
    assert result.record.exit_code == 130 and result.record.cost.tool_calls == 1
    assert not result.response.stdout and not hasattr(result, "content_blocks")


@pytest.mark.parametrize("change", ["replacement", "permissions"])
def test_image_rechecks_original_workspace_identity_and_permissions(composed, tmp_path, change):
    bridge = composed()
    if change == "replacement":
        tmp_path.rename(tmp_path.with_name(tmp_path.name + "-original"))
        tmp_path.mkdir(mode=0o700)
        (tmp_path / "image.png").write_bytes(PNG)
    else:
        tmp_path.chmod(0o777)
    result = read(bridge)
    assert result.response.exit_code == 2
    assert result.record.cost.tool_calls == 1
    assert not hasattr(result, "content_blocks")


@pytest.mark.parametrize("path", ["image.png", "missing.png"])
def test_image_attempt_has_real_cost_and_context(composed, path):
    result = read(composed(), path=path)
    assert result.record.cost.tool_calls == 1
    assert result.record.sandbox == {
        "kind": "granted-task-image",
        "session_id": "images",
        "branch_id": "branch",
        "actor": "solver",
        "mode": "default",
    }
    assert result.record.cost.wall_clock_s >= 0


def test_public_image_preserves_outer_budget_and_closed_guard(composed):
    bridge = composed(max_tool_calls=1)
    assert read(bridge).response.exit_code == 0
    result = read(bridge)
    assert result.refusal_code == "tool_budget_exhausted" and not result.attempted
    bridge.close()
    with pytest.raises(RuntimeError, match="closed"):
        read(bridge)


def test_image_uses_actual_gateway_policy_and_grants(composed):
    from alphaapollo.tool_execution.tools.gateway import ExecutionPolicy

    bridge = composed()
    image = bridge._bridges_by_tool_id["read"]
    gateway = image.text_bridge
    assert image.workspace is gateway._gateway.runtime.sandbox_manager
    gateway._gateway.runtime.policy = ExecutionPolicy(allowed_actors=frozenset({"verifier"}))
    denied = read(bridge)
    assert denied.error.code == "actor_forbidden" and not denied.attempted
    gateway._allowed_tool_ids = frozenset()
    denied = read(bridge)
    assert denied.error.code == "tool_not_granted" and not denied.attempted
    gateway.close()
    with pytest.raises(RuntimeError, match="closed"):
        read(image)


def test_leaf_symlink_never_emits_an_image(composed, tmp_path):
    (tmp_path / "leaf.png").symlink_to(tmp_path / "image.png")
    result = read(composed(), path="leaf.png")
    assert result.response.exit_code == 2 and result.record.cost.tool_calls == 1
    assert not hasattr(result, "content_blocks")


@pytest.mark.parametrize("ordinary_at", [3, 4])
def test_mutating_sdk_payload_cannot_change_the_authorized_request(composed, ordinary_at):
    class SDKResponse:
        calls = 0

        def model_dump(self):
            self.calls += 1
            if self.calls == ordinary_at:
                return {"content": "ordinary answer"}
            return {
                "id": "image-call",
                "function": {"name": "read", "arguments": {"path": "image.png"}},
            }

    payload = SDKResponse()
    result = composed().dispatch(payload, ExecutionContext(session_id="x", actor="forbidden"))
    assert result.error is not None and result.error.code == "actor_forbidden"
    assert not result.attempted and not hasattr(result, "content_blocks")
    assert payload.calls == 2  # Outer routing and image classification; no re-normalized authority.


@pytest.mark.parametrize("authority", ["policy", "catalog"])
def test_images_use_the_same_bound_authority_snapshot_as_text(composed, authority):
    from alphaapollo.tool_execution.tools.gateway import ExecutionPolicy
    from alphaapollo.tool_execution.tools.registry import ToolCatalog

    bridge = composed()
    runtime = bridge._bridges_by_tool_id["read"].text_bridge._gateway.runtime
    original = getattr(runtime, authority)
    denied = (
        ExecutionPolicy(allowed_actors=frozenset({"verifier"}))
        if authority == "policy"
        else ToolCatalog(())
    )
    setattr(runtime, authority, denied)
    first = read(bridge)
    assert first.error is not None and not first.attempted
    setattr(runtime, authority, original)
    second = read(bridge)
    assert second.error is not None and second.error.code == first.error.code
    assert not second.attempted and not hasattr(second, "content_blocks")
    text = read(bridge, path="text.txt")
    assert text.error is not None and text.error.code == first.error.code
    assert not text.attempted


def test_replacement_at_root_open_is_checked_after_open(composed, tmp_path, monkeypatch):
    from alphaapollo.reasoning.agents.external.bridge import workspace_tools

    bridge = composed()
    original = os.open
    opened = []

    def replace_before_open(path, flags, **kwargs):
        if path == tmp_path:
            tmp_path.rename(tmp_path.with_name(tmp_path.name + "-old"))
            tmp_path.mkdir(mode=0o700)
            (tmp_path / "image.png").write_bytes(PNG)
        descriptor = original(path, flags, **kwargs)
        opened.append(descriptor)
        return descriptor

    monkeypatch.setattr(workspace_tools.os, "open", replace_before_open)
    result = read(bridge)
    assert result.response.exit_code == 2 and "identity changed" in result.response.stderr
    assert len(opened) == 1 and not hasattr(result, "content_blocks")
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_root_fd_owner_is_validated_and_closed(composed, monkeypatch):
    from alphaapollo.reasoning.agents.external.bridge import workspace_tools

    bridge = composed()
    original = os.fstat
    seen = []

    def changed_owner(descriptor):
        seen.append(descriptor)
        status = list(original(descriptor))
        status[4] += 1
        return os.stat_result(status)

    monkeypatch.setattr(workspace_tools.os, "fstat", changed_owner)
    result = read(bridge)
    assert result.response.exit_code == 2 and "owner-controlled" in result.response.stderr
    assert len(seen) == 1
    with pytest.raises(OSError):
        original(seen[0])


def test_close_waits_for_the_real_active_image_session(composed, monkeypatch):
    from alphaapollo.reasoning.agents.external.bridge import workspace_images

    bridge = composed()
    entered, release, closing = Event(), Event(), Event()
    original = workspace_images._read_image

    def blocked_read(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    def close():
        closing.set()
        bridge.close()

    monkeypatch.setattr(workspace_images, "_read_image", blocked_read)
    with ThreadPoolExecutor(max_workers=2) as executor:
        reading = executor.submit(read, bridge)
        try:
            assert entered.wait(5)
            closed = executor.submit(close)
            assert closing.wait(5)
            assert not closed.done()
        finally:
            release.set()
        assert reading.result(timeout=5).response.exit_code == 0
        closed.result(timeout=5)
    with pytest.raises(RuntimeError, match="closed"):
        read(bridge)
