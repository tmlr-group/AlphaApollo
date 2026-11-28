"""Real relay ownership across failed RobotEnvironment construction; no engine starts."""

import hashlib
from pathlib import Path

import pytest

from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools.episode_workspace import PodmanEpisodeWorkspaceExecutor
from tests.unit.common.environment.test_robot_environment import _environment
from tests.unit.common.environment.test_robot_relay_binding import SPECS
from tests.unit.common.environment.test_robot_relay_binding import relay as relay


@pytest.fixture
def workspace(relay, tmp_path):
    (tmp_path / "robokit").mkdir()
    (tmp_path / "robokit/README.md").write_bytes(b"public")
    instance = PodmanEpisodeWorkspaceExecutor(
        str(tmp_path),
        {"robokit/README.md": hashlib.sha256(b"public").hexdigest()},
        image="sha256:" + "a" * 64,
    )
    instance.attach_robot(relay)
    try:
        yield instance
    finally:
        instance.close()


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_failed_environment_binding_can_retry_with_the_same_workspace(
    workspace, relay, monkeypatch, failure
):
    original_write = Path.write_text

    def fail(path, *args, **kwargs):
        if path == relay._tools_file.with_suffix(".tmp"):
            raise failure("constructed tool publication failure")
        return original_write(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "write_text", fail)
        with pytest.raises(failure, match="constructed tool publication"):
            _environment(workspace=workspace)
    assert relay.execution_evidence["allowed_tool_ids"] == []
    assert relay.execution_evidence["closed"] is False
    env = _environment(workspace=workspace)
    try:
        assert relay.is_bound_to(env)
    finally:
        env.close()


def test_empty_relay_grants_do_not_consume_the_workspace(workspace, relay):
    with pytest.raises(ValueError, match="at least one robot tool"):
        _environment(workspace=workspace, catalog=ToolCatalog(()), finish_tool_id=None)
    assert relay.execution_evidence["allowed_tool_ids"] == []
    env = _environment(workspace=workspace)
    try:
        assert relay.is_bound_to(env)
    finally:
        env.close()


def test_foreign_binding_survives_a_rejected_constructor(workspace, relay):
    previous = object()
    relay.bind(previous, tool_specs=SPECS)
    with pytest.raises(RuntimeError, match="already bound"):
        _environment(workspace=workspace)
    assert relay.execution_evidence["closed"] is False
    assert relay.socket_path.exists()
    workspace.claim_environment("caller")
    assert relay.is_bound_to(previous)


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_failure_after_binding_closes_its_owned_relay(workspace, relay, monkeypatch, failure):
    original_bind = relay.bind
    owners = []

    def fail(environment, **options):
        original_bind(environment, **options)
        owners.append(environment)
        raise failure("failure after relay binding")

    monkeypatch.setattr(relay, "bind", fail)
    with pytest.raises(failure, match="after relay binding"):
        _environment(workspace=workspace)
    assert workspace.execution_evidence["container_removed"] is True
    assert relay.execution_evidence["closed"] is True
    assert not relay.socket_path.exists()
    assert relay.is_bound_to(owners[0])
    with pytest.raises(ValueError, match="already belongs"):
        workspace.claim_environment("retry")


@pytest.mark.parametrize("unknown", ["raises", "nonboolean"])
def test_uncertain_relay_ownership_retains_the_claim_and_error_cause(
    workspace, relay, monkeypatch, unknown
):
    original_bind = relay.bind

    def fail(environment, **options):
        original_bind(environment, **options)
        raise OSError("failure after relay binding")

    def query(environment):
        if unknown == "raises":
            raise RuntimeError("binding ownership unavailable")
        return None

    monkeypatch.setattr(relay, "bind", fail)
    monkeypatch.setattr(relay, "is_bound_to", query)
    with pytest.raises(OSError, match="after relay binding") as error:
        _environment(workspace=workspace)
    assert isinstance(error.value.__cause__, RuntimeError if unknown == "raises" else TypeError)
    assert workspace.execution_evidence["cleanup_unconfirmed"] is True
    assert relay.execution_evidence["closed"] is False
    with pytest.raises(ValueError, match="already belongs"):
        workspace.claim_environment("other")


def test_invalid_setup_resource_query_is_rejected_before_claim(workspace):
    with pytest.raises(TypeError, match="has_owned_resources"):
        with workspace.claim_environment_for_setup("invalid", has_owned_resources=object()):
            pytest.fail("invalid query accepted")
    workspace.claim_environment("caller")
