"""Relay publication failures with a real socket/server and controlled filesystem faults."""

import json
import tempfile
import threading
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.environment import robot_relay
from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.robot_relay import RobotRelay, tool_documents
from alphaapollo.domains.robotics.runtime import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotObservation,
    RobotTask,
)
from alphaapollo.domains.robotics.runtime.backends.fake import FakeBackend
from alphaapollo.tool_execution.environments import EnvironmentContext
from alphaapollo.tool_execution.environments.default.bridge import FakeToolBridge
from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools.base import ToolSpec

SPECS = (
    ToolSpec(
        tool_id="z_move",
        description="Constructed move capability.",
        parameters={
            "type": "object",
            "properties": {"z": {"type": "number"}, "x": {"type": "number"}},
        },
    ),
    ToolSpec(
        tool_id="a_view",
        description="Constructed observation capability.",
        parameters={"type": "object"},
    ),
    ToolSpec(
        tool_id="hidden",
        description="Internal capability.",
        parameters={"type": "object"},
        model_visible=False,
    ),
)


def _environment(**options):
    """Construct a real Environment from shared runtime fixtures that ship in the cut."""

    instruction = "pick the red cube"
    options.setdefault("catalog", ToolCatalog(spec for spec in SPECS if spec.model_visible))
    episode = BackendRobotEpisode(
        backend=FakeBackend(initial_observation=RobotObservation(state=[0.0, 0.0, 0.0])),
        task=RobotTask(
            task_id="t1", benchmark="fake", instruction=instruction, environment_version="test-v1"
        ),
        reset_context=EpisodeResetContext(episode_id="s1", initial_state_index=0, simulator_seed=7),
    )
    return RobotEnvironment(
        episode=episode,
        instruction=instruction,
        task_id="t1",
        benchmark="fake",
        tool_bridge=FakeToolBridge([]),
        **options,
    )


@pytest.fixture
def relay(monkeypatch):
    # Keep real Unix socket paths short; both levels are deleted after every test.
    with tempfile.TemporaryDirectory(prefix="apollo-bind-", dir="/tmp") as directory:
        monkeypatch.setattr(robot_relay, "_socket_parent", lambda: directory)
        instance = RobotRelay()
        try:
            yield instance
        finally:
            instance.close()


@pytest.mark.parametrize("stage", ["serialize", "write", "chmod", "replace"])
@pytest.mark.parametrize("failure", [OSError, TypeError, KeyboardInterrupt, SystemExit])
def test_failed_publication_does_not_bind_or_grant_tools(relay, monkeypatch, stage, failure):
    temporary = relay._tools_file.with_suffix(".tmp")
    before = relay._tools_file.read_bytes()
    original_write, original_chmod, original_replace = Path.write_text, Path.chmod, Path.replace

    def write(path, text, *args, **kwargs):
        if path == temporary:
            original_write(path, text[:7], *args, **kwargs)
            raise failure("publication failed")
        return original_write(path, text, *args, **kwargs)

    def chmod(path, *args, **kwargs):
        if path == temporary:
            raise failure("publication failed")
        return original_chmod(path, *args, **kwargs)

    def replace(path, *args, **kwargs):
        if path == temporary:
            raise failure("publication failed")
        return original_replace(path, *args, **kwargs)

    def serialize(specs):
        raise failure("publication failed")

    with monkeypatch.context() as fault:
        if stage == "serialize":
            fault.setattr(robot_relay, "tool_documents", serialize)
        else:
            fault.setattr(
                Path,
                {"write": "write_text", "chmod": "chmod", "replace": "replace"}[stage],
                {"write": write, "chmod": chmod, "replace": replace}[stage],
            )
        with pytest.raises(failure, match="publication failed"):
            relay.bind(object(), tool_specs=SPECS, workspace=object())
    assert relay.execution_evidence["allowed_tool_ids"] == []
    assert relay.execution_evidence["closed"] is False
    assert relay._tools_file.read_bytes() == before
    assert not temporary.exists()
    environment = object()
    relay.bind(environment, tool_specs=SPECS)
    assert relay.execution_evidence["allowed_tool_ids"] == ["a_view", "z_move"]
    assert json.loads(relay._tools_file.read_text()) == tool_documents(SPECS[:2])


def test_failed_temporary_cleanup_preserves_the_publication_error(relay, monkeypatch):
    temporary = relay._tools_file.with_suffix(".tmp")
    original_write, original_unlink = Path.write_text, Path.unlink

    def write(path, *args, **kwargs):
        if path == temporary:
            original_write(path, "partial", encoding="utf-8")
            raise OSError("publication failed")
        return original_write(path, *args, **kwargs)

    def unlink(path, *args, **kwargs):
        if path == temporary:
            raise PermissionError("temporary cleanup failed")
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "write_text", write)
        fault.setattr(Path, "unlink", unlink)
        with pytest.raises(OSError, match="publication failed") as error:
            relay.bind(object(), tool_specs=SPECS)
    assert isinstance(error.value.__cause__, PermissionError)
    assert relay.execution_evidence["allowed_tool_ids"] == []
    assert temporary.exists()
    temporary.unlink()
    relay.bind(object(), tool_specs=SPECS)
    assert relay.execution_evidence["allowed_tool_ids"] == ["a_view", "z_move"]


@pytest.mark.parametrize("operation", ["bind", "close", "program"])
def test_publication_is_serialized_with_other_binding_and_close(relay, monkeypatch, operation):
    entered, release, competing, finished = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    errors, competing_errors = [], []
    environment = object()
    if operation == "program":
        environment = _environment()
        environment.init(
            EnvironmentContext(
                session_id="s1",
                actor="solver",
                task_id="t1",
                user_prompt="pick the red cube",
                task_payload={},
            )
        )
    original_write = Path.write_text
    temporary = relay._tools_file.with_suffix(".tmp")

    def write(path, *args, **kwargs):
        if path == temporary:
            entered.set()
            assert release.wait(5)
        return original_write(path, *args, **kwargs)

    def bind():
        try:
            relay.bind(environment, tool_specs=SPECS)
        except BaseException as error:
            errors.append(error)

    def compete():
        competing.set()
        try:
            if operation == "bind":
                relay.bind(object(), tool_specs=SPECS)
            elif operation == "close":
                relay.close()
            else:
                assert relay.during_bash("constructed-noop", lambda: "done") == "done"
        except BaseException as error:
            competing_errors.append(error)
        finally:
            finished.set()

    monkeypatch.setattr(Path, "write_text", write)
    first = threading.Thread(target=bind)
    second = threading.Thread(target=compete)
    first.start()
    try:
        assert entered.wait(5)
        second.start()
        assert competing.wait(5)
        assert not finished.wait(0.3)
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
        if operation == "program":
            environment.close()
    assert not first.is_alive() and not second.is_alive()
    assert errors == []
    if operation == "bind":
        assert len(competing_errors) == 1
        assert isinstance(competing_errors[0], RuntimeError)
        assert "already bound" in str(competing_errors[0])
        assert json.loads(relay._tools_file.read_text()) == tool_documents(SPECS[:2])
    elif operation == "close":
        assert competing_errors == []
        assert not relay.socket_path.exists()
    else:
        assert competing_errors == []
