"""Robotics-specific workflow composition tests (split out of test_main)."""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.backends as robot_backend_resources
import alphaapollo.workflows._robotics.environment as robot_environment
import alphaapollo.workflows._robotics.providers as robot_providers
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.workflows import data as workflow_data
from alphaapollo.workflows.config import (
    ConfigError,
    execution_label,
    parse_run_config,
    run_config_for_cell,
)
from alphaapollo.workflows.records import WorkflowInput

workflow_main = importlib.import_module("alphaapollo.workflows.main")


def _run_mapping(tmp_path: Path) -> dict[str, Any]:
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "offline",
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": "Solve the public problem.",
                }
            ],
            "steps": [
                {
                    "id": "solve",
                    "kind": "agent",
                    "role": "solver",
                    "output": True,
                }
            ],
            "entry_step": "solve",
            "transitions": [],
        },
        "dataset": {
            "path": "prepared.jsonl",
            "format": "jsonl",
            "input_key": "question",
            "id_key": "task_id",
            "metadata_keys": ["source"],
        },
        "runtimes": {
            "solver": {
                "type": "alphaapollo",
                "options": {
                    "backend": {
                        "type": "fake",
                        "options": {
                            "text": None,
                            "verdict": "pass",
                            "feedback": "accepted",
                        },
                    },
                    "model": "offline-model",
                    "sampling": {"temperature": 0.0, "max_tokens": 64, "seed": 7},
                    "max_turns": 1,
                },
            }
        },
        "verifiers": {},
        "environment": {"type": "text_only", "options": {}},
        "output": {"directory": str(tmp_path / "output"), "format": "jsonl"},
    }


def _robot_task(*, tools: tuple[str, ...] = ()) -> SimpleNamespace:
    return SimpleNamespace(
        task_id="t1",
        prompt="pick up the cup",
        tools=tools,
        metadata={},
        task_payload={
            "benchmark": "fake",
            "environment_version": "test-v1",
            "simulator_seed": 7,
        },
    )


def _robotics_options() -> dict[str, Any]:
    return {
        "backend": {
            "type": "fake",
            "options": {
                "initial_observation": {"state": {"frame": 0}},
                "transitions": [
                    {
                        "observation": {"state": {"frame": 1}},
                        "steps_used": 1,
                        "terminated": True,
                        "truncated": False,
                        "success": True,
                        "termination_reason": "task_success",
                        "info": {"oracle": "fake-environment"},
                    }
                ],
            },
        },
        "providers": {
            "vla": {
                "type": "fake",
                "options": {
                    "actions": [
                        {
                            "kind": "continuous",
                            "arguments": {"values": [0.1, -0.2]},
                            "provenance": {"provider": "fake-vla"},
                        }
                    ]
                },
            },
            "perception": {"type": "fake", "options": {"items": []}},
        },
        "max_turns": 2,
        "max_episode_steps": 4,
        "simulator_seed": 7,
    }


@pytest.mark.parametrize("tool_id", ["inspect_image", "review_history"])
@pytest.mark.parametrize(
    "grants",
    [
        (),
        ("vla_act",),
        ("inspect_image",),
        ("review_history",),
        ("inspect_image", "review_history"),
    ],
)
def test_robotics_observation_tools_honor_task_grants(tmp_path, tool_id, grants):
    """Use the production factory: its provider bridge cannot guard local tools."""
    import io

    from PIL import Image

    from alphaapollo.common.environment.base import EnvironmentContext
    from alphaapollo.common.generation import ToolCall

    root = tmp_path / "artifacts"
    store = ArtifactStore(root)
    png = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(png, format="PNG")
    ref = store.ref(store.put(png.getvalue(), type_="image/png", created_by="test"))
    options = _robotics_options()
    options["artifact_root"] = str(root)
    options["backend"]["options"]["initial_observation"] = {
        "state": {},
        "artifact_refs": [ref.model_dump(mode="json")],
        "backend_metadata": {"artifact_roles": {"fixed_camera": ref.id}},
    }
    task = _robot_task(tools=grants)
    environment = robot_environment._robotics_environment(task, options)
    try:
        environment.init(
            EnvironmentContext(
                session_id="grant-test",
                actor="solver",
                task_id=task.task_id,
                user_prompt=task.prompt,
                task_payload=task.task_payload,
            )
        )
        arguments = {"camera": "fixed_camera"}
        if tool_id == "inspect_image":
            arguments.update(observation_id=0, bbox=[0, 0, 0.5, 0.5])
        else:
            arguments["observation_ids"] = [0]
        call = {
            "id": "read",
            "type": "function",
            "function": {
                "name": tool_id,
                "arguments": json.dumps(arguments),
            },
        }
        transition = environment.step({"tool_calls": [call]})
        granted = tool_id in grants
        assert transition.env_action_valid is granted
        payload = json.loads(transition.observation)
        assert payload["tool"]["ok"] is granted
        assert transition.metadata["episode_steps_used"] == 0
        assert transition.metadata["turns_used"] == 1
        assert not transition.done
        published = {spec.tool_id for spec in environment.tool_specs()}
        assert published & {"inspect_image", "review_history"} == set(grants) & {
            "inspect_image",
            "review_history",
        }
        if granted:
            response = SimpleNamespace(
                content="",
                tool_calls=(ToolCall(id="read", name=tool_id, arguments=json.dumps(arguments)),),
            )
            messages = environment.continuation_messages(response, transition)
            assert "OBSERVATION 0" in messages[-1]["content"][0]["text"]
            assert messages[-1]["content"][-1]["type"] == "image_url"
    finally:
        environment.close()


def test_robotics_resources_run_closed_loop_through_generic_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _run_mapping(tmp_path)
    raw["workflow"]["roles"][0]["tools"] = ["vla_act", "finish"]
    raw["environment"] = {"type": "robotics", "options": _robotics_options()}
    config = parse_run_config(raw, base_dir=tmp_path)
    original = runtime_resources._FakeBackend._generate_one

    def vla_call(backend: object, request: object) -> object:
        response = original(backend, request)  # type: ignore[arg-type]
        return replace(
            response,
            content="",
            finish_reason="tool_calls",
            tool_calls=(
                SimpleNamespace(
                    id="vla-call-1",
                    name="vla_act",
                    arguments=json.dumps({"instruction": "pick up the cup"}),
                ),
            ),
        )

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", vla_call)

    results = workflow_main.run_workflow(
        config,
        inputs=(
            WorkflowInput(
                input_id="libero-one",
                problem="pick up the cup",
                task_payload={
                    "instruction": "pick up the cup",
                    "benchmark": "libero",
                    "environment_version": "libero-v1.0.1",
                    "backend_metadata": {
                        "suite": "libero_spatial",
                        "task": 3,
                        "seed": 7,
                        "initial_state_index": 0,
                    },
                },
            ),
        ),
    )

    assert len(results) == 1
    assert isinstance(results[0].output, AgentResult)
    turn = results[0].output.turns[0]
    transition = turn.environment_transition
    payload = json.loads(transition.observation)
    assert transition.done is True
    assert transition.success is True
    assert transition.termination_reason == "task_success"
    assert payload["environment_success"] is True
    assert payload["observation"] == {"visible_views": []}
    assert payload["tool"]["ok"] is True
    assert payload["tool"]["tool_id"] == "vla_act"
    assert payload["tool"]["exit_code"] == 0
    assert turn.generation_response.tool_calls[0].name == "vla_act"


def test_repeated_cell_seed_does_not_replace_robotics_simulator_seed(tmp_path: Path) -> None:
    raw = _run_mapping(tmp_path)
    raw["environment"] = {"type": "robotics", "options": _robotics_options()}
    config = parse_run_config(raw, base_dir=tmp_path)

    cell = run_config_for_cell(
        config,
        run_dir=tmp_path / "cell",
        condition=execution_label(config),
        seed=0,
    )

    assert cell.runtimes["solver"].options["sampling"]["seed"] == 0
    assert cell.environment.options["simulator_seed"] == 7


def test_robotics_resource_construction_failure_closes_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[object] = []
    original = robot_backend_resources._fake_robot_backend

    def tracked_backend(value: object) -> object:
        backend = original(value)
        created.append(backend)
        return backend

    def fail_vla(_value: object) -> object:
        raise RuntimeError("VLA provider construction failed")

    monkeypatch.setattr(robot_backend_resources, "_fake_robot_backend", tracked_backend)
    monkeypatch.setattr(robot_providers, "_fake_vla_provider", fail_vla)

    with pytest.raises(RuntimeError, match="VLA provider construction failed"):
        robot_environment._robotics_environment(
            _robot_task(tools=("vla_act",)),
            _robotics_options(),
        )

    assert len(created) == 1
    with pytest.raises(RuntimeError, match="fake backend is closed"):
        created[0].reset(object(), object())  # type: ignore[attr-defined]


def test_libero_resource_composition_wires_artifact_store_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = _robotics_options()
    options["artifact_root"] = str(tmp_path / "artifacts")
    options["backend"] = {
        "type": "libero",
        "options": {"camera_height": 128, "camera_width": 128},
    }
    robot_environment._validate_robotics_environment_options(options)

    captured: dict[str, object] = {}

    def build_backend(value: object, *, artifact_store: object | None = None) -> object:
        captured["artifact_store"] = artifact_store
        return robot_backend_resources._fake_robot_backend(_robotics_options()["backend"])

    monkeypatch.setattr(robot_backend_resources, "_libero_robot_backend", build_backend)
    environment = robot_environment._robotics_environment(
        _robot_task(),
        options,
    )
    try:
        store = captured["artifact_store"]
        artifact = store.put(  # type: ignore[union-attr]
            b"frame",
            type_="image/png",
            created_by="test",
        )
        assert environment._load_artifact(store.ref(artifact)) == b"frame"  # type: ignore[union-attr]
    finally:
        environment.close()


def test_libero_resource_validation_requires_artifact_root() -> None:
    options = _robotics_options()
    options["backend"] = {
        "type": "libero",
        "options": {"camera_height": 128},
    }

    with pytest.raises(ConfigError, match="artifact_root is required"):
        robot_environment._validate_robotics_environment_options(options)


def test_libero_resource_validation_rejects_transport_options() -> None:
    options = _robotics_options()
    options["artifact_root"] = "runs/test/artifacts"
    options["backend"] = {
        "type": "libero",
        "options": {"endpoint": "http://libero.test"},
    }

    with pytest.raises(ConfigError, match="endpoint"):
        robot_environment._validate_robotics_environment_options(options)


def test_libero_resource_validation_checks_recording_options() -> None:
    options = _robotics_options()
    options["artifact_root"] = "runs/test/artifacts"
    options["backend"] = {
        "type": "libero",
        "options": {"record_dir": "runs/test/rollout", "record_fps": 20},
    }
    robot_environment._validate_robotics_environment_options(options)

    options["backend"]["options"] = {"record_dir": " "}
    with pytest.raises(ConfigError, match="record_dir"):
        robot_environment._validate_robotics_environment_options(options)

    options["backend"]["options"] = {"record_fps": 0}
    with pytest.raises(ConfigError, match="record_fps"):
        robot_environment._validate_robotics_environment_options(options)


@pytest.mark.parametrize("value", [True, -1, 1.5, "7"])
def test_robotics_resource_validation_checks_simulator_seed(value: object) -> None:
    options = _robotics_options()
    options["simulator_seed"] = value

    with pytest.raises(ConfigError, match="simulator_seed must be a non-negative integer"):
        robot_environment._validate_robotics_environment_options(options)


@pytest.mark.parametrize(
    ("name", "owner"),
    [
        ("max_episode_steps", "environment.options.max_episode_steps"),
        ("settle_steps", "evaluation Profile/evaluator"),
        ("image_orientation", "VLA adapter"),
    ],
)
def test_libero_resource_validation_names_moved_option_owner(
    name: str,
    owner: str,
) -> None:
    options = _robotics_options()
    options["artifact_root"] = "runs/test/artifacts"
    options["backend"] = {"type": "libero", "options": {name: 1}}

    with pytest.raises(ConfigError, match=owner.replace(".", r"\.")):
        robot_environment._validate_robotics_environment_options(options)


def test_enable_depth_reaches_the_backend_that_owns_the_geometry_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`back_project` is grantable, so a config must be able to turn depth on.

    Without this the geometry tools land inert: the model can be granted
    `back_project` and every call answers "metric depth is disabled".
    """

    options = _robotics_options()
    options["artifact_root"] = "runs/test/artifacts"
    options["backend"] = {"type": "libero", "options": {"enable_depth": True}}
    robot_environment._validate_robotics_environment_options(options)

    captured: dict[str, object] = {}

    class _Recorder:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    module = "alphaapollo.common.execution.robotics.backends"
    monkeypatch.setattr(f"{module}.LiberoBackend", _Recorder)
    robot_backend_resources._libero_robot_backend(
        options["backend"], artifact_store=ArtifactStore(tmp_path / "artifacts")
    )

    assert captured["enable_depth"] is True


def test_enable_depth_refuses_a_value_that_is_not_a_boolean() -> None:
    options = _robotics_options()
    options["artifact_root"] = "runs/test/artifacts"
    options["backend"] = {"type": "libero", "options": {"enable_depth": "yes"}}

    with pytest.raises(ConfigError, match="enable_depth must be a boolean"):
        robot_environment._validate_robotics_environment_options(options)


def test_mcp_provider_resources_are_created_and_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphaapollo.common.execution.tools.robotics import mcp as mcp_adapters

    options = _robotics_options()
    clients: list[object] = []

    class FakeClient:
        def __init__(self, endpoint: str, *, default_timeout_s: float) -> None:
            self.endpoint = endpoint
            self.default_timeout_s = default_timeout_s
            self.closed = False
            clients.append(self)

        def call_tool(
            self,
            _name: str,
            _arguments: object,
            *,
            timeout_s: float | None = None,
        ) -> object:
            return {"timeout_s": timeout_s}

        def close(self) -> None:
            self.closed = True

    options["providers"] = {
        "vla": {
            "type": "mcp",
            "options": {
                "endpoint": "http://vla.test/mcp",
                "provider": "vla-service",
                "timeout_s": 11,
            },
        },
        "perception": {
            "type": "mcp",
            "options": {
                "endpoint": "http://perception.test/mcp",
                "provider": "perception-service",
            },
        },
    }
    robot_environment._validate_robotics_environment_options(options)
    monkeypatch.setattr(mcp_adapters, "StreamableHTTPMCPClient", FakeClient)

    environment = robot_environment._robotics_environment(
        _robot_task(tools=("vla_act", "segment")), options
    )
    environment.close()

    assert [client.endpoint for client in clients] == [
        "http://vla.test/mcp",
        "http://perception.test/mcp",
    ]
    assert [client.closed for client in clients] == [True, True]


def test_robotics_episode_recovers_from_a_provider_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mid-episode provider fault is episode data, not an episode-ending error."""

    raw = _run_mapping(tmp_path)
    raw["workflow"]["roles"][0]["tools"] = ["vla_act", "finish"]
    raw["runtimes"]["solver"]["options"]["max_turns"] = 3
    raw["environment"] = {"type": "robotics", "options": _robotics_options()}
    config = parse_run_config(raw, base_dir=tmp_path)

    original_generate = runtime_resources._FakeBackend._generate_one
    counter = {"calls": 0}

    def vla_call(backend: object, request: object) -> object:
        response = original_generate(backend, request)  # type: ignore[arg-type]
        counter["calls"] += 1
        return replace(
            response,
            content="",
            finish_reason="tool_calls",
            tool_calls=(
                SimpleNamespace(
                    id=f"vla-call-{counter['calls']}",
                    name="vla_act",
                    arguments=json.dumps({"instruction": "pick up the cup"}),
                ),
            ),
        )

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", vla_call)

    class _FlakyVLAProvider:
        def __init__(self, inner: object) -> None:
            self._inner = inner
            self._calls = 0

        def predict(self, request: object) -> object:
            self._calls += 1
            if self._calls == 1:
                raise RuntimeError("VLA service unreachable")
            return self._inner.predict(request)  # type: ignore[attr-defined]

        def close(self) -> None:
            close = getattr(self._inner, "close", None)
            if callable(close):
                close()

    original_provider = robot_providers._fake_vla_provider
    monkeypatch.setattr(
        robot_providers,
        "_fake_vla_provider",
        lambda value: _FlakyVLAProvider(original_provider(value)),
    )

    results = workflow_main.run_workflow(
        config,
        inputs=(
            WorkflowInput(
                input_id="libero-recovery",
                problem="pick up the cup",
                task_payload={
                    "instruction": "pick up the cup",
                    "benchmark": "libero",
                    "environment_version": "libero-v1.0.1",
                    "backend_metadata": {
                        "suite": "libero_spatial",
                        "task": 3,
                        "seed": 7,
                        "initial_state_index": 0,
                    },
                },
            ),
        ),
    )

    turns = results[0].output.turns
    assert len(turns) == 2

    failed = json.loads(turns[0].environment_transition.observation)
    assert failed["tool"]["ok"] is False
    assert failed["tool"]["error"] == "VLA service unreachable"
    assert "VLA service unreachable" in failed["tool"]["traceback"]
    assert failed["tool"]["isError"] is True
    assert turns[0].environment_transition.done is False
    assert failed["environment_terminated"] is False
    assert failed["next_action_required"] is True

    recovered = turns[1].environment_transition
    assert recovered.done is True
    assert recovered.success is True
    assert recovered.termination_reason == "task_success"
    recovered_payload = json.loads(recovered.observation)
    assert recovered_payload["tool"]["ok"] is True
    assert recovered_payload["environment_success"] is True


def test_provider_validation_rejects_unknown_transport_types(tmp_path: Path) -> None:
    options = _robotics_options()
    options["artifact_root"] = str(tmp_path / "artifacts")
    options["providers"] = {
        "vla": {
            "type": "grpc",
            "options": {"endpoint": "http://vla.test", "provider": "some-vla"},
        },
        "perception": {
            "type": "mcp",
            "options": {"endpoint": "http://sam3.test/mcp", "provider": "sam3"},
        },
    }

    with pytest.raises(ConfigError, match="must be 'fake' or 'mcp'"):
        robot_environment._validate_robotics_environment_options(options)


def test_the_fake_backend_composes_array_valued_observation_state(
    tmp_path: Path,
) -> None:
    """A realistic proprio vector (a JSON array) must survive the frozen
    config round trip: tuples fail the observation's JSON validation, so
    the fake spec thaws before building records.
    """

    options = _robotics_options()
    options["artifact_root"] = str(tmp_path / "artifacts")
    options["backend"] = {
        "type": "fake",
        "options": {
            "initial_observation": {
                "state": {"proprio": {"robot0_proprio-state": [0.0, 0.0, 0.0]}}
            },
            "transitions": [],
        },
    }
    observation, _transitions, _reset_info = robot_backend_resources._fake_robot_backend_spec(
        options["backend"]
    )
    assert observation.state["proprio"]["robot0_proprio-state"] == (0.0, 0.0, 0.0)


def test_the_robocasa_backend_composes_through_the_environment_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registered robocasa type must reach _robocasa_robot_backend; no
    other test constructs a RoboCasa backend through composition.
    """

    options = _robotics_options()
    options["artifact_root"] = str(tmp_path / "artifacts")
    options["backend"] = {
        "type": "robocasa",
        "options": {"environment_version": "robocasa-921c9a5+robosuite-5ce6643"},
    }
    import alphaapollo.common.execution.robotics.backends as robotics_backends

    created: list[object] = []

    class _Recorder(robotics_backends.RoboCasaBackend):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)
            created.append(self)

    monkeypatch.setattr("alphaapollo.common.execution.robotics.backends.RoboCasaBackend", _Recorder)
    robot_environment._validate_robotics_environment_options(options)
    environment = robot_environment._robotics_environment(_robot_task(), options)
    try:
        assert len(created) == 1
    finally:
        environment.close()


def test_the_robocasa_backend_defaults_to_the_official_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without camera options the agent-path backend renders at the
    adjudicated official eval resolution (UPSTREAM.md), mirroring LIBERO.
    """

    options = _robotics_options()
    options["artifact_root"] = str(tmp_path / "artifacts")
    options["backend"] = {
        "type": "robocasa",
        "options": {"environment_version": "robocasa-921c9a5+robosuite-5ce6643"},
    }
    import alphaapollo.common.execution.robotics.backends as robotics_backends

    captured: dict[str, object] = {}

    class _Recorder(robotics_backends.RoboCasaBackend):
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr("alphaapollo.common.execution.robotics.backends.RoboCasaBackend", _Recorder)
    robot_environment._validate_robotics_environment_options(options)
    environment = robot_environment._robotics_environment(_robot_task(), options)
    try:
        assert captured["camera_height"] == 256
        assert captured["camera_width"] == 256
    finally:
        environment.close()


def test_the_robocasa_backend_accepts_a_camera_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backend options may pin a diagnostic resolution; it must reach the
    backend unchanged.
    """

    options = _robotics_options()
    options["artifact_root"] = str(tmp_path / "artifacts")
    options["backend"] = {
        "type": "robocasa",
        "options": {
            "environment_version": "robocasa-921c9a5+robosuite-5ce6643",
            "camera_height": 192,
            "camera_width": 192,
        },
    }
    import alphaapollo.common.execution.robotics.backends as robotics_backends

    captured: dict[str, object] = {}

    class _Recorder(robotics_backends.RoboCasaBackend):
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr("alphaapollo.common.execution.robotics.backends.RoboCasaBackend", _Recorder)
    robot_environment._validate_robotics_environment_options(options)
    environment = robot_environment._robotics_environment(_robot_task(), options)
    try:
        assert captured["camera_height"] == 192
        assert captured["camera_width"] == 192
    finally:
        environment.close()


@pytest.mark.parametrize("value", [0, -1, True, "256"])
def test_robocasa_backend_validation_rejects_nonpositive_cameras(value: object) -> None:
    options = {
        "type": "robocasa",
        "options": {
            "environment_version": "robocasa-921c9a5+robosuite-5ce6643",
            "camera_height": value,
            "camera_width": 192,
        },
    }

    with pytest.raises(ConfigError, match="camera_height must be a positive integer"):
        robot_backend_resources._validate_robocasa_backend_options(options["options"])


def test_the_remote_backend_composes_with_an_artifact_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options = _robotics_options()
    options["artifact_root"] = str(tmp_path / "artifacts")
    options["backend"] = {"type": "remote", "options": {"endpoint": "http://robot.test"}}
    robot_environment._validate_robotics_environment_options(options)

    def build_backend(value: object, *, artifact_store: object | None = None) -> object:
        return robot_backend_resources._fake_robot_backend(_robotics_options()["backend"])

    monkeypatch.setattr(robot_backend_resources, "_remote_robot_backend", build_backend)
    environment = robot_environment._robotics_environment(_robot_task(), options)
    try:
        assert callable(environment._load_artifact)
    finally:
        environment.close()


def test_a_prepared_robot_task_dataset_drives_the_environment_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Join the loader's envelope to the environment's task contract.

    The loader shapes ``robot_task`` rows and ``RobotEnvironment`` validates the
    shape it receives, but each is tested against its own fixture. Only running
    the two together proves the field names, the required identity fields, and
    the instruction cross-check still agree.
    """

    private_bddl = "PRIVATE-BDDL-CANARY"
    private_initial_state = "PRIVATE-INITIAL-STATE-CANARY"
    private_oracle = "PRIVATE-ORACLE-CANARY"
    private_timestamp = "PRIVATE-TIMESTAMP-CANARY"
    private_provider = "PRIVATE-PROVIDER-CANARY"
    raw = _run_mapping(tmp_path)
    raw["workflow"]["roles"][0]["tools"] = ["vla_act", "finish"]
    raw["runtimes"]["solver"]["options"]["max_turns"] = 2
    robotics_options = _robotics_options()
    private_observation = {
        "state": {"oracle": private_oracle},
        "timestamp": private_timestamp,
        "backend_metadata": {
            "environment": {
                "bddl_file": private_bddl,
                "init_states_file": private_initial_state,
            },
            "oracle_state": private_oracle,
        },
    }
    robotics_options["backend"]["options"]["initial_observation"] = private_observation
    robotics_options["backend"]["options"]["transitions"] = [
        {
            "observation": private_observation,
            "steps_used": 1,
            "terminated": False,
            "truncated": False,
            "success": None,
        },
        {
            "observation": private_observation,
            "steps_used": 2,
            "terminated": True,
            "truncated": False,
            "success": True,
            "termination_reason": "task_success",
            "info": {"oracle": private_oracle},
        },
    ]
    robotics_options["providers"]["vla"]["options"].update(
        {"provider": private_provider, "model": private_provider}
    )
    raw["environment"] = {"type": "robotics", "options": robotics_options}
    raw["dataset"].update(  # type: ignore[union-attr]
        {
            "path": "public.jsonl",
            "format": "jsonl",
            "task_payload_path": "private.jsonl",
            "task_payload_key": "env_payload",
            "task_payload_envelope": "robot_task",
        }
    )
    (tmp_path / "public.jsonl").write_text(
        json.dumps({"task_id": "one", "question": "pick up the cup", "source": "libero"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "private.jsonl").write_text(
        json.dumps(
            {
                "task_id": "one",
                "env_payload": json.dumps(
                    {
                        "benchmark": "libero",
                        "environment_version": "libero-v1.0.1",
                        "suite": "libero_spatial",
                        "task_index": 3,
                        "initial_state_index": 0,
                        "bddl_file": private_bddl,
                        "init_states_file": private_initial_state,
                        "oracle_state": private_oracle,
                    }
                ),
                "answer": "PRIVATE-EPISODE-CANARY",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config = parse_run_config(raw, base_dir=tmp_path)
    inputs = workflow_data.load_prepared_inputs(config)
    original = runtime_resources._FakeBackend._generate_one
    original_robot_backend = robot_backend_resources._fake_robot_backend
    generation_requests: list[object] = []
    robot_backends: list[object] = []

    def vla_call(backend: object, request: object) -> object:
        generation_requests.append(request)
        response = original(backend, request)  # type: ignore[arg-type]
        return replace(
            response,
            content="",
            finish_reason="tool_calls",
            tool_calls=(
                SimpleNamespace(
                    id=f"vla-call-{len(generation_requests)}",
                    name="vla_act",
                    arguments=json.dumps({"instruction": "pick up the cup", "max_actions": 1}),
                ),
            ),
        )

    def tracked_robot_backend(value: object) -> object:
        backend = original_robot_backend(value)
        robot_backends.append(backend)
        return backend

    monkeypatch.setattr(runtime_resources._FakeBackend, "_generate_one", vla_call)
    monkeypatch.setattr(robot_backend_resources, "_fake_robot_backend", tracked_robot_backend)

    results = workflow_main.run_workflow(config, inputs=inputs)

    assert len(results) == 1
    assert isinstance(results[0].output, AgentResult)
    assert len(results[0].output.turns) == 2
    transition = results[0].output.turns[-1].environment_transition
    assert transition.done is True
    assert transition.success is True
    assert json.loads(transition.observation)["tool"]["tool_id"] == "vla_act"
    assert "PRIVATE-EPISODE-CANARY" not in repr(results)
    assert len(generation_requests) == 2
    provider_bound_requests = [
        request.messages  # type: ignore[attr-defined]
        for request in generation_requests
    ]
    model_visible = json.dumps(provider_bound_requests, default=str, sort_keys=True)
    assert "pick up the cup" in model_visible
    user_content = next(
        message["content"] for message in provider_bound_requests[0] if message["role"] == "user"
    )
    assert isinstance(user_content, str)
    initial_payload = json.loads(user_content.split("\n\n", maxsplit=1)[1])
    assert initial_payload["observation"] == {"visible_views": []}
    assert initial_payload["turns_used"] == 0
    continuation_content = next(
        message["content"] for message in provider_bound_requests[1] if message["role"] == "tool"
    )
    assert isinstance(continuation_content, str)
    continuation_payload = json.loads(continuation_content)
    assert continuation_payload["tool"]["result"]["actions_executed"] == 1
    for canary in (
        private_bddl,
        private_initial_state,
        private_oracle,
        private_timestamp,
        private_provider,
    ):
        assert canary not in model_visible
        assert canary not in transition.observation
    for private_field in (
        "backend_metadata",
        "artifact_refs",
        "timestamp",
        "provider_metadata",
        "backend_info",
        "oracle_state",
        "bddl_file",
        "init_states_file",
    ):
        assert private_field not in model_visible
    backend_tasks = [
        backend.task  # type: ignore[attr-defined]
        for backend in robot_backends
        if backend.task is not None  # type: ignore[attr-defined]
    ]
    assert len(backend_tasks) == 1
    backend_task = backend_tasks[0]
    assert backend_task.backend_metadata["bddl_file"] == private_bddl
    assert backend_task.backend_metadata["init_states_file"] == private_initial_state
    assert backend_task.backend_metadata["oracle_state"] == private_oracle


def test_prepared_libero_horizon_is_honored_not_dropped() -> None:
    # The Backend refuses horizon fields in its task record and no separate
    # evaluator exists in-repo, so the prepared max_episode_steps must reach
    # the RobotEnvironment (today's enforcement owner) instead of being
    # silently discarded. Conflicts with explicit run options fail closed.
    resolve = robot_environment._resolve_robot_horizon

    assert resolve({"benchmark": "libero", "max_episode_steps": 220}, {}) == 220
    assert resolve({"benchmark": "liberopro", "max_episode_steps": 220}, {}) == 220
    assert resolve({"benchmark": "libero"}, {"max_episode_steps": 4}) == 4
    assert resolve({"benchmark": "libero", "max_episode_steps": 4}, {"max_episode_steps": 4}) == 4
    # A preparer may nest the horizon under backend_metadata; since #329 no
    # Backend owns one, so it resolves identically to the flat spelling.
    assert (
        resolve({"benchmark": "libero", "backend_metadata": {"max_episode_steps": 350}}, {}) == 350
    )
    assert (
        resolve(
            {"benchmark": "libero", "backend_metadata": {"max_episode_steps": 350}},
            {"max_episode_steps": 350},
        )
        == 350
    )
    with pytest.raises(ConfigError, match="conflicts"):
        resolve(
            {"benchmark": "libero", "backend_metadata": {"max_episode_steps": 350}},
            {"max_episode_steps": 500},
        )

    with pytest.raises(ConfigError, match="conflicts"):
        resolve({"benchmark": "libero", "max_episode_steps": 220}, {"max_episode_steps": 4})
    with pytest.raises(ConfigError, match="positive integer"):
        resolve({"benchmark": "libero", "max_episode_steps": 0}, {})
    with pytest.raises(ConfigError, match="positive integer"):
        resolve({"benchmark": "libero", "max_episode_steps": True}, {})


def test_prepared_libero_horizon_reaches_the_environment() -> None:
    options = _robotics_options()
    del options["max_episode_steps"]
    task = SimpleNamespace(
        task_id="task-7",
        prompt="pick up the cup",
        tools=(),
        metadata={"session_id": "episode-7"},
        task_payload={
            "benchmark": "libero",
            "environment_version": "libero-v1",
            "instruction": "pick up the cup",
            "suite": "libero_spatial",
            "task_index": 3,
            "initial_state_index": 2,
            "simulator_seed": 7,
            "max_episode_steps": 220,
        },
    )

    environment = robot_environment._robotics_environment(task, options)
    try:
        assert environment._max_episode_steps == 220
    finally:
        environment.close()


def test_prepared_horizon_reads_the_canonical_nested_shape() -> None:
    # The loader stores prepared fields under task_payload["backend_metadata"];
    # the resolver must read that canonical shape with the same conflict
    # discipline as the flat form.
    resolve = robot_environment._resolve_robot_horizon

    assert (
        resolve({"benchmark": "libero", "backend_metadata": {"max_episode_steps": 300}}, {}) == 300
    )
    assert (
        resolve(
            {"benchmark": "liberopro", "backend_metadata": {"max_episode_steps": 300}},
            {"max_episode_steps": 300},
        )
        == 300
    )
    with pytest.raises(ConfigError, match="conflicts"):
        resolve(
            {"benchmark": "libero", "backend_metadata": {"max_episode_steps": 300}},
            {"max_episode_steps": 500},
        )
    with pytest.raises(ConfigError, match="both flat and"):
        resolve(
            {
                "benchmark": "libero",
                "max_episode_steps": 300,
                "backend_metadata": {"max_episode_steps": 300},
            },
            {},
        )


def test_prepared_nested_horizon_reaches_the_environment() -> None:
    options = _robotics_options()
    del options["max_episode_steps"]
    task = SimpleNamespace(
        task_id="task-8",
        prompt="pick up the cup",
        tools=(),
        metadata={"session_id": "episode-8"},
        task_payload={
            "benchmark": "libero",
            "environment_version": "libero-v1",
            "instruction": "pick up the cup",
            "backend_metadata": {
                "suite": "libero_spatial",
                "task_index": 3,
                "max_episode_steps": 300,
            },
            "initial_state_index": 2,
            "simulator_seed": 7,
        },
    )

    environment = robot_environment._robotics_environment(task, options)
    try:
        assert environment._max_episode_steps == 300
    finally:
        environment.close()


def test_a_prepared_nested_horizon_reaches_the_environment() -> None:
    # A preparer may pin the official per-task horizon under backend_metadata;
    # with no Backend-owned enforcement since #329, the value must reach
    # RobotEnvironment, the sole enforcement owner.
    options = _robotics_options()
    del options["max_episode_steps"]
    del options["simulator_seed"]
    task = SimpleNamespace(
        task_id="task-9",
        prompt="set up the coffee station",
        tools=(),
        metadata={"session_id": "episode-9"},
        task_payload={
            "benchmark": "fake",
            "environment_version": "test-v1",
            "instruction": "set up the coffee station",
            "backend_metadata": {"max_episode_steps": 350},
            "simulator_seed": 7,
        },
    )

    environment = robot_environment._robotics_environment(task, options)
    try:
        assert environment._max_episode_steps == 350
    finally:
        environment.close()


def test_prepared_robocasa_horizon_reaches_backend_and_environment() -> None:
    from alphaapollo.common.execution.robotics.backends import FakeBackend
    from alphaapollo.common.execution.robotics.schemas import RobotObservation

    task = _robot_task()
    task.task_payload.update(benchmark="robocasa", backend_metadata={"max_episode_steps": 350})
    options = _robotics_options()
    del options["max_episode_steps"]
    received = []

    class RecordingBackend(FakeBackend):
        def reset(self, task, context):
            received.append(task)
            return super().reset(task, context)

    backend = RecordingBackend(initial_observation=RobotObservation(state={}))
    episode = robot_environment._bind_robot_episode(task, options, backend)
    try:
        episode.reset()
        assert received[0].backend_metadata["max_episode_steps"] == 350
        assert robot_environment._resolve_robot_horizon(task.task_payload, options) == 350
    finally:
        episode.close()


@pytest.mark.parametrize("benchmark", ["libero", "liberopro", "robocasa"])
@pytest.mark.parametrize("nested", [False, True])
def test_task_stream_requires_evaluation_before_backend_start(monkeypatch, benchmark, nested):
    task = _robot_task()
    task.task_payload["benchmark"] = benchmark
    if nested:
        task.task_payload["backend_metadata"] = {"protocol": "openpi"}
    else:
        task.task_payload["protocol"] = "openpi"
    options = _robotics_options()

    def unexpected(*args, **kwargs):
        pytest.fail("task-stream protocol must be rejected before resource acquisition")

    monkeypatch.setattr(robot_backend_resources, "_fake_robot_backend", unexpected)
    with pytest.raises(ConfigError, match="robotics_evaluation.*contiguous resets"):
        robot_environment._robotics_environment(task, options)
