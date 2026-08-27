"""The packaged robotics demo configs compose and load real prepared payloads."""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from alphaapollo.common.environment import EnvironmentContext, TextOnlyToolBridge
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.execution.robotics.backends import LiberoBackend
from alphaapollo.common.execution.robotics.backends import libero as libero_backend
from alphaapollo.workflows import data as workflow_data
from alphaapollo.workflows import resources as workflow_resources
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.resources import validate_composition_config
from examples.robotics.services.pi05_vla_server import (
    _DEFAULT_STORED_ORIENTATION,
    _to_pi05_training_orientation,
)

REPOSITORY_ROOT = Path(__file__).parents[2]
CONFIG_DIR = REPOSITORY_ROOT / "examples/robotics/configs"
DEMOS = ("libero_demo", "robocasa_demo")
workflow_main = importlib.import_module("alphaapollo.workflows.main")


def _demo_config(name: str) -> tuple[dict, object]:
    raw_config = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
    return raw_config, parse_run_config(raw_config, base_dir=CONFIG_DIR)


def test_libero_demo_example_loads_robot_task_payload() -> None:
    raw_config, config = _demo_config("libero_demo")
    # parse_run_config only checks the shape of each resource; the runtime
    # option names are validated here, so a renamed option must be asserted
    # after this call or the test passes against a config the runner rejects.
    validate_composition_config(config)
    inputs = workflow_data.load_prepared_inputs(config)

    assert raw_config["workflow"]["roles"][0]["tools"] == ["vla_act", "finish"]
    assert raw_config["runtimes"]["solver"]["options"]["tools"] == [
        "vla_act",
        "finish",
    ]
    assert raw_config["runtimes"]["solver"]["options"]["max_turns"] == 60
    assert "max_actions 25" in raw_config["workflow"]["roles"][0]["system_prompt"]
    assert raw_config["environment"]["options"]["max_turns"] == 60
    assert inputs[0].task_payload["benchmark"] == "libero"
    assert inputs[0].task_payload["environment_version"] == "libero-v1.0.1"
    assert (
        inputs[0].task_payload["backend_metadata"]["source_revision"]
        == libero_backend._OFFICIAL_LIBERO_REVISION
    )
    assert inputs[0].task_payload["backend_metadata"]["suite"] == "libero_spatial"
    assert inputs[0].task_payload["backend_metadata"]["task_index"] == 0


def test_libero_demo_payload_passes_real_backend_task_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_config, config = _demo_config("libero_demo")
    prepared = workflow_data.load_prepared_inputs(config)[0]

    class ReachedOfficialRuntimePreflight(RuntimeError):
        pass

    def stop_before_official_runtime() -> dict[str, object]:
        raise ReachedOfficialRuntimePreflight("validated bundled LIBERO provenance")

    monkeypatch.setattr(
        libero_backend,
        "_preflight_official_libero_runtime",
        stop_before_official_runtime,
    )
    environment = RobotEnvironment(
        backend=LiberoBackend(),
        tool_bridge=TextOnlyToolBridge(),
        simulator_seed=raw_config["environment"]["options"]["simulator_seed"],
    )

    try:
        with pytest.raises(
            ReachedOfficialRuntimePreflight,
            match="validated bundled LIBERO provenance",
        ):
            environment.init(
                EnvironmentContext(
                    session_id="libero-demo-validation",
                    actor="solver",
                    task_id=prepared.input_id,
                    user_prompt=prepared.problem,
                    task_payload=dict(prepared.task_payload),
                )
            )
    finally:
        environment.close()


def test_robocasa_demo_example_loads_robot_task_payload() -> None:
    _, config = _demo_config("robocasa_demo")
    validate_composition_config(config)

    runtime_options = config.runtimes["solver"].options
    assert runtime_options["image_history_messages"] == 4
    assert "image_history_turns" not in runtime_options

    inputs = workflow_data.load_prepared_inputs(config)

    assert inputs[0].task_payload["benchmark"] == "robocasa"
    assert inputs[0].task_payload["environment_version"].startswith("robocasa-")
    assert inputs[0].task_payload["backend_metadata"]["task_name"] == "AddIceCubes"
    assert inputs[0].task_payload["backend_metadata"]["scene_seed"] == 856949794


@pytest.mark.parametrize(
    ("name", "expected_simulator_seed"),
    [("libero_demo", 7), ("robocasa_demo", 856949794)],
)
def test_bundled_demo_direct_run_resets_without_a_sampling_seed(
    name: str,
    expected_simulator_seed: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_config = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
    runtime_options = raw_config["runtimes"]["solver"]["options"]
    assert "seed" not in runtime_options["sampling"]
    runtime_options["backend"] = {
        "type": "fake",
        "options": {"text": None, "verdict": "pass", "feedback": "accepted"},
    }
    runtime_options["model"] = "offline-model"
    runtime_options["max_turns"] = 1

    environment_options = raw_config["environment"]["options"]
    environment_options["backend"] = {
        "type": "fake",
        "options": {
            "initial_observation": {"state": {}},
            "transitions": [
                {
                    "observation": {"state": {}},
                    "steps_used": 1,
                    "terminated": True,
                    "truncated": False,
                    "success": True,
                    "termination_reason": "task_success",
                }
            ],
        },
    }
    environment_options["providers"] = {
        "vla": {
            "type": "fake",
            "options": {
                "actions": [
                    {
                        "kind": "continuous",
                        "arguments": {"values": [0.0]},
                        "provenance": {"provider": "test"},
                    }
                ]
            },
        },
        "perception": {"type": "fake", "options": {"items": []}},
    }
    environment_options["max_turns"] = 1
    environment_options["max_episode_steps"] = 1
    raw_config["output"]["directory"] = str(tmp_path / name)
    config = parse_run_config(raw_config, base_dir=CONFIG_DIR)

    original_generate = workflow_resources._FakeBackend._generate_one
    original_robot_backend = workflow_resources._fake_robot_backend
    robot_backends: list[object] = []

    def vla_call(backend: object, request: object) -> object:
        response = original_generate(backend, request)  # type: ignore[arg-type]
        return replace(
            response,
            content="",
            finish_reason="tool_calls",
            tool_calls=(
                SimpleNamespace(
                    id="vla-call-1",
                    name="vla_act",
                    arguments=json.dumps({"instruction": "complete the task"}),
                ),
            ),
        )

    def tracked_robot_backend(value: object) -> object:
        backend = original_robot_backend(value)
        robot_backends.append(backend)
        return backend

    monkeypatch.setattr(workflow_resources._FakeBackend, "_generate_one", vla_call)
    monkeypatch.setattr(workflow_resources, "_fake_robot_backend", tracked_robot_backend)

    results = workflow_main.run_workflow(
        config,
        inputs=workflow_data.load_prepared_inputs(config),
    )

    assert len(results) == 1
    reset_contexts = [
        backend.reset_context  # type: ignore[attr-defined]
        for backend in robot_backends
        if backend.reset_context is not None  # type: ignore[attr-defined]
    ]
    assert len(reset_contexts) == 1
    assert reset_contexts[0].simulator_seed == expected_simulator_seed


def test_demo_configs_keep_the_default_input_template() -> None:
    """A non-default ``input_template`` would abort the whole batch at reset.

    ``load_prepared_inputs`` copies ``problem`` into the private task payload as
    ``instruction``, and ``RoboticsEnvironment._build_task`` refuses a payload
    whose instruction differs from the public ``user_prompt`` -- which is the
    *rendered* ``input_template``. Leaving role and step templates unset keeps
    the executor on its ``{problem}`` default, which is the only rendering that
    reproduces the instruction verbatim.
    """

    for name in DEMOS:
        _, config = _demo_config(name)
        assert [role.input_template for role in config.workflow.roles] == [
            None for _ in config.workflow.roles
        ], name
        assert [step.input_template for step in config.workflow.steps] == [
            None for _ in config.workflow.steps
        ], name

        prepared = workflow_data.load_prepared_inputs(config)[0]
        assert prepared.task_payload["instruction"] == prepared.problem, name


def test_demo_configs_write_outputs_beside_their_artifacts() -> None:
    """Outputs anchor at the repository-root ``runs/`` like every other example.

    ``output.directory`` resolves against the config file while the robotics
    ``artifact_root`` resource option resolves against the working directory, so
    a bare ``runs/<demo>`` output would bury trajectories under
    ``examples/robotics/configs/`` while the frames they reference went to
    ``<cwd>/runs/<demo>/artifacts``.
    """

    for name in DEMOS:
        raw_config, config = _demo_config(name)
        assert config.output.directory == REPOSITORY_ROOT / "runs" / name, name
        assert raw_config["environment"]["options"]["artifact_root"] == f"runs/{name}/artifacts", (
            name
        )


def test_pi05_adapter_maps_raw_frames_to_the_training_orientation() -> None:
    np = pytest.importorskip("numpy")
    raw = np.asarray(
        [
            [[1, 0, 0], [2, 0, 0]],
            [[3, 0, 0], [4, 0, 0]],
        ],
        dtype=np.uint8,
    )

    transformed = _to_pi05_training_orientation(raw, stored_orientation="raw")

    assert _DEFAULT_STORED_ORIENTATION == "raw"
    assert transformed[:, :, 0].tolist() == [[4, 3], [2, 1]]
