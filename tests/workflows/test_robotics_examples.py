"""The packaged robotics demo configs compose and load real prepared payloads."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from alphaapollo.workflows import data as workflow_data
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.resources import validate_composition_config
from examples.robotics.services.pi05_vla_server import (
    _DEFAULT_STORED_ORIENTATION,
    _to_pi05_training_orientation,
)

REPOSITORY_ROOT = Path(__file__).parents[2]
CONFIG_DIR = REPOSITORY_ROOT / "examples/robotics/configs"
DEMOS = ("libero_demo", "robocasa_demo")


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
    assert inputs[0].task_payload["backend_metadata"]["suite"] == "libero_spatial"
    assert inputs[0].task_payload["backend_metadata"]["task_index"] == 0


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
