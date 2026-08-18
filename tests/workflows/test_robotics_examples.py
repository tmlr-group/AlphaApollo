"""The packaged robotics demo configs compose and load real prepared payloads."""

from __future__ import annotations

from pathlib import Path

import yaml

from alphaapollo.workflows import data as workflow_data
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.resources import validate_composition_config


def test_libero_demo_example_loads_robot_task_payload() -> None:
    repository_root = Path(__file__).parents[2]
    raw_config = yaml.safe_load(
        (repository_root / "examples/robotics/configs/libero_demo.yaml").read_text()
    )
    config = parse_run_config(
        raw_config,
        base_dir=repository_root / "examples/robotics/configs",
    )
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
    repository_root = Path(__file__).parents[2]
    config = parse_run_config(
        yaml.safe_load(
            (repository_root / "examples/robotics/configs/robocasa_demo.yaml").read_text()
        ),
        base_dir=repository_root / "examples/robotics/configs",
    )
    validate_composition_config(config)

    runtime_options = config.runtimes["solver"].options
    assert runtime_options["image_history_messages"] == 4
    assert "image_history_turns" not in runtime_options

    inputs = workflow_data.load_prepared_inputs(config)

    assert inputs[0].task_payload["benchmark"] == "robocasa"
    assert inputs[0].task_payload["environment_version"].startswith("robocasa-")
    assert inputs[0].task_payload["backend_metadata"]["task_name"] == "AddIceCubes"
    assert inputs[0].task_payload["backend_metadata"]["scene_seed"] == 856949794
