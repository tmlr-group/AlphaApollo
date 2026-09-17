"""Disk-prepared Pro/MME rows must reach their own harness task validators."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from alphaapollo.data_preprocess.robotics import prepare_liberopro as pro
from alphaapollo.workflows.config import ResourceConfig, parse_run_config
from alphaapollo.workflows.data import InputDataError, load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan
from tests.data_preprocess.robotics.test_prepare_liberopro import published_cell as _published
from tests.data_preprocess.robotics.test_prepare_robomme import prepared as _prepared
from tests.data_preprocess.robotics.test_prepare_robomme import source as _source
from tests.workflows.test_robotics_evaluation import _raw_config

published_cell = _published
prepared = _prepared
source = _source
ROOT = Path(__file__).resolve().parents[2]


def backend(route):
    if route == "harness":
        return {"type": "harness", "options": {}}
    options = {"endpoint": "http://127.0.0.1:8080", "version": 2}
    if route == "remote_harness":
        options["adapter"] = "harness"
    return {"type": "remote", "options": options}


@pytest.fixture
def proconfig(published_cell, tmp_path, monkeypatch):
    assets, suite, _ = published_cell
    pro.prepare_assets(asset_root=assets)
    monkeypatch.setattr(pro, "_initial_state_count", lambda _: 50)
    prepared = pro.prepare(
        asset_root=assets, suite=suite, output_root=tmp_path / "prepared", output_format="jsonl"
    )
    raw = _raw_config(tmp_path)
    raw["dataset"] = {
        "path": str(prepared.public_splits["test"]),
        "format": "jsonl",
        "input_key": "statement",
        "id_key": "task_uid",
        "task_payload_path": str(prepared.private_splits["test"]),
        "task_payload_key": "env_payload",
        "task_payload_envelope": "robot_task",
    }
    raw["evaluation_profile"] = yaml.safe_load(
        (
            ROOT / "alphaapollo/configs/evaluation_profile/robotics/liberopro_native_v1.yaml"
        ).read_text()
    )
    raw["evaluation_profile"].update(
        profile_id="harness_pro_planning_test", simulator_seed_scope="episode"
    )
    raw["execution"]["coverage"]["suites"] = [suite]
    return raw


@pytest.mark.parametrize("route", ["harness", "remote_harness", "remote"])
def test_pro_prepared_rows_plan_with_benchmark_specific_validation(proconfig, route):
    proconfig["environment"]["options"]["backend"] = backend(route)
    config = parse_run_config(proconfig)
    rows = load_prepared_inputs(config)
    plan = build_robotics_episode_plan(config, rows, driver_identity="planning-test")
    assert len(plan) == 500
    assert len({item.task_uid for item in plan}) == 10
    assert {item.initial_state_index for item in plan} == set(range(50))
    assert all(item.task.benchmark == "liberopro" for item in plan)
    changed = []
    for row in rows:
        payload = dict(row.task_payload)
        payload["backend_metadata"] = {**payload["backend_metadata"], "task_order_index": 1}
        changed.append(replace(row, task_payload=payload))
    proconfig["evaluation_profile"]["task_order_index"] = 1
    reordered = build_robotics_episode_plan(
        parse_run_config(proconfig), changed, driver_identity="planning-test"
    )
    assert len(reordered) == 500
    assert all(item.task.backend_metadata["task_order_index"] == 1 for item in reordered)
    if route != "remote":
        # Preserved task-order support must not relax the Pro asset identity contract.
        payload = dict(rows[0].task_payload)
        metadata = dict(payload["backend_metadata"])
        metadata.pop("asset_init_states_sha256")
        payload["backend_metadata"] = metadata
        invalid = [replace(rows[0], task_payload=payload), *rows[1:]]
        with pytest.raises(InputDataError, match="asset_init_states_sha256"):
            build_robotics_episode_plan(config, invalid, driver_identity="planning-test")


@pytest.mark.parametrize("route", ["harness", "remote_harness"])
def test_actual_official_mme_800_rows_plan_with_own_validator(prepared, route):
    _, config = prepared
    config = replace(
        config, environment=ResourceConfig(type="robotics", options={"backend": backend(route)})
    )
    rows = load_prepared_inputs(config)
    plan = build_robotics_episode_plan(config, rows, driver_identity="planning-test")
    assert len(plan) == 800 and len({item.task_uid for item in plan}) == 16
    assert all(item.task.benchmark == "robomme" for item in plan)
    assert {item.initial_state_index for item in plan} == set(range(50))
    for item in plan:
        assert item.reset_seed == item.task.backend_metadata["episode_seed"]
    row = rows[0]
    payload = dict(row.task_payload)
    payload["backend_metadata"] = {**payload["backend_metadata"], "task_order_index": 1}
    changed = [replace(row, task_payload=payload), *rows[1:]]
    with pytest.raises(InputDataError, match="task_order_index=0"):
        build_robotics_episode_plan(config, changed, driver_identity="planning-test")
