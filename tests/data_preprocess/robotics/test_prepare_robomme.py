"""Official 800-record preparation, disk joins, and real evaluation planning."""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from alphaapollo.common.execution.robotics.backends.robomme import REVISION, SUITES
from alphaapollo.data_preprocess import read_prepared
from alphaapollo.data_preprocess.robotics import prepare_robomme as preparer
from alphaapollo.workflows.config import parse_run_config
from alphaapollo.workflows.data import InputDataError, load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan
from tests.workflows.test_robotics_evaluation import _raw_config

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def source():
    path = Path(
        os.environ.get("ALPHAAPOLLO_TEST_ROBOMME_SOURCE", ROOT / "third_party/robomme_benchmark")
    )
    if not (path / "src/robomme/env_metadata/test").is_dir():
        pytest.skip("initialize the pinned RoboMME source or set ALPHAAPOLLO_TEST_ROBOMME_SOURCE")
    return path


def config(prepared, tmp_path):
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
            ROOT / "alphaapollo/configs/evaluation_profile/robotics/robomme_official_v1.yaml"
        ).read_text()
    )
    raw["execution"]["coverage"]["suites"] = list(SUITES)
    return parse_run_config(raw)


@pytest.fixture
def prepared(source, tmp_path):
    result = preparer.prepare(
        source=source, output_root=tmp_path / "prepared", output_format="jsonl"
    )
    return result, config(result, tmp_path)


def official(source):
    """Independent expected records from the actual source JSON, not preparer.load."""
    expected = {}
    for suite, tasks in SUITES.items():
        for task_index, task in enumerate(tasks):
            path = source / "src/robomme/env_metadata/test" / f"record_dataset_{task}_metadata.json"
            payload = json.loads(path.read_text())
            for record in payload["records"]:
                expected[(suite, task_index, task, record["episode"])] = (
                    record["seed"],
                    record["difficulty"],
                )
    return expected


def test_official_800_records_keep_private_identity_and_exact_seeds(source, prepared):
    dataset, configuration = prepared
    public = [json.loads(line) for line in dataset.public_splits["test"].read_text().splitlines()]
    private = read_prepared("robomme_public_test", "v1", dataset.root.parent.parent)
    expected = official(source)
    assert len(expected) == len(public) == len(private) == 800
    assert len({row["task_uid"] for row in public}) == 800
    assert {row["statement"] for row in public} == {preparer.INSTRUCTION}
    for row in public:
        assert "env_payload" not in row
        assert not {
            "episode_seed",
            "episode_idx",
            "difficulty",
            "initial_state_index",
        }.intersection(row)
        assert "grounded_subgoal" not in json.dumps(row)
    actual = {}
    for row in private:
        metadata = row.env_payload
        key = (
            metadata["suite"],
            metadata["task_index"],
            metadata["task_name"],
            metadata["episode_idx"],
        )
        actual[key] = (metadata["episode_seed"], metadata["difficulty"])
        assert metadata["initial_state_index"] == metadata["episode_idx"]
        assert metadata["source_revision"] == row.source_revision == REVISION
        assert metadata["split"] == "test"
    assert actual == expected
    inputs = load_prepared_inputs(configuration)
    assert len(inputs) == 800
    assert {item.input_id for item in inputs} == {row["task_uid"] for row in public}


def test_official_800_identities_survive_planning_and_input_reordering(source, prepared):
    _, configuration = prepared
    inputs = load_prepared_inputs(configuration)
    plan = build_robotics_episode_plan(configuration, inputs, driver_identity="mme-test")
    reversed_plan = build_robotics_episode_plan(
        configuration, tuple(reversed(inputs)), driver_identity="mme-test"
    )
    assert [episode.to_dict() for episode in reversed_plan] == [
        episode.to_dict() for episode in plan
    ]
    assert len(plan) == len({episode.episode_id for episode in plan}) == 800
    assert len({episode.task_uid for episode in plan}) == 16
    assert Counter(episode.suite for episode in plan) == {suite: 200 for suite in SUITES}
    expected = official(source)
    actual = {}
    for episode in plan:
        metadata = episode.task.backend_metadata
        key = (episode.suite, episode.task_index, metadata["task_name"], episode.rollout_index)
        actual[key] = (episode.reset_seed, metadata["difficulty"])
        assert episode.initial_state_index == episode.rollout_index == metadata["episode_idx"]
        assert episode.reset_seed == metadata["episode_seed"]
        assert (episode.prediction_horizon, episode.replan_steps, episode.settling_steps) == (
            20,
            16,
            0,
        )
        assert episode.policy_horizon == 1301
        assert episode.task.instruction == preparer.INSTRUCTION
    assert actual == expected


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "seed", "index"])
def test_broken_fixed_test_coverage_is_rejected_before_resources(prepared, corruption):
    _, configuration = prepared
    inputs = list(load_prepared_inputs(configuration))
    if corruption == "missing":
        inputs.pop()
    elif corruption == "duplicate":
        inputs[-1] = inputs[0]
    else:
        item = inputs[0]
        metadata = dict(item.task_payload["backend_metadata"])
        metadata["episode_seed" if corruption == "seed" else "episode_idx"] = (
            True if corruption == "seed" else 1
        )
        inputs[0] = replace(item, task_payload={**item.task_payload, "backend_metadata": metadata})
    with pytest.raises((InputDataError, ValueError)):
        build_robotics_episode_plan(configuration, inputs, driver_identity="mme-test")


def test_wrong_source_revision_is_rejected_before_reading_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(
        preparer.subprocess,
        "check_output",
        lambda args, **kwargs: "0" * 40 if "rev-parse" in args else "",
    )
    with pytest.raises(ValueError, match="clean official source"):
        preparer.load(tmp_path)
