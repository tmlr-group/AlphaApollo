from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from alphaapollo.workflows.config import (
    ConfigError,
    evaluation_profile_digest,
    parse_run_config,
)
from alphaapollo.workflows.main import main as run_cli
from alphaapollo.workflows.records import WorkflowInput
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.run import build_robotics_episode_plan, run_robotics_evaluation


def _profile() -> dict[str, object]:
    return {
        "profile_id": "test_libero_v1",
        "authority_revision": "authority-1",
        "benchmark_revision": "benchmark-1",
        "rollouts_per_task": 2,
        "numpy_seed": 7,
        "simulator_seed": 11,
        "settling_action": [0.0] * 7,
        "settling_steps": 1,
        "prediction_horizon": 2,
        "replan_steps": 1,
        "invalid_episode_retries": 0,
        "initial_state_selection": "rollout_index_mod_available",
        "success_metric": "backend_task_success",
        "suites": [
            {
                "name": "suite_a",
                "task_count": 1,
                "policy_horizon": 2,
                "formal_score": True,
            }
        ],
    }


def _raw_config(tmp_path: Path) -> dict[str, object]:
    observation = {"state": {"step": 0}}
    transitions = [
        {
            "observation": {"state": {"step": 1}},
            "steps_used": 1,
            "terminated": False,
            "truncated": False,
            "success": None,
        },
        {
            "observation": {"state": {"step": 2}},
            "steps_used": 2,
            "terminated": True,
            "truncated": False,
            "success": True,
            "termination_reason": "task_success",
        },
    ]
    return {
        "version": 1,
        "workflow": None,
        "dataset": {"path": str(tmp_path / "unused.jsonl")},
        "runtimes": {},
        "verifiers": {},
        "environment": {
            "type": "robotics",
            "options": {
                "backend": {
                    "type": "fake",
                    "options": {
                        "initial_observation": observation,
                        "transitions": transitions,
                    },
                }
            },
        },
        "deployment": None,
        "driver": {
            "type": "fake",
            "options": {
                "identity": "fake-method-v1",
                "actions": [
                    {"kind": "continuous", "arguments": {"values": [0.0] * 7}},
                    {"kind": "continuous", "arguments": {"values": [0.0] * 7}},
                ],
            },
        },
        "output": {"directory": str(tmp_path / "output")},
        "execution": {
            "mode": "robotics_evaluation",
            "run_id": "test-run",
            "concurrency": 1,
            "resume": True,
            "coverage": {"suites": ["suite_a"], "tasks": "all"},
        },
        "scoring": {"type": "robotics_episode"},
        "evaluation_profile": _profile(),
    }


def _input(state: int, *, task_index: int = 0) -> WorkflowInput:
    return WorkflowInput(
        input_id=f"row-{task_index}-{state}",
        problem="perform task",
        task_payload={
            "instruction": "perform task",
            "benchmark": "libero",
            "environment_version": "libero-v1",
            "backend_metadata": {
                "suite": "suite_a",
                "task_index": task_index,
                "task_name": f"task_{task_index}",
                "initial_state_index": state,
            },
        },
    )


def test_profile_digest_is_stable_and_covers_all_semantics(tmp_path: Path) -> None:
    first = parse_run_config(_raw_config(tmp_path)).evaluation_profile
    assert first is not None
    same = parse_run_config(copy.deepcopy(_raw_config(tmp_path))).evaluation_profile
    assert same is not None
    changed_raw = _raw_config(tmp_path)
    changed_raw["evaluation_profile"]["replan_steps"] = 2  # type: ignore[index]
    changed = parse_run_config(changed_raw).evaluation_profile
    assert changed is not None

    assert evaluation_profile_digest(first) == evaluation_profile_digest(same)
    assert evaluation_profile_digest(first) != evaluation_profile_digest(changed)


@pytest.mark.parametrize("owner", ["environment", "deployment", "driver", "runtime"])
def test_profile_owned_fields_fail_preflight_before_resource_construction(
    tmp_path: Path, owner: str
) -> None:
    raw = _raw_config(tmp_path)
    if owner == "environment":
        raw["environment"]["options"]["policy_horizon"] = 10  # type: ignore[index]
        expected = "environment.options.policy_horizon"
    elif owner == "deployment":
        raw["deployment"] = {
            "type": "openpi",
            "options": {"nested": {"settling_steps": 5}},
        }
        expected = "deployment.options.nested.settling_steps"
    elif owner == "driver":
        raw["driver"]["options"]["policy_horizon"] = 10  # type: ignore[index]
        expected = "driver.options.policy_horizon"
    else:
        raw["runtimes"] = {"method": {"type": "fake", "options": {"seed": 99}}}
        expected = "runtimes.method.options.seed"
    config = parse_run_config(raw)

    with pytest.raises(ConfigError, match=expected):
        validate_composition_config(config)


def test_episode_plan_preserves_profile_task_rollout_and_initial_state_order(
    tmp_path: Path,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    plan = build_robotics_episode_plan(
        config,
        [_input(1), _input(0)],
        driver_identity="fake-method-v1",
    )

    assert [episode.rollout_index for episode in plan] == [0, 1]
    assert [episode.initial_state_index for episode in plan] == [0, 1]
    assert [episode.task.task_id for episode in plan] == ["row-0-0", "row-0-1"]


def test_non_contiguous_initial_states_are_rejected(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    with pytest.raises(ValueError, match="contiguous"):
        build_robotics_episode_plan(
            config, [_input(0), _input(2)], driver_identity="fake-method-v1"
        )


def test_initial_states_must_agree_on_task_metadata(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    changed = _input(1)
    payload = dict(changed.task_payload)
    payload["instruction"] = "different instruction"
    changed = WorkflowInput(
        input_id=changed.input_id,
        problem=changed.problem,
        task_payload=payload,
    )
    with pytest.raises(ValueError, match="disagree on Task metadata"):
        build_robotics_episode_plan(config, [_input(0), changed], driver_identity="fake-method-v1")


def test_end_to_end_uses_run_record_resume_and_completeness_report(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))

    report = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    resumed = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    assert report["status"] == "COMPLETE"
    assert report["suites"]["suite_a"]["success_rate"] == 1.0
    assert report["overall"]["success_rate"] == 1.0
    assert resumed["status"] == "COMPLETE"
    results = list((tmp_path / "output" / "episodes").glob("*/result.json"))
    assert len(results) == 2
    assert not list((tmp_path / "output").glob("*manifest*"))
    assert not list((tmp_path / "output").glob("*summary*"))
    assert not list((tmp_path / "output").glob("*.jsonl"))


def test_canonical_cli_dispatches_robotics_evaluation(tmp_path: Path) -> None:
    raw = _raw_config(tmp_path)
    public = tmp_path / "public.jsonl"
    private = tmp_path / "private.jsonl"
    public.write_text(
        "".join(
            json.dumps({"id": f"row-0-{state}", "problem": "perform task"}) + "\n"
            for state in range(2)
        ),
        encoding="utf-8",
    )
    private.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"row-0-{state}",
                    "env_payload": json.dumps(
                        {
                            "benchmark": "libero",
                            "environment_version": "libero-v1",
                            "suite": "suite_a",
                            "task_index": 0,
                            "task_name": "task_0",
                            "initial_state_index": state,
                        }
                    ),
                }
            )
            + "\n"
            for state in range(2)
        ),
        encoding="utf-8",
    )
    raw["dataset"] = {
        "path": str(public),
        "id_key": "id",
        "task_payload_path": str(private),
        "task_payload_key": "env_payload",
        "task_payload_envelope": "robot_task",
    }
    source = tmp_path / "run.yaml"
    source.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    assert run_cli(["--config", str(source), "--quiet"]) == 0
    assert (tmp_path / "output" / "report.json").exists()
