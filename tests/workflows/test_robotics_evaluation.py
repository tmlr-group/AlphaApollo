from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

import alphaapollo.common.generation.vla as vla_module
import alphaapollo.workflows._robotics.backends as robot_backends
import alphaapollo.workflows._robotics.deployment as robot_deployment
import alphaapollo.workflows._robotics.methods as robot_methods
import alphaapollo.workflows._robotics.run as run_module
import alphaapollo.workflows.resources as resources_module
from alphaapollo.common.generation.vla import (
    LIBERO_OPENPI_ADAPTER_IDENTITY,
    ROBOCASA_OPENPI_ADAPTER_IDENTITY,
)
from alphaapollo.reasoning.robotics import DriverDecision, DriverStopReason
from alphaapollo.workflows.config import (
    ConfigError,
    evaluation_profile_digest,
    parse_run_config,
)
from alphaapollo.workflows.data import InputDataError
from alphaapollo.workflows.main import main as run_cli
from alphaapollo.workflows.records import WorkflowInput
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.robotics import build_robotics_episode_plan, run_robotics_evaluation


def _profile() -> dict[str, object]:
    return {
        "profile_id": "test_libero_v1",
        "authority_revision": "authority-1",
        "benchmark": "libero",
        "benchmark_revision": "benchmark-1",
        "rollouts_per_task": 2,
        "numpy_seed": 7,
        "simulator_seed": 11,
        "simulator_seed_scope": "task_environment",
        "camera_height": 256,
        "camera_width": 256,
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
            "scope": "diagnostic",
            "concurrency": 1,
            "resume": True,
            "coverage": {
                "suites": ["suite_a"],
                "tasks": "all",
                "rollouts": "all",
            },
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
                "source_revision": "benchmark-1",
            },
        },
    )


def _rgb_observation(step: int, *, orientation: str | None) -> dict[str, object]:
    fixed_id = f"fixed-frame-{step}"
    wrist_id = f"wrist-frame-{step}"
    backend_metadata: dict[str, object] = {
        "artifact_roles": {
            "fixed_camera": fixed_id,
            "wrist_camera": wrist_id,
        }
    }
    if orientation is not None:
        backend_metadata["environment"] = {"image_orientation": orientation}
    return {
        "state": {"step": step},
        "artifact_refs": [
            {"id": fixed_id, "type": "image/png"},
            {"id": wrist_id, "type": "image/png"},
        ],
        "backend_metadata": backend_metadata,
    }


def _real_libero_config(tmp_path: Path) -> dict[str, object]:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    raw = _raw_config(tmp_path)
    profile = raw["evaluation_profile"]
    assert isinstance(profile, dict)
    profile.update(
        benchmark_revision="8f1084e3132a39270c3a13ebe37270a43ece2a01",
        rollouts_per_task=1,
        prediction_horizon=LIBERO_OPENPI_ADAPTER_IDENTITY.native_action_chunk_size,
        replan_steps=5,
        suites=[
            {
                "name": "libero_spatial",
                "task_count": 2,
                "policy_horizon": 220,
                "formal_score": True,
            }
        ],
    )
    raw["environment"] = {
        "type": "robotics",
        "options": {
            "artifact_root": str(tmp_path / "artifacts"),
            "backend": {"type": "libero", "options": {}},
        },
    }
    raw["deployment"] = {
        "type": "openpi",
        "options": {
            "lifecycle": "managed",
            "host": "127.0.0.1",
            "port": 54321,
            "checkpoint": str(checkpoint),
            "startup_timeout_s": 1,
            "infer_timeout_s": 2,
            "shutdown_timeout_s": 1,
            "expected": {
                "openpi_source_revision": (LIBERO_OPENPI_ADAPTER_IDENTITY.openpi_source_revision),
                "policy_config": LIBERO_OPENPI_ADAPTER_IDENTITY.policy_config,
                "checkpoint_identity": "public-checkpoint-id",
                "model_type": LIBERO_OPENPI_ADAPTER_IDENTITY.model_type,
            },
        },
    }
    raw["driver"] = {"type": "direct", "options": {}}
    execution = raw["execution"]
    assert isinstance(execution, dict)
    execution.update(
        resume=False,
        coverage={
            "suites": ["libero_spatial"],
            "tasks": "all",
            "rollouts": "all",
        },
    )
    return raw


def _real_robocasa_config(tmp_path: Path, prediction_horizon: int) -> dict[str, object]:
    raw = _real_libero_config(tmp_path)
    profile = raw["evaluation_profile"]
    assert isinstance(profile, dict)
    profile.update(
        profile_id="test_robocasa_v1",
        benchmark="robocasa",
        benchmark_revision="b4684e6ee37d377cc392e98302a6b916d588b415",
        settling_steps=0,
        initial_state_selection="task_stream",
        simulator_seed=7,
        simulator_seed_scope="task_environment",
        prediction_horizon=prediction_horizon,
    )
    environment = raw["environment"]
    assert isinstance(environment, dict)
    environment["options"]["backend"] = {
        "type": "robocasa",
        "options": {"environment_version": "robocasa-921c9a5+robosuite-5ce6643"},
    }
    deployment = raw["deployment"]
    assert isinstance(deployment, dict)
    deployment["options"]["lifecycle"] = "external"
    deployment["options"].pop("checkpoint")
    deployment["options"].pop("shutdown_timeout_s")
    deployment["options"]["expected"] = {
        "openpi_source_revision": ROBOCASA_OPENPI_ADAPTER_IDENTITY.openpi_source_revision,
        "policy_config": ROBOCASA_OPENPI_ADAPTER_IDENTITY.policy_config,
        "checkpoint_identity": "robocasa-checkpoint-id",
        "model_type": ROBOCASA_OPENPI_ADAPTER_IDENTITY.model_type,
    }
    return raw


def _real_libero_input(task_index: int) -> WorkflowInput:
    task_name = f"task_{task_index}"
    return WorkflowInput(
        input_id=f"libero-spatial-{task_index}-0",
        problem="perform task",
        task_payload={
            "instruction": "perform task",
            "benchmark": "libero",
            "environment_version": "libero-v1.0.1",
            "backend_metadata": {
                "suite": "libero_spatial",
                "task_order_index": task_index,
                "task_index": task_index,
                "task_name": task_name,
                "problem_folder": "libero_spatial",
                "bddl_file": f"{task_name}.bddl",
                "init_states_file": f"{task_name}.pruned_init",
                "initial_state_index": 0,
                "source_revision": "8f1084e3132a39270c3a13ebe37270a43ece2a01",
            },
        },
    )


def _rewrite_evidence_with_matching_digest(
    evidence_path: Path,
    trace: dict[str, object],
) -> None:
    evidence_path.write_text(json.dumps(trace), encoding="utf-8")
    result_path = evidence_path.with_name("result.json")
    stored = json.loads(result_path.read_text(encoding="utf-8"))
    stored["evaluation"]["evidence_digest"] = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    result_path.write_text(json.dumps(stored), encoding="utf-8")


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


@pytest.mark.parametrize("owner", ["environment", "deployment", "driver"])
def test_profile_owned_fields_fail_preflight_before_resource_construction(
    tmp_path: Path, owner: str
) -> None:
    raw = _raw_config(tmp_path)
    if owner == "environment":
        raw["environment"]["options"]["policy_horizon"] = 10  # type: ignore[index]
        expected = "environment.options.policy_horizon"
    elif owner == "deployment":
        raw["driver"] = {"type": "direct", "options": {}}
        raw["deployment"] = {
            "type": "openpi",
            "options": {"nested": {"settling_steps": 5}},
        }
        expected = "deployment.options.nested.settling_steps"
    elif owner == "driver":
        raw["driver"]["options"]["policy_horizon"] = 10  # type: ignore[index]
        expected = "driver.options.policy_horizon"
    config = parse_run_config(raw)

    with pytest.raises(ConfigError, match=expected):
        validate_composition_config(config)


def test_profile_owned_render_resolution_cannot_be_overridden_by_the_backend(
    tmp_path: Path,
) -> None:
    raw = _raw_config(tmp_path)
    raw["environment"]["options"]["backend"]["options"]["camera_height"] = 128  # type: ignore[index]
    config = parse_run_config(raw)

    with pytest.raises(
        ConfigError,
        match=r"environment\.options\.backend\.options\.camera_height",
    ):
        validate_composition_config(config)


def test_fake_only_evaluation_rejects_an_unenacted_profile_render_resolution(
    tmp_path: Path,
) -> None:
    raw = _raw_config(tmp_path)
    raw["evaluation_profile"]["camera_height"] = 128  # type: ignore[index]
    config = parse_run_config(raw)

    with pytest.raises(ConfigError, match="cannot enact a custom render resolution"):
        validate_composition_config(config)


def test_robocasa_profile_composes_at_its_official_resolution(tmp_path: Path) -> None:
    """The canonical RoboCasa365 profile is composable at the official 256
    resolution (the reference-fork eval's gym wrapper), while the same shape
    at the raw create_env default 128 is refused for robocasa.
    """

    from alphaapollo.workflows.config import _canonical_robot_evaluation_profile

    raw = _raw_config(tmp_path)
    # The reserved-id guard refuses content that differs from the packaged
    # authority, so the test composes the canonical record itself.
    raw["evaluation_profile"] = _canonical_robot_evaluation_profile("robocasa365_v1").to_dict()
    raw["driver"] = {
        "type": "fake",
        "options": {"identity": "fake-method-v1", "stop_reason": "completed"},
    }
    raw["environment"]["options"]["backend"] = {
        "type": "robocasa",
        "options": {"environment_version": "robocasa-921c9a5+robosuite-5ce6643"},
    }
    raw["environment"]["options"]["artifact_root"] = str(tmp_path / "artifacts")
    config = parse_run_config(raw)

    # The fake driver still demands a fake backend; reaching that mismatch
    # proves the camera gate passed for the robocasa profile at 256.
    with pytest.raises(ConfigError, match="fake robotics evaluation requires a fake Backend"):
        validate_composition_config(config)

    # The same profile at the raw create_env resolution is refused: 256 is
    # the official eval resolution for this benchmark. The reserved-id
    # guard demands a distinct profile_id for modified content.
    profile = dict(raw["evaluation_profile"])
    profile["camera_height"] = 128  # type: ignore[index]
    profile["camera_width"] = 128  # type: ignore[index]
    profile["profile_id"] = "robocasa-diagnostic-128"
    raw["evaluation_profile"] = profile
    config = parse_run_config(raw)
    with pytest.raises(ConfigError, match="cannot enact a custom render resolution"):
        validate_composition_config(config)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (
            {"identity": "fake-method-v1", "stop_reason": "not-a-reason"},
            "unsupported driver stop reason",
        ),
        (
            {
                "identity": "fake-method-v1",
                "stop_reason": "completed",
                "usage": {"tokens": -1},
            },
            "non-negative int",
        ),
        (
            {"identity": "fake-method-v1", "actions": "not-a-sequence"},
            "actions must be a sequence",
        ),
    ],
)
def test_invalid_fake_driver_decisions_fail_composition_preflight(
    tmp_path: Path,
    options: dict[str, object],
    match: str,
) -> None:
    raw = _raw_config(tmp_path)
    raw["driver"]["options"] = options  # type: ignore[index]
    config = parse_run_config(raw)

    with pytest.raises(ConfigError, match=match):
        validate_composition_config(config)


@pytest.mark.parametrize("field", ["runtimes", "verifiers"])
def test_robotics_evaluation_rejects_unused_workflow_resources(
    tmp_path: Path,
    field: str,
) -> None:
    raw = _raw_config(tmp_path)
    raw[field] = {"unused": {"type": "fake", "options": {}}}

    expected = "requires runtimes: \\{\\}" if field == "runtimes" else "requires verifiers: \\{\\}"
    with pytest.raises(ConfigError, match=expected):
        parse_run_config(raw)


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


def test_episode_plan_rejects_public_and_private_instruction_mismatch(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    original = _input(0)
    mismatched = WorkflowInput(
        input_id=original.input_id,
        problem="different public instruction",
        task_payload=original.task_payload,
    )

    with pytest.raises(ValueError, match="public problem does not match.*private task"):
        build_robotics_episode_plan(
            config,
            [mismatched, _input(1)],
            driver_identity="fake-method-v1",
        )


def test_non_contiguous_initial_states_are_rejected(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    with pytest.raises(ValueError, match="contiguous"):
        build_robotics_episode_plan(
            config, [_input(0), _input(2)], driver_identity="fake-method-v1"
        )


def test_every_requested_suite_must_have_prepared_tasks(tmp_path: Path) -> None:
    raw = _raw_config(tmp_path)
    raw["evaluation_profile"]["suites"].append(  # type: ignore[index,union-attr]
        {
            "name": "suite_b",
            "task_count": 1,
            "policy_horizon": 2,
            "formal_score": True,
        }
    )
    raw["execution"]["coverage"]["suites"] = ["suite_a", "suite_b"]  # type: ignore[index]
    config = parse_run_config(raw)

    with pytest.raises(ConfigError, match="Suites with no prepared Tasks.*suite_b"):
        build_robotics_episode_plan(
            config,
            [_input(0), _input(1)],
            driver_identity="fake-method-v1",
        )


def test_task_coverage_cannot_select_a_task_outside_the_requested_suites(
    tmp_path: Path,
) -> None:
    raw = _raw_config(tmp_path)
    raw["evaluation_profile"]["suites"].append(  # type: ignore[index,union-attr]
        {
            "name": "suite_b",
            "task_count": 1,
            "policy_horizon": 2,
            "formal_score": True,
        }
    )
    raw["execution"]["coverage"] = {  # type: ignore[index]
        "suites": ["suite_a"],
        "tasks": ["suite_a:0:task_0", "suite_b:0:task_0"],
    }
    config = parse_run_config(raw)
    other = _input(0)
    payload = dict(other.task_payload)
    metadata = dict(payload["backend_metadata"])
    metadata["suite"] = "suite_b"
    payload["backend_metadata"] = metadata
    other = WorkflowInput(
        input_id="suite-b-row-0",
        problem=other.problem,
        task_payload=payload,
    )

    with pytest.raises(ConfigError, match="outside the requested Suites.*suite_b"):
        build_robotics_episode_plan(
            config,
            [_input(0), other],
            driver_identity="fake-method-v1",
        )


def test_initial_states_must_agree_on_task_metadata(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    changed = _input(1)
    payload = dict(changed.task_payload)
    payload["instruction"] = "different instruction"
    changed = WorkflowInput(
        input_id=changed.input_id,
        problem="different instruction",
        task_payload=payload,
    )
    with pytest.raises(ValueError, match="disagree on Task metadata"):
        build_robotics_episode_plan(config, [_input(0), changed], driver_identity="fake-method-v1")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("benchmark", "othersim", "does not match Profile benchmark"),
        ("source_revision", "other-revision", "does not match Profile benchmark_revision"),
    ],
)
def test_prepared_task_identity_must_match_the_profile(
    tmp_path: Path, field: str, value: str, match: str
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    changed = _input(0)
    payload = dict(changed.task_payload)
    if field == "benchmark":
        payload[field] = value
    else:
        metadata = dict(payload["backend_metadata"])
        metadata[field] = value
        payload["backend_metadata"] = metadata
    changed = WorkflowInput(
        input_id=changed.input_id,
        problem=changed.problem,
        task_payload=payload,
    )

    with pytest.raises(ValueError, match=match):
        build_robotics_episode_plan(
            config,
            [changed, _input(1)],
            driver_identity="fake-method-v1",
        )


@pytest.mark.parametrize(
    ("invalid_field", "match"),
    [
        ("max_episode_steps", r"Profile-owned field.*max_episode_steps"),
        ("prediction_horizon", r"Profile-owned field.*prediction_horizon"),
        ("missing:bddl_file", r"LIBERO task metadata is missing.*bddl_file"),
    ],
)
def test_every_prepared_libero_row_fails_before_runtime_resources_are_constructed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_field: str,
    match: str,
) -> None:
    config = parse_run_config(_real_libero_config(tmp_path))
    invalid = _real_libero_input(1)
    payload = dict(invalid.task_payload)
    metadata = dict(payload["backend_metadata"])
    if invalid_field.startswith("missing:"):
        del metadata[invalid_field.removeprefix("missing:")]
    else:
        metadata[invalid_field] = 10
    payload["backend_metadata"] = metadata
    invalid = WorkflowInput(
        input_id=invalid.input_id,
        problem=invalid.problem,
        task_payload=payload,
    )

    constructions: list[str] = []

    def forbidden_constructor(name: str):
        def construct(*_args: object, **_kwargs: object) -> object:
            constructions.append(name)
            raise AssertionError(f"{name} was constructed before prepared-row preflight")

        return construct

    monkeypatch.setattr(
        robot_deployment,
        "_start_managed_openpi",
        forbidden_constructor("managed OpenPI process"),
    )
    monkeypatch.setattr(
        vla_module,
        "OpenPIClientPolicy",
        forbidden_constructor("OpenPI policy"),
    )
    monkeypatch.setattr(
        robot_backends,
        "_libero_robot_backend",
        forbidden_constructor("LIBERO backend"),
    )

    with pytest.raises(InputDataError, match=match):
        run_robotics_evaluation(
            config,
            inputs=[_real_libero_input(0), invalid],
        )

    assert constructions == []


def test_end_to_end_uses_run_record_resume_and_completeness_report(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))

    report = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    resumed = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    assert report["status"] == "DIAGNOSTIC_COMPLETE"
    assert report["suites"]["suite_a"]["success_rate"] == 1.0
    assert report["overall"]["status"] == "NOT_APPLICABLE"
    assert "success_rate" not in report["overall"]
    assert resumed["status"] == "DIAGNOSTIC_COMPLETE"
    results = list((tmp_path / "output" / "episodes").glob("*/result.json"))
    assert len(results) == 2
    evidence = list((tmp_path / "output" / "episodes").glob("*/episode.json"))
    assert len(evidence) == 2
    trace = json.loads(evidence[0].read_text(encoding="utf-8"))
    assert trace["reset"] is not None
    assert trace["actions"]
    assert trace["action_attempts"]
    assert trace["driver_attempts"]
    assert trace["driver_attempts"][0]["error"] is None
    request = trace["driver_attempts"][0]["request"]
    assert set(request) == {
        "episode_id",
        "instruction",
        "suite",
        "task_index",
        "rollout_index",
        "initial_state_index",
        "observation",
        "prediction_horizon",
        "remaining_policy_steps",
        "call_index",
    }
    assert set(request["observation"]) == {"rgb_views", "proprioception"}
    assert "task" not in request
    assert "state" not in request["observation"]
    assert "backend_metadata" not in request["observation"]
    assert "timestamp" not in request["observation"]
    stored = json.loads(results[0].read_text(encoding="utf-8"))
    assert stored["trajectory_location"] in {str(path.resolve()) for path in evidence}
    assert len(stored["evaluation"]["evidence_digest"]) == 64
    assert trace["evaluator_identity"] == stored["evaluator_identity"]
    assert report["provenance"]["code_sha"] == stored["evaluator_identity"]
    manifest = json.loads((tmp_path / "output" / "run_manifest.json").read_text())
    assert manifest["method_identity"] == report["provenance"]["driver_identity"]
    assert (
        report["provenance"]["run_manifest_digest"] == stored["evaluation"]["run_manifest_digest"]
    )
    assert not list((tmp_path / "output").glob("*summary*"))
    assert not list((tmp_path / "output").glob("*.jsonl"))


@pytest.mark.parametrize(
    ("orientation", "expected_orientation"),
    [(None, None), ("raw", "raw")],
)
def test_driver_request_evidence_records_each_rgb_view_orientation(
    tmp_path: Path,
    orientation: str | None,
    expected_orientation: str | None,
) -> None:
    raw = _raw_config(tmp_path)
    backend_options = raw["environment"]["options"]["backend"]["options"]  # type: ignore[index]
    backend_options["transitions"][0]["observation"] = _rgb_observation(  # type: ignore[index]
        1,
        orientation=orientation,
    )
    config = parse_run_config(raw)

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    trace = json.loads(evidence_path.read_text(encoding="utf-8"))
    views = trace["driver_attempts"][0]["request"]["observation"]["rgb_views"]
    assert views == [
        {
            "name": "fixed_camera",
            "role": "fixed_camera",
            "orientation": expected_orientation,
            "image_handle": {
                "artifact_id": "fixed-frame-1",
                "media_type": "image/png",
            },
        },
        {
            "name": "wrist_camera",
            "role": "wrist_camera",
            "orientation": expected_orientation,
            "image_handle": {
                "artifact_id": "wrist-frame-1",
                "media_type": "image/png",
            },
        },
    ]


def test_task_environment_reuses_one_resource_for_task_rollouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructions = 0
    original = run_module.compose_robotics_evaluation_resources

    @contextmanager
    def counting_composer(config: object, **kwargs: object):
        nonlocal constructions
        constructions += 1
        with original(config, **kwargs) as resources:
            yield resources

    monkeypatch.setattr(run_module, "compose_robotics_evaluation_resources", counting_composer)
    config = parse_run_config(_raw_config(tmp_path))

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    # Both prepared rows are rollouts of one Task.  A task-environment seed
    # scope requires one Backend lifetime across those rollouts.
    assert constructions == 1


def test_driver_failure_is_persisted_as_an_attempt_and_counted_as_a_round(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_decision(_driver: object, _request: object) -> object:
        raise ValueError("provider decode failed")

    monkeypatch.setattr(robot_methods._FakeEvaluationMethod, "decide", fail_decision)
    config = parse_run_config(_raw_config(tmp_path))

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    def fail_if_not_resumed(_driver: object, _request: object) -> object:
        raise RuntimeError("resume unexpectedly executed the Driver")

    monkeypatch.setattr(
        robot_methods._FakeEvaluationMethod,
        "decide",
        fail_if_not_resumed,
    )
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    trace = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert trace["episode_evidence_schema_version"] == 5
    assert "driver_calls" not in trace
    assert len(trace["driver_attempts"]) == 1
    attempt = trace["driver_attempts"][0]
    assert attempt["request"]["call_index"] == 0
    assert attempt["decision"] is None
    assert attempt["executed_actions"] == 0
    assert attempt["discarded_actions"] is None
    assert attempt["error"] == "ValueError: provider decode failed"
    result_path = evidence_path.with_name("result.json")
    stored = json.loads(result_path.read_text(encoding="utf-8"))
    assert stored["rounds"] == 1


def test_unrecoverable_driver_stop_remains_eligible_for_invalid_episode_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def alternate_unrecoverable_and_completed(
        _driver: object,
        _request: object,
    ) -> DriverDecision:
        nonlocal calls
        calls += 1
        reason = DriverStopReason.UNRECOVERABLE if calls % 2 == 1 else DriverStopReason.COMPLETED
        return DriverDecision(stop_reason=reason)

    monkeypatch.setattr(
        robot_methods._FakeEvaluationMethod,
        "decide",
        alternate_unrecoverable_and_completed,
    )
    raw = _raw_config(tmp_path)
    raw["evaluation_profile"]["invalid_episode_retries"] = 1  # type: ignore[index]
    config = parse_run_config(raw)

    report = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    assert calls == 4
    assert report["status"] == "DIAGNOSTIC_COMPLETE"
    assert report["suites"]["suite_a"]["invalid_episodes"] == 0
    assert report["suites"]["suite_a"]["success_rate"] == 0.0


def test_resume_identity_covers_resource_config_and_the_full_prepared_task(
    tmp_path: Path,
) -> None:
    first = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(first, inputs=[_input(0), _input(1)])

    changed_raw = _raw_config(tmp_path)
    changed_raw["environment"]["options"]["backend"]["options"]["transitions"] = [  # type: ignore[index]
        {
            "observation": {"state": {"step": step}},
            "steps_used": step,
            "terminated": False,
            "truncated": False,
            "success": None,
        }
        for step in range(1, 4)
    ]
    changed_resources = parse_run_config(changed_raw)
    failed = run_robotics_evaluation(
        changed_resources,
        inputs=[_input(0), _input(1)],
        workdir=tmp_path / "changed-resource",
    )

    assert failed["suites"]["suite_a"]["success_rate"] == 0.0
    first_manifest = json.loads((tmp_path / "output" / "run_manifest.json").read_text())
    resource_manifest = json.loads(
        (tmp_path / "changed-resource" / "run_manifest.json").read_text()
    )
    assert first_manifest["method_identity"] != resource_manifest["method_identity"]

    changed_inputs: list[WorkflowInput] = []
    for state in range(2):
        original = _input(state)
        payload = dict(original.task_payload)
        payload["instruction"] = "perform the changed task"
        changed_inputs.append(
            WorkflowInput(
                input_id=original.input_id,
                problem="perform the changed task",
                task_payload=payload,
            )
        )
    run_robotics_evaluation(
        first,
        inputs=changed_inputs,
        workdir=tmp_path / "changed-input",
    )
    input_manifest = json.loads((tmp_path / "changed-input" / "run_manifest.json").read_text())
    assert first_manifest["method_identity"] != input_manifest["method_identity"]


def test_resume_refuses_a_result_whose_episode_evidence_was_modified(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    evidence_path.write_text('{"tampered": true}', encoding="utf-8")

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert restored["episode_evidence_schema_version"] == 5


def test_resume_reads_only_the_cache_key_derived_episode_evidence(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    result_path = next((tmp_path / "output" / "episodes").glob("*/result.json"))
    evidence_path = result_path.with_name("episode.json")
    redirected_evidence = tmp_path / "redirected-episode.json"
    redirected_evidence.write_bytes(evidence_path.read_bytes())
    tampered = json.loads(result_path.read_text(encoding="utf-8"))
    tampered["trajectory_location"] = str(redirected_evidence.resolve())
    result_path.write_text(json.dumps(tampered), encoding="utf-8")

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(result_path.read_text(encoding="utf-8"))
    assert restored["trajectory_location"] == str(evidence_path.resolve())


def test_resume_refuses_orientation_only_v4_episode_evidence(tmp_path: Path) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    trace = json.loads(evidence_path.read_text(encoding="utf-8"))
    trace["episode_evidence_schema_version"] = 4
    _rewrite_evidence_with_matching_digest(evidence_path, trace)

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert restored["episode_evidence_schema_version"] == 5


def test_resume_refuses_tampered_public_driver_request_with_matching_digest(
    tmp_path: Path,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    trace = json.loads(evidence_path.read_text(encoding="utf-8"))
    request = trace["driver_attempts"][0]["request"]
    original_instruction = request["instruction"]
    trace["episode"]["task"]["instruction"] = "tampered public instruction"
    request["instruction"] = "tampered public instruction"
    _rewrite_evidence_with_matching_digest(evidence_path, trace)

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert restored["episode"]["task"]["instruction"] == original_instruction
    assert restored["driver_attempts"][0]["request"]["instruction"] == original_instruction


def test_resume_reprojects_private_observation_before_accepting_driver_evidence(
    tmp_path: Path,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    trace = json.loads(evidence_path.read_text(encoding="utf-8"))
    request = trace["driver_attempts"][0]["request"]
    assert request["observation"]["proprioception"] is None
    request["observation"]["proprioception"] = {
        "joint_positions_rad": [999.0],
        "end_effector_frame": "world",
    }
    _rewrite_evidence_with_matching_digest(evidence_path, trace)

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert restored["driver_attempts"][0]["request"]["observation"] == {
        "rgb_views": [],
        "proprioception": None,
    }


def test_resume_reprojects_private_rgb_orientation_with_matching_digest(
    tmp_path: Path,
) -> None:
    raw = _raw_config(tmp_path)
    backend_options = raw["environment"]["options"]["backend"]["options"]  # type: ignore[index]
    backend_options["transitions"][0]["observation"] = _rgb_observation(  # type: ignore[index]
        1,
        orientation="raw",
    )
    config = parse_run_config(raw)
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    trace = json.loads(evidence_path.read_text(encoding="utf-8"))
    request_view = trace["driver_attempts"][0]["request"]["observation"]["rgb_views"][0]
    assert request_view["orientation"] == "raw"
    for key in ("actions", "action_attempts"):
        private_metadata = trace[key][0]["transition"]["observation"]["backend_metadata"]
        assert private_metadata["environment"]["image_orientation"] == "raw"
        private_metadata["environment"]["image_orientation"] = "upright"
    _rewrite_evidence_with_matching_digest(evidence_path, trace)

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(evidence_path.read_text(encoding="utf-8"))
    restored_view = restored["driver_attempts"][0]["request"]["observation"]["rgb_views"][0]
    restored_private = restored["actions"][0]["transition"]["observation"]["backend_metadata"]
    assert restored_view["orientation"] == "raw"
    assert restored_private["environment"]["image_orientation"] == "raw"


@pytest.mark.parametrize(
    ("stop_reason", "terminal_reason"),
    [
        (DriverStopReason.UNRECOVERABLE, "driver_stop:unrecoverable"),
        (
            DriverStopReason.METHOD_BUDGET_EXHAUSTED,
            "driver_stop:method_budget_exhausted",
        ),
    ],
)
def test_resume_rejects_a_driver_stop_that_contradicts_its_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop_reason: DriverStopReason,
    terminal_reason: str,
) -> None:
    calls = 0

    def stop_driver(_driver: object, _request: object) -> DriverDecision:
        nonlocal calls
        calls += 1
        return DriverDecision(stop_reason=stop_reason)

    monkeypatch.setattr(robot_methods._FakeEvaluationMethod, "decide", stop_driver)
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    trace = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert trace["result"]["terminal_reason"] == terminal_reason
    trace["driver_attempts"][0]["decision"]["stop_reason"] = "completed"
    _rewrite_evidence_with_matching_digest(evidence_path, trace)

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert calls == 3
    assert restored["driver_attempts"][0]["decision"]["stop_reason"] == stop_reason.value


def test_resume_rejects_a_stop_inserted_into_driver_exception_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fail_driver(_driver: object, _request: object) -> DriverDecision:
        nonlocal calls
        calls += 1
        raise ValueError("provider decode failed")

    monkeypatch.setattr(robot_methods._FakeEvaluationMethod, "decide", fail_driver)
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    evidence_path = next((tmp_path / "output" / "episodes").glob("*/episode.json"))
    trace = json.loads(evidence_path.read_text(encoding="utf-8"))
    attempt = trace["driver_attempts"][0]
    assert attempt["decision"] is None
    attempt["decision"] = {
        "actions": [],
        "stop_reason": "unrecoverable",
        "usage": {},
    }
    attempt["discarded_actions"] = 0
    _rewrite_evidence_with_matching_digest(evidence_path, trace)

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert calls == 3
    assert restored["driver_attempts"][0]["decision"] is None


def test_resume_refuses_a_result_that_contradicts_its_episode_evidence(
    tmp_path: Path,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    result_path = next((tmp_path / "output" / "episodes").glob("*/result.json"))
    tampered = json.loads(result_path.read_text(encoding="utf-8"))
    assert tampered["correct"] is True
    assert tampered["verdict"] == "success"
    tampered["correct"] = False
    tampered["verdict"] = "failure"
    result_path.write_text(json.dumps(tampered), encoding="utf-8")

    report = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(result_path.read_text(encoding="utf-8"))
    assert restored["correct"] is True
    assert restored["verdict"] == "success"
    assert report["suites"]["suite_a"]["success_rate"] == 1.0


@pytest.mark.parametrize(
    "field",
    [
        "problem_index",
        "suite_task_count",
        "rollouts_per_task",
        "formal_suites",
    ],
)
def test_resume_refuses_tampered_plan_and_completeness_declarations(
    tmp_path: Path,
    field: str,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    result_path = next((tmp_path / "output" / "episodes").glob("*/result.json"))
    tampered = json.loads(result_path.read_text(encoding="utf-8"))
    container = tampered if field == "problem_index" else tampered["evaluation"]
    original = copy.deepcopy(container[field])
    container[field] = ["suite_a"] if field == "formal_suites" else original + 100
    result_path.write_text(json.dumps(tampered), encoding="utf-8")

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(result_path.read_text(encoding="utf-8"))
    container = restored if field == "problem_index" else restored["evaluation"]
    assert container[field] == original


def test_resume_refuses_a_robotics_result_without_evaluation_evidence(
    tmp_path: Path,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    result_path = next((tmp_path / "output" / "episodes").glob("*/result.json"))
    tampered = json.loads(result_path.read_text(encoding="utf-8"))
    del tampered["evaluation"]
    result_path.write_text(json.dumps(tampered), encoding="utf-8")

    run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    restored = json.loads(result_path.read_text(encoding="utf-8"))
    assert restored["evaluation"]["validity"] == "VALID"


def test_resume_is_scoped_to_the_evaluator_code_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    revision = "a" * 40
    source_digests = iter(("1" * 64, "2" * 64))
    monkeypatch.setattr(run_module, "_robotics_source_digest", lambda: next(source_digests))

    def clean_git(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        output = revision if command[1:3] == ["rev-parse", "HEAD"] else ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(run_module.subprocess, "run", clean_git)
    first = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    second = run_robotics_evaluation(
        config,
        inputs=[_input(0), _input(1)],
        workdir=tmp_path / "second-output",
    )

    first_identity = f"git:{revision}:clean:source:{'1' * 64}"
    second_identity = f"git:{revision}:clean:source:{'2' * 64}"
    results = list((tmp_path / "output" / "episodes").glob("*/result.json")) + list(
        (tmp_path / "second-output" / "episodes").glob("*/result.json")
    )
    assert len(results) == 4
    assert first["provenance"]["code_sha"] == first_identity
    assert second["provenance"]["code_sha"] == second_identity
    assert {json.loads(path.read_text())["evaluator_identity"] for path in results} == {
        first_identity,
        second_identity,
    }


def test_evaluator_identity_marks_a_dirty_worktree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = "b" * 40
    source_digest = "c" * 64
    monkeypatch.setattr(run_module, "_robotics_source_digest", lambda: source_digest)

    def dirty_git(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        output = revision if command[1:3] == ["rev-parse", "HEAD"] else " M alphaapollo/x.py\n"
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(run_module.subprocess, "run", dirty_git)

    assert run_module._robotics_evaluator_identity() == (
        f"git:{revision}:dirty:source:{source_digest}"
    )


def test_unknown_evaluator_code_identity_disables_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    monkeypatch.setattr(run_module, "_robotics_source_digest", lambda: None)

    first = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])
    second = run_robotics_evaluation(
        config,
        inputs=[_input(0), _input(1)],
        workdir=tmp_path / "second-output",
    )

    results = list((tmp_path / "output" / "episodes").glob("*/result.json")) + list(
        (tmp_path / "second-output" / "episodes").glob("*/result.json")
    )
    assert len(results) == 4
    assert first["provenance"]["code_sha"].startswith("unavailable:")
    assert second["provenance"]["code_sha"].startswith("unavailable:")
    assert len({json.loads(path.read_text())["evaluator_identity"] for path in results}) == 2


def test_report_uses_the_code_identity_captured_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = parse_run_config(_raw_config(tmp_path))
    observed: list[str] = []

    def changing_identity() -> str:
        value = f"code-{len(observed)}"
        observed.append(value)
        return value

    monkeypatch.setattr(run_module, "_robotics_evaluator_identity", changing_identity)

    report = run_robotics_evaluation(config, inputs=[_input(0), _input(1)])

    assert observed == ["code-0"]
    assert report["provenance"]["code_sha"] == "code-0"


def _write_cli_config(tmp_path: Path, raw: dict[str, object]) -> Path:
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
                            "source_revision": "benchmark-1",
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
    return source


def test_canonical_cli_dispatches_robotics_evaluation(tmp_path: Path) -> None:
    source = _write_cli_config(tmp_path, _raw_config(tmp_path))

    assert run_cli(["--config", str(source), "--quiet"]) == 0
    assert (tmp_path / "output" / "report.json").exists()


def test_canonical_cli_returns_nonzero_when_every_robot_episode_is_invalid(
    tmp_path: Path,
) -> None:
    raw = _raw_config(tmp_path)
    raw["driver"]["options"]["actions"] = [  # type: ignore[index]
        {"kind": "continuous", "arguments": {"values": [0.0] * 7}}
    ]
    source = _write_cli_config(tmp_path, raw)

    assert run_cli(["--config", str(source), "--quiet"]) == 1
    report = json.loads((tmp_path / "output" / "report.json").read_text(encoding="utf-8"))
    assert report["suites"]["suite_a"]["invalid_episodes"] == 2


def test_openpi_adapter_selection_is_benchmark_keyed() -> None:
    from alphaapollo.common.generation.vla import (
        LiberoOpenPIAdapter,
        RoboCasaOpenPIAdapter,
    )

    identity, cls = robot_deployment._openpi_adapter_for_benchmark("robocasa")
    assert identity is ROBOCASA_OPENPI_ADAPTER_IDENTITY
    assert cls is RoboCasaOpenPIAdapter
    for benchmark in ("libero", "liberopro"):
        libero_identity, libero_cls = robot_deployment._openpi_adapter_for_benchmark(benchmark)
        assert libero_identity is LIBERO_OPENPI_ADAPTER_IDENTITY
        assert libero_cls is LiberoOpenPIAdapter
    with pytest.raises(ConfigError, match="no pinned OpenPI adapter for benchmark 'aloha'"):
        robot_deployment._openpi_adapter_for_benchmark("aloha")


def test_robocasa_real_driver_chunk_gate_accepts_50_and_refuses_49(
    tmp_path: Path,
) -> None:
    """The per-benchmark chunk gate must check the RoboCasa adapter's native
    chunk (50), not LIBERO's 10 — a robocasa profile at 50 passes validation
    and 49 is refused with the robocasa number in the message.
    """

    (tmp_path / "ok").mkdir()
    (tmp_path / "bad").mkdir()
    ok = parse_run_config(_real_robocasa_config(tmp_path / "ok", prediction_horizon=50))
    validate_composition_config(ok)

    bad = parse_run_config(_real_robocasa_config(tmp_path / "bad", prediction_horizon=49))
    with pytest.raises(ConfigError, match="'robocasa'.*chunk size 50"):
        validate_composition_config(bad)


def test_canonical_robocasa_profile_pins_the_official_chunk_and_replan() -> None:
    """The packaged yaml is the scored-path contract. The fake-driver
    compose tests return before the chunk gate compares anything, so the
    canonical 50/5 must be pinned directly (a silent yaml edit would
    otherwise pass every offline test).
    """

    from alphaapollo.workflows.config import _canonical_robot_evaluation_profile

    profile = _canonical_robot_evaluation_profile("robocasa365_v1")
    assert profile.benchmark == "robocasa"
    assert profile.prediction_horizon == 50
    assert profile.replan_steps == 5
    assert profile.simulator_seed == 7
    assert profile.simulator_seed_scope == "task_environment"
    assert profile.initial_state_selection == "task_stream"
    assert profile.settling_steps == 0


def test_robocasa_managed_deployment_is_rejected_before_resource_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _real_robocasa_config(tmp_path, prediction_horizon=50)
    raw["deployment"]["options"].update(
        lifecycle="managed",
        checkpoint=str(tmp_path / "checkpoint"),
        shutdown_timeout_s=1,
    )
    config = parse_run_config(raw)

    def unexpected_start(*args, **kwargs):
        pytest.fail("unsupported managed deployment must fail before starting resources")

    monkeypatch.setattr(robot_deployment, "_start_managed_openpi", unexpected_start)
    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", unexpected_start)
    for build in (
        validate_composition_config,
        resources_module.compose_robotics_evaluation_resources,
    ):
        with pytest.raises(ConfigError, match="managed OpenPI.*LIBERO.*lifecycle='external'"):
            build(config)


def test_compose_wires_the_robocasa_client_revision_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #434 review deadlock: the shared client accepted only the LIBERO
    fork pin, so every robocasa composition died at policy construction,
    before its adapter was ever reachable — and every compose test passed
    because the policy class was monkeypatched away. This test replays the
    real pre-network gate on the exact wiring compose performs (the shared
    healthy-policy fake delegates to it): the client must be offered, and
    accept, the selected adapter's fork revision.
    """

    from alphaapollo.common.generation.vla.openpi import _validate_expected_identity
    from alphaapollo.workflows.resources import compose_robotics_evaluation_resources
    from tests.workflows.test_robotics_resources import _install_healthy_policy

    raw = _real_robocasa_config(tmp_path, prediction_horizon=50)
    policies = _install_healthy_policy(monkeypatch)
    resources = compose_robotics_evaluation_resources(parse_run_config(raw))
    resources.close()

    assert [policy.accepted_source_revisions for policy in policies] == [
        (ROBOCASA_OPENPI_ADAPTER_IDENTITY.openpi_source_revision,)
    ]

    # The gate this test exists for: without the call site passing the
    # adapter's pin, the client's LIBERO-only default must refuse the
    # robocasa identity — that refusal is what the original bug bypassed
    # only because tests never reached the real validator.
    robocasa_expected = {
        "openpi_source_revision": ROBOCASA_OPENPI_ADAPTER_IDENTITY.openpi_source_revision,
        "policy_config": ROBOCASA_OPENPI_ADAPTER_IDENTITY.policy_config,
        "checkpoint_identity": "robocasa-checkpoint-id",
    }
    with pytest.raises(ValueError, match="accepted OpenPI revisions"):
        _validate_expected_identity(robocasa_expected)
    _validate_expected_identity(
        robocasa_expected,
        accepted_source_revisions=(ROBOCASA_OPENPI_ADAPTER_IDENTITY.openpi_source_revision,),
    )


def _harness(tmp_path: Path) -> dict[str, object]:
    raw = _real_libero_config(tmp_path)
    raw["environment"]["options"]["backend"] = {"type": "harness", "options": {}}
    raw["evaluation_profile"]["simulator_seed_scope"] = "episode"
    return raw


def test_harness_diagnostic_configuration(tmp_path: Path) -> None:
    validate_composition_config(parse_run_config(_harness(tmp_path)))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("scope", "formal", "diagnostic scope"),
    ],
)
def test_harness_rejects_unimplemented_conditions(tmp_path, field, value, message):
    raw = _harness(tmp_path)
    owner = raw["execution"] if field == "scope" else raw["evaluation_profile"]
    owner[field] = value
    with pytest.raises(ConfigError, match=message):
        validate_composition_config(parse_run_config(raw))


def test_harness_retains_depth_and_task_environment_seed_options(tmp_path):
    raw = _harness(tmp_path)
    raw["environment"]["options"]["backend"]["options"]["enable_depth"] = True
    raw["evaluation_profile"]["simulator_seed_scope"] = "task_environment"
    validate_composition_config(parse_run_config(raw))


def test_harness_factory_and_identity(tmp_path, monkeypatch):
    from alphaapollo.common.execution.robotics.backends import libero as harness
    from tests.workflows.test_robotics_resources import _install_healthy_policy

    raw = _harness(tmp_path)
    raw["deployment"]["options"]["lifecycle"] = "external"
    raw["deployment"]["options"].pop("checkpoint")
    raw["deployment"]["options"].pop("shutdown_timeout_s")
    _install_healthy_policy(monkeypatch)
    instances = []

    class Backend:
        def __init__(self, *, artifact_store, **options):
            assert options["seed_scope"] == "episode"
            assert options["gripper_rule"] == "sign"
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(harness, "LiberoBackend", Backend)
    with resources_module.compose_robotics_evaluation_resources(parse_run_config(raw)) as resources:
        from alphaapollo.common.execution.robotics.backends.harness import REVISION

        assert resources.backend_identity["harness_revision"] == REVISION
        assert resources.backend_identity["gripper_rule"] == "negative_open_nonnegative_close"
        assert resources.backend_identity["simulator_seed_scope"] == "episode"
        assert resources.backend_identity["diagnostic_only"] is True
        assert resources.activate_backend() is instances[0]
    assert instances[0].closed


def test_robotics_run_writes_canonical_plan_for_merge(tmp_path):
    from alphaapollo.workflows._robotics.merge import run

    config = parse_run_config(_raw_config(tmp_path))
    output = tmp_path / "output"
    run_robotics_evaluation(config, inputs=[_input(0), _input(1)], workdir=output)
    plan = json.loads((output / "plan.json").read_text())
    assert len(plan["episodes"]) == 2
    assert plan["evaluator_identity"]
    run(
        plan=output / "plan.json",
        evidence=list(output.glob("episodes/*/episode.json")),
        output=tmp_path / "index.json",
    )
    index = json.loads((tmp_path / "index.json").read_text())
    assert index["complete"] is True
    assert len(index["episodes"]) == 2


def test_diagnostic_selection_preserves_parent_plan_and_global_indices(tmp_path):
    raw = _raw_config(tmp_path)
    raw["execution"]["resume"] = False
    config = parse_run_config(raw)
    inputs = [_input(0), _input(1)]
    provisional = build_robotics_episode_plan(
        config, inputs, driver_identity="pending-run-manifest"
    )
    run_module._run_robotics_evaluation_replica(
        config, inputs=inputs, workdir=tmp_path / "worker", selection=[provisional[1].episode_id]
    )
    plan = json.loads((tmp_path / "worker" / "plan.json").read_text())
    assert len(plan["episodes"]) == 2
    records = list((tmp_path / "worker").glob("episodes/*/result.json"))
    assert len(records) == 1
    stored = json.loads(records[0].read_text())
    assert stored["problem_index"] == 1
    assert stored["problem_id"] == provisional[1].episode_id


@pytest.mark.parametrize("selection", [["unknown"], [], "all", ["x", "x"]])
def test_invalid_selection_fails_before_resource_construction(tmp_path, monkeypatch, selection):
    raw = _raw_config(tmp_path)
    raw["execution"]["resume"] = False

    def unexpected(*args, **kwargs):
        pytest.fail("invalid assignment must fail before opening resources")

    monkeypatch.setattr(run_module, "compose_robotics_evaluation_resources", unexpected)
    with pytest.raises(ConfigError, match="episode selection"):
        run_module._run_robotics_evaluation_replica(
            parse_run_config(raw), inputs=[_input(0), _input(1)], selection=selection
        )


def test_harness_requires_prepared_dataset_before_model_start(tmp_path, monkeypatch):
    raw = _harness(tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("missing prepared dataset must fail before model startup")

    monkeypatch.setattr(run_module, "compose_robotics_evaluation_resources", unexpected)
    with pytest.raises(InputDataError, match="dataset.task_payload_path"):
        run_robotics_evaluation(
            parse_run_config(raw), inputs=[_real_libero_input(0), _real_libero_input(1)]
        )


@pytest.mark.parametrize("benchmark", ["libero", "liberopro", "robocasa"])
@pytest.mark.parametrize("invalid", [False, True])
def test_remote_plans_validate_benchmark_tasks(tmp_path, benchmark, invalid):
    """Transport must preserve native task validation before any service starts."""
    raw = (
        _real_robocasa_config(tmp_path, prediction_horizon=50)
        if benchmark == "robocasa"
        else _real_libero_config(tmp_path)
    )
    raw["environment"]["options"]["backend"] = {
        "type": "remote",
        "options": {"endpoint": "http://127.0.0.1:8080", "version": 2},
    }
    profile = raw["evaluation_profile"]
    profile["benchmark"] = benchmark
    item = _real_libero_input(0)
    payload = dict(item.task_payload)
    payload["benchmark"] = benchmark
    metadata = payload["backend_metadata"] = dict(payload["backend_metadata"])
    if benchmark == "robocasa":
        suite = "atomic_seen"
        metadata.clear()
        robosuite = "5ce6643f3092639d08f7b0f90ed1c6a84f50552c"
        metadata.update(
            suite=suite,
            task_index=0,
            task_name="CoffeeSetupMug",
            task_order_index=0,
            source_revision=profile["benchmark_revision"],
            robosuite_revision=robosuite,
            protocol="openpi",
            action_format="robocasa365_12d",
            split="pretrain",
            max_episode_steps=200,
        )
        payload["environment_version"] = (
            f"robocasa-{profile['benchmark_revision']}+robosuite-{robosuite}"
        )
        if invalid:
            metadata.pop("action_format")
        error = "RoboCasa requires action_format"
    else:
        suite = "libero_spatial" if benchmark == "libero" else "libero_spatial_object"
        metadata["suite"] = metadata["problem_folder"] = suite
        if benchmark == "liberopro":
            revision = "13613f0cc90e3869b157d34f7a88e7d6041cd423"
            profile["benchmark_revision"] = metadata["source_revision"] = revision
            metadata.update(
                asset_manifest_id="constructed-test-manifest",
                asset_bddl_path="bddl/task_0.bddl",
                asset_init_states_path="init_states/task_0.pruned_init",
                asset_bddl_sha256="a" * 64,
                asset_init_states_sha256="b" * 64,
            )
        if invalid:
            metadata.pop("bddl_file")
        error = "LIBERO task metadata is missing.*bddl_file"
    profile["suites"][0]["name"] = suite
    raw["execution"]["coverage"]["suites"] = [suite]
    config = parse_run_config(raw)
    validate_composition_config(config)
    inputs = [WorkflowInput(input_id=item.input_id, problem=item.problem, task_payload=payload)]
    if invalid:
        with pytest.raises(InputDataError, match=error):
            build_robotics_episode_plan(config, inputs, driver_identity="direct")
    else:
        plan = build_robotics_episode_plan(config, inputs, driver_identity="direct")
        assert len(plan) == 1
        assert plan[0].task.benchmark == benchmark


@pytest.mark.parametrize("benchmark", ["liberopro", "robocasa"])
@pytest.mark.parametrize("unsupported", ["formal", "version"])
def test_remote_migration_keeps_protocol_and_scope_guards(tmp_path, benchmark, unsupported):
    raw = (
        _real_robocasa_config(tmp_path, prediction_horizon=50)
        if benchmark == "robocasa"
        else _real_libero_config(tmp_path)
    )
    raw["evaluation_profile"]["benchmark"] = benchmark
    raw["environment"]["options"]["backend"] = {
        "type": "remote",
        "options": {
            "endpoint": "http://127.0.0.1:8080",
            "version": 1 if unsupported == "version" else 2,
        },
    }
    if unsupported == "formal":
        raw["execution"]["scope"] = "formal"
    with pytest.raises(ConfigError, match="version=2|diagnostic scope"):
        validate_composition_config(parse_run_config(raw))
