"""Persisted run and episode evidence, including official task-stream projection."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics import RobotAction, RobotTask
from alphaapollo.common.execution.tools.robotics.vla import VLAResult
from alphaapollo.reasoning.robotics import manifests as manifests_module
from alphaapollo.reasoning.robotics.controller import (
    DriverDecision,
    EpisodeFailureStage,
    EpisodeResult,
    EpisodeSpec,
    EpisodeValidity,
    run_robot_episode,
)
from alphaapollo.reasoning.robotics.manifests import (
    EvaluationEvidence,
    RoboticsRunManifest,
    build_episode_evidence_payload,
    project_episode_evidence,
    project_episode_result,
    robot_episode_fingerprint,
    validate_episode_projection,
)
from alphaapollo.reasoning.robotics.methods.direct import DirectEvaluationMethod
from tests.common.execution.robotics.test_robocasa_harness import (
    action,
    task,
)
from tests.common.execution.robotics.test_robocasa_harness import (
    backend as backend,
)


def _manifest(**changes: object) -> RoboticsRunManifest:
    values: dict[str, object] = {
        "requested_scope": "diagnostic",
        "profile": {"id": "libero-profile", "digest": "a" * 64},
        "dataset": {"materialized_digest": "b" * 64},
        "evaluator": {"identity": "robot-evaluator-v1"},
        "schedule": {"digest": "c" * 64, "episodes": 1},
        "adapter": {"id": "libero-openpi", "source_revision": "deadbeef"},
        "deployment": {
            "type": "openpi",
            "lifecycle": "managed",
            "checkpoint_identity_verified": False,
        },
        "backend": {"type": "libero", "suite_version": "v1"},
        "method": {"type": "direct", "prediction_horizon": 10},
    }
    values.update(changes)
    return RoboticsRunManifest(**values)  # type: ignore[arg-type]


def _spec() -> EpisodeSpec:
    return EpisodeSpec(
        episode_id="run:suite:000:000",
        profile_id="profile-v1",
        profile_digest="a" * 64,
        suite="suite",
        task_uid="suite:0:task",
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=7,
        simulator_seed_scope="task_environment",
        settling_action=RobotAction(kind="settle"),
        settling_steps=1,
        prediction_horizon=2,
        replan_steps=1,
        policy_horizon=2,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="b" * 64,
        driver_identity="fake-v1",
        task=RobotTask(
            task_id="row-0",
            benchmark="libero",
            instruction="do task",
            environment_version="libero-v1",
        ),
    )


def _reset_failure() -> EpisodeResult:
    return EpisodeResult(
        spec=_spec(),
        validity=EpisodeValidity.SYSTEM_INVALID,
        outcome=None,
        failure_stage=EpisodeFailureStage.RESET,
        terminal_reason="reset_error",
        actions=(),
        action_attempts=(),
        driver_attempts=(),
        error="RuntimeError: reset failed",
        reset=None,
    )


@pytest.fixture
def reset_evidence():
    payload = build_episode_evidence_payload(_reset_failure(), evaluator_identity="evaluator-v1")
    fingerprint = robot_episode_fingerprint(payload["episode"])
    assert fingerprint is not None
    return payload, fingerprint


def test_run_manifest_preserves_schema_identity_and_is_deeply_immutable() -> None:
    method = {"type": "direct", "settings": {"replan_steps": 5}}
    manifest = _manifest(method=method)
    original_identity = manifest.method_identity

    method["settings"]["replan_steps"] = 1  # type: ignore[index]

    assert manifest.method["settings"]["replan_steps"] == 5  # type: ignore[index]
    assert manifest.method_identity == original_identity
    payload = manifest.to_json()
    assert payload["run_manifest_schema_version"] == 1
    assert payload["method_identity"] == original_identity
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    assert manifest.digest == hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    with pytest.raises(TypeError):
        manifest.method["new"] = True  # type: ignore[index]


@pytest.mark.parametrize(
    "section",
    [
        {"host": "127.0.0.1"},
        {"api_key_env": "OPENPI_API_KEY"},
        {"artifact_path": "relative"},
        {"identity": "/private/checkpoint"},
        {"identity": "https://example.invalid/model"},
    ],
)
def test_run_manifest_refuses_locations_and_credentials(
    section: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="must not persist"):
        _manifest(deployment=section)


def test_evaluation_evidence_round_trips_established_json_fields() -> None:
    evidence = EvaluationEvidence(
        profile_id="profile",
        profile_digest="a" * 64,
        suite="suite",
        task_uid="task",
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        driver_identity="method",
        requested_scope="diagnostic",
        run_manifest_digest="b" * 64,
        validity="VALID",
        invalid_reason=None,
        formal_scope=False,
        suite_task_count=1,
        rollouts_per_task=1,
        formal_suites=(),
        evidence_digest="c" * 64,
    )

    assert EvaluationEvidence.from_json(evidence.to_json()) == evidence
    with pytest.raises(ValueError, match="cannot declare formal"):
        EvaluationEvidence.from_json({**evidence.to_json(), "formal_suites": ["suite"]})


def test_episode_result_and_persisted_payload_have_one_projection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = _reset_failure()
    expected = project_episode_result(result)
    payload = build_episode_evidence_payload(
        result,
        evaluator_identity="robot-evaluator-v1",
    )
    fingerprint = robot_episode_fingerprint(payload["episode"])
    assert fingerprint is not None

    with caplog.at_level(logging.DEBUG, logger=manifests_module.__name__):
        restored = project_episode_evidence(
            payload,
            expected_fingerprint=fingerprint,
            evaluator_identity="robot-evaluator-v1",
        )
    assert caplog.records == []

    assert restored == expected
    assert validate_episode_projection(
        expected,
        payload,
        expected_fingerprint=fingerprint,
        evaluator_identity="robot-evaluator-v1",
    )
    assert restored is not None
    evaluation = restored.evaluation_evidence(
        suite_task_count=1,
        rollouts_per_task=1,
        formal_suites=(),
        evidence_digest="d" * 64,
    )
    assert evaluation.suite == result.spec.suite
    assert evaluation.invalid_reason == result.error


@pytest.mark.parametrize(
    ("field_path", "value", "code", "path"),
    [
        (
            ("episode_evidence_schema_version",),
            -1,
            "unsupported_schema",
            "$.episode_evidence_schema_version",
        ),
        (("evaluator_identity",), "different", "identity_mismatch", "$.evaluator_identity"),
        (("episode", "reset_seed"), 8, "identity_mismatch", "$.episode"),
        (("action_attempts",), {}, "invalid_shape", "$.action_attempts"),
        (("result", "validity"), [], "invalid_field", "$.result.validity"),
        (("result", "failure_stage"), {}, "invalid_field", "$.result.failure_stage"),
        (("result", "failure_stage"), [], "invalid_field", "$.result.failure_stage"),
        (("result", "correct"), True, "inconsistent_outcome", "$.result"),
        (("result", "policy_steps"), 1, "projection_mismatch", "$.result.policy_steps"),
        (("action_attempts",), [{}], "invalid_action_ledger", "$.action_attempts"),
        (("driver_attempts",), [{}], "invalid_driver_ledger", "$.driver_attempts"),
    ],
)
def test_episode_rejection_identifies_the_failed_boundary_without_changing_cache_miss(
    reset_evidence, field_path: tuple[str, ...], value: object, code: str, path: str
) -> None:
    payload, fingerprint = reset_evidence
    target = payload
    for key in field_path[:-1]:
        target = target[key]
    target[field_path[-1]] = value
    original = copy.deepcopy(payload)

    rejected = manifests_module.validate_episode_evidence(
        payload, expected_fingerprint=fingerprint, evaluator_identity="evaluator-v1"
    )

    assert isinstance(rejected, manifests_module.EpisodeEvidenceRejection)
    assert (rejected.code, rejected.path) == (code, path)
    assert (
        project_episode_evidence(
            payload, expected_fingerprint=fingerprint, evaluator_identity="evaluator-v1"
        )
        is None
    )
    assert payload == original


@pytest.mark.parametrize("level", [logging.DEBUG, logging.INFO])
def test_episode_rejection_diagnostics_are_debug_only_and_never_log_payload(
    reset_evidence, caplog: pytest.LogCaptureFixture, level: int
) -> None:
    payload, fingerprint = reset_evidence
    payload["result"]["error"] = "private-payload-sentinel"
    payload["result"]["policy_steps"] = 1
    with caplog.at_level(level, logger=manifests_module.__name__):
        assert project_episode_evidence(payload, expected_fingerprint=fingerprint) is None
    assert "private-payload-sentinel" not in caplog.text
    if level == logging.INFO:
        assert caplog.records == []
    else:
        [record] = caplog.records
        assert record.evidence_rejection_code == "projection_mismatch"
        assert record.evidence_rejection_path == "$.result.policy_steps"
        assert record.getMessage() == (
            "robotics episode evidence rejected: projection_mismatch at $.result.policy_steps"
        )
        assert "private-payload-sentinel" not in repr(record.__dict__)


def test_episode_projection_requires_complete_result(reset_evidence) -> None:
    payload, fingerprint = reset_evidence

    payload["result"].pop("failure_stage")
    assert project_episode_evidence(payload, expected_fingerprint=fingerprint) is None


def test_interactive_success_requires_persisted_backend_success() -> None:
    from alphaapollo.common.execution.robotics import RobotObservation, RobotTransition
    from alphaapollo.common.execution.robotics.backends import FakeBackend
    from alphaapollo.reasoning.robotics import AgenticRunOutcome

    observation = RobotObservation(state={"step": 0})
    settling = RobotTransition(
        observation=observation, steps_used=1, terminated=False, truncated=False, success=None
    )
    backend = FakeBackend(
        initial_observation=observation,
        transitions=(
            settling,
            replace(
                settling,
                steps_used=2,
                terminated=True,
                success=True,
                termination_reason="task_success",
            ),
        ),
    )

    class Agent:
        def run_episode(self, interaction):
            interaction.execute_policy(RobotAction(kind="move"))
            return AgenticRunOutcome(termination_reason="completed")

    result = run_robot_episode(_spec(), Agent(), backend)
    assert result.correct is True
    payload = build_episode_evidence_payload(result, evaluator_identity="test")
    fingerprint = robot_episode_fingerprint(payload["episode"])
    assert project_episode_evidence(payload, expected_fingerprint=fingerprint) == (
        project_episode_result(result)
    )

    # Keep both ledgers consistent while removing the oracle evidence for SUCCESS.
    for key in ("actions", "action_attempts"):
        payload[key][-1]["transition"]["success"] = False
    assert manifests_module.validate_episode_evidence(
        payload, expected_fingerprint=fingerprint
    ) == manifests_module.EpisodeEvidenceRejection("inconsistent_stop", "$.result.terminal_reason")
    assert project_episode_evidence(payload, expected_fingerprint=fingerprint) is None


def test_optional_execution_extension_does_not_change_v5_scoring_projection():
    from dataclasses import replace

    result = replace(_reset_failure(), episode_execution_id="execution-id", retry_ordinal=2)
    payload = build_episode_evidence_payload(result, evaluator_identity="test")
    fingerprint = robot_episode_fingerprint(payload["episode"])
    projection = project_episode_evidence(payload, expected_fingerprint=fingerprint)
    assert projection == project_episode_result(result)
    assert payload["execution"]["schema_version"] == 1
    assert payload["execution"]["coverage"] == "partial"
    # v5's scoring/cache reader deliberately ignores this additive extension.
    # It is not an execution-accounting validator: malformed/new revisions are
    # not allowed to rewrite a benchmark verdict in this C producer slice.
    payload["execution"] = {"schema_version": 999, "episode_execution_id": []}
    assert project_episode_evidence(payload, expected_fingerprint=fingerprint) == projection
    payload.pop("execution")
    assert project_episode_evidence(payload, expected_fingerprint=fingerprint) == projection
    assert robot_episode_fingerprint(result.spec.to_dict()) == fingerprint


def test_legacy_constructed_results_do_not_fabricate_execution_identity():
    payload = build_episode_evidence_payload(_reset_failure(), evaluator_identity="test")
    assert payload["execution"]["episode_execution_id"] is None
    assert payload["execution"]["retry_ordinal"] is None
    assert payload["execution"]["coverage"] == "unavailable"


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("tamper", [True, False])
def test_robocasa_zero_settling_and_sampled_instruction_have_structured_validation(success, tamper):
    """Constructed backend tests the #550 contract without requiring its harness."""
    from dataclasses import replace

    from alphaapollo.common.execution.robotics import RobotAction, RobotObservation, RobotTransition
    from alphaapollo.common.execution.robotics.backends import FakeBackend
    from alphaapollo.reasoning.robotics.controller import DriverDecision, run_robot_episode
    from alphaapollo.reasoning.robotics.manifests import (
        build_episode_evidence_payload,
        project_episode_result,
        robot_episode_fingerprint,
    )

    original = _spec()
    spec = replace(
        original,
        task=replace(original.task, benchmark="robocasa"),
        settling_steps=0,
        policy_horizon=1,
        prediction_horizon=1,
    )
    observation = RobotObservation(state={"instruction": "sampled public task"})
    backend = FakeBackend(
        initial_observation=observation,
        transitions=(
            RobotTransition(
                observation=observation,
                steps_used=1,
                success=success,
                terminated=success,
                truncated=not success,
                termination_reason="task_success" if success else "native_horizon",
            ),
        ),
    )

    class Driver:
        def decide(self, request):
            assert request.instruction == "sampled public task"
            return DriverDecision(
                actions=(RobotAction(kind="continuous", arguments={"values": [0.1]}),)
            )

    result = run_robot_episode(spec, Driver(), backend)
    assert result.correct is success, result.error
    payload = build_episode_evidence_payload(result, evaluator_identity="constructed")
    if tamper:
        payload["driver_attempts"][0]["request"]["instruction"] = spec.task.instruction
    projection = manifests_module.validate_episode_evidence(
        payload, expected_fingerprint=robot_episode_fingerprint(spec.to_dict())
    )
    if tamper:
        assert projection == manifests_module.EpisodeEvidenceRejection(
            "invalid_driver_ledger", "$.driver_attempts"
        )
    else:
        assert projection == project_episode_result(result)


@pytest.mark.parametrize("tamper", [False, True])
def test_official_zero_settling_evidence_binds_reset_instruction(backend, tamper, monkeypatch):
    from alphaapollo.common.execution.robotics import RobotActionCapabilities
    from alphaapollo.common.generation.vla.adapters.robocasa_openpi import (
        ROBOCASA_OPENPI_ACTION_LAYOUT,
    )

    value, wrappers, _ = backend
    # This fixture tests persistence, not a live composite controller.
    monkeypatch.setattr(
        value,
        "action_capabilities",
        lambda: RobotActionCapabilities(native_layout=ROBOCASA_OPENPI_ACTION_LAYOUT),
    )
    spec = replace(
        _spec(),
        task=task(),
        settling_steps=0,
        settling_action=action(),
        policy_horizon=4,
        prediction_horizon=1,
    )

    class Policy:
        action_layout = ROBOCASA_OPENPI_ACTION_LAYOUT

        def infer(self, *, observation, prompt):
            assert prompt == wrappers[0].observation()["annotation.human.task_description"]
            return VLAResult((action(),), provider="constructed-official-stream")

    result = run_robot_episode(spec, DirectEvaluationMethod(Policy()), value)
    assert result.correct is True, result.error
    payload = build_episode_evidence_payload(result, evaluator_identity="constructed")
    if tamper:
        payload["driver_attempts"][0]["request"]["instruction"] = spec.task.instruction
    projected = project_episode_evidence(
        payload, expected_fingerprint=robot_episode_fingerprint(spec.to_dict())
    )
    assert projected == (None if tamper else project_episode_result(result))


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("early", [False, True])
def test_native_horizon_is_scored_only_at_the_declared_budget(backend, interactive, early):
    value, wrappers, _ = backend
    spec = replace(
        _spec(),
        task=task(),
        settling_steps=0,
        settling_action=action(),
        policy_horizon=5 if early else 4,
        prediction_horizon=1,
    )

    class Direct:
        def decide(self, request):
            wrappers[0].successes = set()
            return DriverDecision(actions=(action(),))

    class Interactive:
        def run_episode(self, interaction):
            wrappers[0].successes = set()
            while not value.truncated:
                interaction.execute_policy(action())
            return SimpleNamespace(termination_reason="completed", usage={}, evidence={})

    result = run_robot_episode(spec, Interactive() if interactive else Direct(), value)
    assert result.policy_steps == 4
    if early:
        assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    else:
        assert result.validity is EpisodeValidity.VALID, result.error
        assert result.correct is False
        assert result.terminal_reason == "policy_horizon_exhausted"
        payload = build_episode_evidence_payload(result, evaluator_identity="constructed")
        projected = project_episode_evidence(
            payload, expected_fingerprint=robot_episode_fingerprint(spec.to_dict())
        )
        assert projected == project_episode_result(result)
