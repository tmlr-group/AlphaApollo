from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.workflows import records as records_module
from alphaapollo.workflows.records import (
    EvaluationEvidence,
    RoboticsRunManifest,
    write_robotics_run_manifest,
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


def test_run_manifest_is_immutable_and_derives_method_identity() -> None:
    method = {"type": "direct", "settings": {"replan_steps": 5}}
    manifest = _manifest(method=method)
    original_identity = manifest.method_identity

    method["settings"]["replan_steps"] = 1  # type: ignore[index]

    assert manifest.method["settings"]["replan_steps"] == 5  # type: ignore[index]
    assert manifest.method_identity == original_identity
    assert _manifest(adapter={"id": "different"}).method_identity != original_identity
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
def test_run_manifest_rejects_locations_and_credentials(
    section: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="must not persist"):
        _manifest(deployment=section)


def test_run_manifest_write_is_idempotent_and_conflict_safe(tmp_path: Path) -> None:
    path = tmp_path / "run_manifest.json"
    manifest = _manifest()

    assert write_robotics_run_manifest(path, manifest) == manifest.digest
    first_bytes = path.read_bytes()
    assert write_robotics_run_manifest(path, manifest) == manifest.digest
    assert path.read_bytes() == first_bytes
    with pytest.raises(ValueError, match="non-resumable"):
        write_robotics_run_manifest(path, manifest, allow_existing=False)
    assert json.loads(path.read_text(encoding="utf-8"))["method_identity"] == (
        manifest.method_identity
    )

    with pytest.raises(ValueError, match="conflicts"):
        write_robotics_run_manifest(
            path,
            _manifest(method={"type": "agentic", "prediction_horizon": 10}),
        )
    assert path.read_bytes() == first_bytes


def test_evaluation_evidence_binds_scope_and_manifest() -> None:
    common = {
        "profile_id": "profile",
        "profile_digest": "a" * 64,
        "suite": "suite",
        "task_uid": "task",
        "task_index": 0,
        "rollout_index": 0,
        "initial_state_index": 0,
        "driver_identity": "method",
        "run_manifest_digest": "b" * 64,
        "validity": "VALID",
        "invalid_reason": None,
        "suite_task_count": 1,
        "rollouts_per_task": 1,
        "evidence_digest": "c" * 64,
    }

    diagnostic = EvaluationEvidence(
        **common,
        requested_scope="diagnostic",
        formal_scope=False,
        formal_suites=(),
    )
    assert diagnostic.requested_scope == "diagnostic"
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        EvaluationEvidence(
            **{**common, "run_manifest_digest": "not-a-digest"},
            requested_scope="diagnostic",
            formal_scope=False,
            formal_suites=(),
        )
    with pytest.raises(ValueError, match="cannot declare formal"):
        EvaluationEvidence(
            **common,
            requested_scope="diagnostic",
            formal_scope=False,
            formal_suites=("suite",),
        )


def _episode() -> dict[str, object]:
    return {
        "episode_id": "episode",
        "suite": "suite",
        "task_index": 0,
        "rollout_index": 0,
        "initial_state_index": 0,
        "prediction_horizon": 10,
        "policy_horizon": 5,
        "settling_steps": 1,
        "task": {"instruction": "pick up the block"},
    }


def _request(*, remaining: int = 5, call_index: int = 0) -> dict[str, object]:
    return {
        "episode_id": "episode",
        "instruction": "pick up the block",
        "suite": "suite",
        "task_index": 0,
        "rollout_index": 0,
        "initial_state_index": 0,
        "prediction_horizon": 10,
        "observation": {"state": [0.0]},
        "remaining_policy_steps": remaining,
        "call_index": call_index,
    }


def _action_attempts() -> list[dict[str, object]]:
    return [
        {"phase": "settling", "phase_index": 0, "consumed": True, "error": None},
        {"phase": "policy", "phase_index": 0, "consumed": True, "error": None},
        {"phase": "policy", "phase_index": 1, "consumed": True, "error": None},
    ]


def _interactive_attempt() -> dict[str, object]:
    return {
        "request": _request(),
        "decision": {
            "actions": [],
            "stop_reason": "completed",
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            "evidence": {
                "execution_mode": "interactive",
                "action_attempt_start": 1,
                "action_attempt_end": 3,
                "trajectory": [{"role": "assistant", "content": "done"}],
            },
        },
        "executed_actions": 2,
        "discarded_actions": 0,
        "error": None,
    }


def test_interactive_driver_metrics_bind_empty_decision_to_action_ledger() -> None:
    assert records_module._robot_driver_attempt_metrics(
        [_interactive_attempt()],
        _episode(),
        _action_attempts(),
    ) == (1, 3, 4)


@pytest.mark.parametrize(
    ("mutation", "value"),
    [
        ("discarded_actions", -2),
        ("executed_actions", 1),
    ],
)
def test_interactive_driver_metrics_reject_inconsistent_ledger_claims(
    mutation: str,
    value: int,
) -> None:
    attempt = _interactive_attempt()
    attempt[mutation] = value

    assert (
        records_module._robot_driver_attempt_metrics(
            [attempt],
            _episode(),
            _action_attempts(),
        )
        is None
    )


def test_interactive_failure_counts_consumed_actions_from_the_ledger() -> None:
    attempt = _interactive_attempt()
    attempt["executed_actions"] = 1
    attempt["error"] = "RuntimeError: backend call failed"
    decision = attempt["decision"]
    assert isinstance(decision, dict)
    evidence = decision["evidence"]
    assert isinstance(evidence, dict)
    evidence["action_attempt_end"] = 3
    action_attempts = _action_attempts()
    action_attempts[-1]["consumed"] = False
    action_attempts[-1]["phase_index"] = 1
    action_attempts[-1]["error"] = "RuntimeError: backend call failed"

    assert records_module._robot_driver_attempt_metrics(
        [attempt],
        _episode(),
        action_attempts,
    ) == (1, 3, 4)


def test_pending_driver_metrics_keep_strict_chunk_accounting() -> None:
    attempt = {
        "request": _request(),
        "decision": {
            "actions": [{"action": 0}, {"action": 1}],
            "stop_reason": None,
            "usage": {},
            "evidence": {"driver": "direct"},
        },
        "executed_actions": 2,
        "discarded_actions": 0,
        "error": None,
    }
    assert records_module._robot_driver_attempt_metrics(
        [attempt],
        _episode(),
        _action_attempts(),
    ) == (1, 0, 0)

    attempt["executed_actions"] = 3
    assert (
        records_module._robot_driver_attempt_metrics(
            [attempt],
            _episode(),
            _action_attempts(),
        )
        is None
    )


def test_interactive_stop_cannot_claim_success_without_backend_evidence() -> None:
    attempt = _interactive_attempt()
    result = {
        "validity": "VALID",
        "outcome": "SUCCESS",
        "terminal_reason": "task_success",
        "policy_steps": 2,
    }
    action = {"phase": "policy", "transition": {"success": True}}

    assert records_module._robot_driver_stop_semantics_match(
        [attempt],
        result,
        episode=_episode(),
        actions=[action],
    )
    action["transition"]["success"] = False  # type: ignore[index]
    assert not records_module._robot_driver_stop_semantics_match(
        [attempt],
        result,
        episode=_episode(),
        actions=[action],
    )


def test_audited_interactive_method_budget_is_a_valid_failure() -> None:
    attempt = _interactive_attempt()
    decision = attempt["decision"]
    assert isinstance(decision, dict)
    decision["stop_reason"] = "method_budget_exhausted"
    result = {
        "validity": "VALID",
        "outcome": "FAILURE",
        "failure_stage": "driver",
        "terminal_reason": "driver_stop:method_budget_exhausted",
        "policy_steps": 2,
        "error": None,
    }

    assert records_module._robot_driver_stop_semantics_match(
        [attempt],
        result,
        episode=_episode(),
        actions=[],
    )
