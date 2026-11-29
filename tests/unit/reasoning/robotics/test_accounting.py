"""Constructed execution facts pin accounting coverage and rejection precedence.

Controller verdict isolation and persisted evidence are covered by workflow tests.
These fixtures do not represent real service calls or simulator measurements.
"""

from copy import deepcopy

import pytest

from alphaapollo.domains.robotics.planning.accounting import project_robotics_accounting


@pytest.fixture
def evidence():
    rows = [
        {
            "id": "episode/occurrence/1",
            "parent_id": "episode",
            "kind": "adapter",
            "producer": "alphaapollo",
            "status": "returned",
            "local_wall_seconds": 0.0,
            "output": {"actions_count": 1},
        },
        {
            "id": "episode/occurrence/2",
            "parent_id": "episode/occurrence/1",
            "kind": "policy_client",
            "producer": "alphaapollo",
            "status": "returned",
            "local_wall_seconds": 0.0,
            "service_receipt": {
                "schema_version": 1,
                "id": "receipt",
                "status": "returned",
                "producer": "alphaapollo.openpi",
                "boundary": "server_policy_infer",
                "reported_wall_seconds": 0.0,
            },
        },
        {
            "id": "episode/occurrence/3",
            "parent_id": "episode",
            "kind": "native_action",
            "producer": "alphaapollo",
            "status": "returned",
            "local_wall_seconds": 0.0,
            "phase": "policy",
            "phase_index": 0,
            "backend_entered": True,
            "steps_before": 0,
            "steps_after": 1,
            "chunk_index": 0,
            "inference": {"execution_id": "episode", "occurrence_id": "episode/occurrence/1"},
        },
    ]
    return {
        "driver_attempts": [],
        "action_attempts": [
            {
                "phase": "policy",
                "phase_index": 0,
                "backend_entered": True,
                "steps_before": 0,
                "steps_after": 1,
                "consumed": 1,
            }
        ],
        "execution": {
            "schema_version": 2,
            "episode_execution_id": "episode",
            "retry_ordinal": 0,
            "boundaries": {
                "schema_version": 1,
                "execution_id": "episode",
                "producer": "alphaapollo",
                "metadata": {"driver_mode": "decision"},
                "occurrences": rows,
            },
        },
    }


def test_available_accounting_distinguishes_zero_absence_and_service_claims(evidence):
    original = deepcopy(evidence)
    result = project_robotics_accounting(evidence)
    assert evidence == original
    assert result["status"] == "available"
    metrics = result["metrics"]
    assert metrics["confirmed_settling_steps"] == {
        "value": 0,
        "unit": "native_steps",
        "coverage": "complete",
        "reason": None,
    }
    assert metrics["normalized_requests"] == {
        "value": None,
        "unit": "requests",
        "coverage": "not_applicable",
        "reason": None,
    }
    assert metrics["agent_turns"]["coverage"] == "not_applicable"
    assert metrics["model_inferences"] == {
        "value": 1,
        "unit": "inferences",
        "coverage": "partial",
        "reason": "service_reported_completions_only",
    }


@pytest.mark.parametrize("extension", [None, {"schema_version": 1, "episode_execution_id": []}])
def test_legacy_extension_preserves_controller_counts_without_validating_graph(evidence, extension):
    evidence["execution"] = extension
    result = project_robotics_accounting(evidence)
    assert result["status"] == "available"
    metrics = result["metrics"]
    assert metrics["native_action_attempts"]["value"] == 1
    assert metrics["confirmed_policy_steps"]["value"] == 1
    assert metrics["model_inferences"]["value"] is None
    assert metrics["handler_entries"]["coverage"] == "unavailable"


@pytest.mark.parametrize("failure", ["controller", "driver", "parent", "action", "receipt"])
def test_first_rejection_is_stable_when_later_phases_are_also_invalid(evidence, failure):
    execution = evidence["execution"]
    rows = execution["boundaries"]["occurrences"]
    rows[1]["service_receipt"]["reported_wall_seconds"] = -1
    expected = {"code": "invalid_service_receipt", "path": "$.occurrences.service_receipt"}
    if failure != "receipt":
        rows[2]["steps_after"] = 2
        expected = {"code": "action_ledger_mismatch", "path": "$.occurrences"}
    if failure in {"controller", "driver", "parent"}:
        rows[0]["parent_id"] = "missing"
        expected = {
            "code": "invalid_parent",
            "path": "$.occurrences[episode/occurrence/1].parent_id",
        }
    if failure in {"controller", "driver"}:
        evidence["driver_attempts"] = [{"execution": {}}]
        expected = {"code": "driver_identity_mismatch", "path": "$.driver_attempts[0].execution"}
    if failure == "controller":
        evidence["action_attempts"][0]["consumed"] = None
        expected = {"code": "invalid_accounting_shape", "path": "$.execution"}
    result = project_robotics_accounting(evidence)
    assert result["status"] == "rejected"
    assert result["rejection"] == expected
    assert all(
        metric["value"] is None
        and metric["coverage"] == "unavailable"
        and metric["reason"] == "accounting_rejected"
        for metric in result["metrics"].values()
    )


def test_duplicate_service_receipts_reject_instead_of_double_counting(evidence):
    rows = evidence["execution"]["boundaries"]["occurrences"]
    duplicate = deepcopy(rows[1])
    duplicate["id"] = "episode/occurrence/4"
    rows.append(duplicate)
    result = project_robotics_accounting(evidence)
    assert result["rejection"] == {
        "code": "duplicate_service_receipt",
        "path": "$.occurrences.service_receipt",
    }


def test_legacy_dispatch_refusal_and_retry_can_share_a_policy_index(evidence):
    rows = evidence["execution"]["boundaries"]["occurrences"]
    retry = rows[2]
    refusal = dict(retry, status="raised", failure_stage="pre_dispatch", steps_after=0)
    retry["id"] = "episode/occurrence/4"
    rows.insert(2, refusal)
    original = deepcopy(evidence)
    result = project_robotics_accounting(evidence)
    assert result["status"] == "available"
    assert result["metrics"]["native_action_attempts"]["value"] == 1
    assert result["metrics"]["confirmed_policy_steps"]["value"] == 1
    assert evidence == original


def test_dispatch_refusal_cannot_hide_a_consumed_step(evidence):
    evidence["action_attempts"] = []
    row = evidence["execution"]["boundaries"]["occurrences"][2]
    row.update(kind="native_dispatch_refusal", status="raised", failure_stage="pre_dispatch")
    assert project_robotics_accounting(evidence)["rejection"]["code"] == "invalid_dispatch_refusal"


def test_pending_native_action_has_partial_coverage_without_inventing_confirmed_steps(evidence):
    evidence["action_attempts"] = []
    row = evidence["execution"]["boundaries"]["occurrences"][2]
    row.update(status="pending", steps_after=None, local_wall_seconds=None)
    result = project_robotics_accounting(evidence)
    assert result["status"] == "available"
    assert result["metrics"]["native_action_attempts"]["value"] == 1
    assert result["metrics"]["confirmed_policy_steps"] == {
        "value": 0,
        "unit": "native_steps",
        "coverage": "partial",
        "reason": "pending_backend",
    }


def test_missing_journal_does_not_require_a_complete_native_action_index(evidence):
    evidence["execution"]["boundaries"] = None
    result = project_robotics_accounting(evidence)
    assert result["status"] == "available"
    assert result["metrics"]["native_action_attempts"] == {
        "value": 0,
        "unit": "attempts",
        "coverage": "partial",
        "reason": None,
    }
    assert result["metrics"]["confirmed_policy_steps"]["value"] == 1
    assert result["metrics"]["model_inferences"]["value"] is None


@pytest.mark.parametrize("error,coverage", [(None, "complete"), ("driver failed", "partial")])
def test_agent_turn_coverage_depends_on_observed_trajectory_and_driver_result(
    evidence, error, coverage
):
    evidence["driver_attempts"] = [
        {
            "execution": {"episode_execution_id": "episode", "driver_call_id": "episode/driver/0"},
            "error": error,
            "decision": {
                "evidence": {
                    "execution_mode": "interactive",
                    "agent": {"trajectory": {"turns": [{"generation_response": {}}]}},
                }
            },
        }
    ]
    result = project_robotics_accounting(evidence)
    assert result["status"] == "available"
    assert result["metrics"]["agent_turns"] == {
        "value": 1,
        "unit": "turns",
        "coverage": coverage,
        "reason": "shared_runtime_AgentTurn_records_not_remote_model_calls",
    }
    assert result["metrics"]["normalized_requests"]["coverage"] == "unavailable"
