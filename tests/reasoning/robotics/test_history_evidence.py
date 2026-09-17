"""Compact RoboMME evidence retains complete history and rejects altered references."""

import copy
import json

import pytest

from alphaapollo.reasoning.robotics.controller import run_robot_episode
from alphaapollo.reasoning.robotics.manifests import (
    project_episode_evidence,
    robot_episode_fingerprint,
)
from alphaapollo.reasoning.robotics.methods.direct import DirectEvaluationMethod
from tests.workflows.test_robomme_evaluation import assembled as assembled
from tests.workflows.test_robomme_evaluation import evidence, spec


def test_compact_table_is_complete_and_every_observation_has_only_a_prefix(assembled):
    _, _, backend, _, adapter = assembled
    result = run_robot_episode(spec(), DirectEvaluationMethod(adapter), backend)
    payload = evidence(result)
    table = payload["history"]
    assert len(table["frames"]) == table["count"] == 57
    assert table["exec_start_idx"] == 39
    observations = [payload["reset"]["observation"]] + [
        action["transition"]["observation"] for action in payload["actions"]
    ]
    assert [raw["state"]["public_history"]["count"] for raw in observations] == list(range(40, 58))
    for raw in observations:
        assert set(raw["state"]["public_history"]) == {
            "episode_id",
            "exec_start_idx",
            "count",
            "digest",
        }
        assert len(raw["artifact_refs"]) == 2
    for attempt in payload["driver_attempts"]:
        request = attempt["request"]["observation"]
        assert isinstance(request["history"], dict)
        for action in attempt["decision"]["actions"]:
            assert "frame_sha256" not in action["provenance"]["inference"]["input"]
    restored = json.loads(json.dumps(payload))
    assert (
        project_episode_evidence(
            restored, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
        )
        is not None
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "early_hash",
        "early_location",
        "table_digest",
        "table_frame",
        "table_order",
        "table_extra",
        "table_missing",
        "reference_digest",
        "reference_count",
        "reference_type",
        "current_state",
        "current_image",
        "artifact_hash",
        "request_digest",
        "attempt_prefix",
    ],
)
def test_compact_reader_rejects_history_tampering(assembled, mutation):
    _, _, backend, _, adapter = assembled
    result = run_robot_episode(spec(), DirectEvaluationMethod(adapter), backend)
    payload = copy.deepcopy(evidence(result))
    table = payload["history"]
    raw = payload["actions"][-1]["transition"]["observation"]
    reference = raw["state"]["public_history"]
    if mutation == "early_hash":
        table["artifacts"][0]["hash"] = "0" * 64
    elif mutation == "early_location":
        table["artifacts"][0]["location"] += ".tampered"
    elif mutation == "table_digest":
        table["digest"] = "0" * 64
    elif mutation == "table_frame":
        table["frames"][0]["state"][0] += 1
    elif mutation == "table_order":
        table["frames"][0], table["frames"][1] = table["frames"][1], table["frames"][0]
    elif mutation == "table_extra":
        table["frames"].append(table["frames"][-1])
    elif mutation == "table_missing":
        table["artifacts"].pop(0)
    elif mutation == "reference_digest":
        reference["digest"] = "0" * 64
    elif mutation == "reference_count":
        reference["count"] -= 1
    elif mutation == "reference_type":
        reference["count"] = float(reference["count"])
    elif mutation == "current_state":
        raw["state"]["proprio"]["joint_pos"][0] += 1
    elif mutation == "current_image":
        raw["backend_metadata"]["artifact_roles"]["fixed_camera"] = table["frames"][0]["front"]
    elif mutation == "artifact_hash":
        raw["artifact_refs"][0]["hash"] = "0" * 64
    elif mutation == "request_digest":
        payload["driver_attempts"][0]["request"]["observation"]["history"]["digest"] = "0" * 64
    else:
        payload["action_attempts"][-1]["transition"]["observation"]["state"]["public_history"][
            "count"
        ] -= 1
    assert (
        project_episode_evidence(
            payload, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
        )
        is None
    )


@pytest.mark.parametrize("record", ["actions", "action_attempts", "driver_attempts"])
@pytest.mark.parametrize(
    "field", ["history_sha256", "history_frames", "episode_id", "exec_start_idx"]
)
def test_inference_history_binds_the_conditioning_prefix(assembled, record, field):
    _, _, backend, _, adapter = assembled
    result = run_robot_episode(spec(), DirectEvaluationMethod(adapter), backend)
    payload = evidence(result)
    if record == "driver_attempts":
        action = payload[record][0]["decision"]["actions"][0]
    else:
        action = payload[record][0]["action"]
    inputs = action["provenance"]["inference"]["input"]
    inputs[field] = inputs[field] + 1 if isinstance(inputs[field], int) else "tampered"
    assert (
        project_episode_evidence(
            payload, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
        )
        is None
    )


def test_decision_cannot_claim_a_different_valid_history_prefix(assembled):
    _, _, backend, _, adapter = assembled
    result = run_robot_episode(spec(), DirectEvaluationMethod(adapter), backend)
    payload = evidence(result)
    earlier = payload["driver_attempts"][0]["decision"]["actions"][0]["provenance"]["inference"][
        "input"
    ]
    later = payload["driver_attempts"][1]["decision"]["actions"][0]["provenance"]["inference"]
    later["input"] = copy.deepcopy(earlier)
    assert (
        project_episode_evidence(
            payload, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
        )
        is None
    )


def test_invalid_conditioning_retains_upstream_rejection_diagnostics(assembled, caplog):
    _, _, backend, _, adapter = assembled
    result = run_robot_episode(spec(), DirectEvaluationMethod(adapter), backend)
    payload = evidence(result)
    payload["history"]["digest"] = "0" * 64
    with caplog.at_level("DEBUG", logger="alphaapollo.reasoning.robotics.manifests"):
        assert (
            project_episode_evidence(
                payload, expected_fingerprint=robot_episode_fingerprint(result.spec.to_dict())
            )
            is None
        )
    rejection = next(
        record
        for record in caplog.records
        if getattr(record, "evidence_rejection_code", None) == "invalid_conditioning"
    )
    assert rejection.evidence_rejection_path == "$.history"
