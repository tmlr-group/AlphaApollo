"""Trusted contract tests for the Regina knot-simplification Math task."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.execution.tools.math import KnotState, ReginaProcessClient
from alphaapollo.reasoning.verification import VerificationRequest
from examples.math.knot_simplification.problem import (
    KnotSubmissionError,
    KnotTask,
    load_submission,
    parse_submission,
    replay_submission,
    submission_template,
    write_json,
)
from examples.math.knot_simplification.verifier import KnotFeedbackVerifier


class FakeReplayClient:
    def __init__(self, transitions: Mapping[tuple[str, str], KnotState]) -> None:
        self._transitions = transitions

    def invoke(self, payload: Mapping[str, Any], *, timeout_s: float) -> Mapping[str, Any]:
        state = KnotState.from_mapping(payload["state"])
        if payload["action"] == "inspect":
            return {
                "input_digest": state.digest,
                "state": state.to_dict(),
                "diagnostics": {
                    "pd_ambiguous": False,
                    "oriented_gauss": [] if state.crossing_count == 0 else ["+<1", "->1"],
                },
                "regina_version": "fake-7.4",
            }
        operation = str(payload["move"]["operation"])
        after = self._transitions[(state.digest, operation)]
        return {
            "input_digest": state.digest,
            "after_state": after.to_dict(),
            "after_diagnostics": {
                "pd_ambiguous": False,
                "oriented_gauss": [] if after.crossing_count == 0 else ["+<1", "->1"],
            },
            "regina_version": "fake-7.4",
        }


def _state(crossings: int) -> KnotState:
    if crossings == 0:
        return KnotState.build([], zero_crossing_components=1, component_count=1)
    if crossings == 1:
        return KnotState.build([[1, 2, 2, 1]], zero_crossing_components=0, component_count=1)
    if crossings == 2:
        return KnotState.build(
            [[1, 2, 3, 4], [3, 4, 1, 2]],
            zero_crossing_components=0,
            component_count=1,
        )
    return KnotState.build(
        [
            [2 * index + 1, 2 * index + 2, 2 * index + 2, 2 * index + 1]
            for index in range(crossings)
        ],
        zero_crossing_components=0,
        component_count=1,
    )


def _task(initial: KnotState) -> KnotTask:
    return KnotTask(
        "test-knot",
        "simplify",
        initial,
        max_certificate_length=4,
        max_temporary_crossing_increase=2,
    )


def _submission_payload(
    task: KnotTask,
    before: KnotState,
    after: KnotState,
    *,
    operation: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "instance_id": task.instance_id,
        "base_digest": before.digest,
        "final_state": after.to_dict(),
        "certificate": [
            {
                "move": {"operation": operation, "crossing_index": 0},
                "before_digest": before.digest,
                "after_digest": after.digest,
                "after_state": after.to_dict(),
            }
        ],
        "strategy": "one checked removal",
    }


def _request(step: str, candidate: str = "agent summary") -> VerificationRequest:
    return VerificationRequest(
        request_id=f"request-{step}",
        problem="simplify",
        candidate=candidate,
        metadata={"workflow_step_id": step},
    )


def test_submission_replay_binds_every_intermediate_state(tmp_path: Path) -> None:
    before, after = _state(1), _state(0)
    task = _task(before)
    path = tmp_path / "candidate.json"
    write_json(path, _submission_payload(task, before, after, operation="R1_REMOVE"))

    submission = load_submission(path, task)
    replay = replay_submission(
        submission,
        task=task,
        incumbent=before,
        client=FakeReplayClient({(before.digest, "R1_REMOVE"): after}),
        timeout_s=1,
    )

    assert replay.states == (before, after)
    assert replay.diagnostics[-1]["oriented_gauss"] == []
    assert replay.peak_crossings == 1
    assert replay.regina_version == "fake-7.4"


def test_submission_parser_accepts_one_fenced_json_object_at_the_response_tail() -> None:
    before, after = _state(1), _state(0)
    task = _task(before)
    payload = _submission_payload(task, before, after, operation="R1_REMOVE")
    response = f"I used the trusted tool result.\n\n```json\n{json.dumps(payload)}\n```"

    submission = parse_submission(response, task)

    assert submission.final_state == after


def test_submission_parser_rejects_text_after_the_json_object() -> None:
    before, after = _state(1), _state(0)
    task = _task(before)
    payload = _submission_payload(task, before, after, operation="R1_REMOVE")

    with pytest.raises(KnotSubmissionError, match="trailing submission JSON"):
        parse_submission(f"{json.dumps(payload)}\nnot part of the submission", task)


def test_submission_parser_accepts_a_certificate_with_more_than_128_objects() -> None:
    state = _state(1)
    task = KnotTask("long-certificate", "parse only", state, 256, 2)
    payload = _submission_payload(task, state, state, operation="R3")
    payload["certificate"][0]["move"]["side"] = 0
    payload["certificate"] = [dict(payload["certificate"][0]) for _ in range(129)]

    parsed = parse_submission(json.dumps(payload), task)

    assert len(parsed.certificate) == 129


def test_submission_parser_turns_excessive_json_nesting_into_a_trusted_rejection() -> None:
    state = _state(1)
    task = _task(state)
    nested = '{"x":' + "[" * 10_000 + "0" + "]" * 10_000 + "}"

    with pytest.raises(KnotSubmissionError, match="nesting is too deep"):
        parse_submission(nested, task)


def test_verifier_rejects_excessive_json_nesting_without_crashing_the_workflow(
    tmp_path: Path,
) -> None:
    state = _state(1)
    verifier = KnotFeedbackVerifier(
        _task(state),
        workspace=tmp_path / "workspace",
        submission_versions=tmp_path / "versions",
        round_budget=1,
        timeout_s=1,
        client=FakeReplayClient({}),
    )
    nested = '{"x":' + "[" * 10_000 + "0" + "]" * 10_000 + "}"

    result = verifier.verify(_request("evaluate", nested))

    assert result.verdict == "fail"
    assert result.details["status"] == "invalid"
    assert "nesting is too deep" in result.feedback


def test_replay_rejects_agent_state_that_differs_from_regina(tmp_path: Path) -> None:
    before, trusted_after, claimed_after = _state(2), _state(1), _state(0)
    task = _task(before)
    path = tmp_path / "candidate.json"
    write_json(path, _submission_payload(task, before, claimed_after, operation="R2_REMOVE"))

    with pytest.raises(KnotSubmissionError, match="trusted Regina replay"):
        replay_submission(
            load_submission(path, task),
            task=task,
            incumbent=before,
            client=FakeReplayClient({(before.digest, "R2_REMOVE"): trusted_after}),
            timeout_s=1,
        )


def test_replay_allows_a_bounded_temporary_increase_before_improvement(tmp_path: Path) -> None:
    states = (_state(2), _state(4), _state(3), _state(1))
    moves = (
        {
            "operation": "R2_ADD",
            "upper_arc_id": 0,
            "upper_side": 0,
            "lower_arc_id": 1,
            "lower_side": 1,
        },
        {"operation": "R1_REMOVE", "crossing_index": 0},
        {"operation": "R2_REMOVE", "crossing_index": 0},
    )
    task = _task(states[0])
    certificate = []
    transitions = {}
    for before, after, move in zip(states[:-1], states[1:], moves, strict=True):
        transitions[(before.digest, move["operation"])] = after
        certificate.append(
            {
                "move": move,
                "before_digest": before.digest,
                "after_digest": after.digest,
                "after_state": after.to_dict(),
            }
        )
    path = tmp_path / "candidate.json"
    write_json(
        path,
        {
            "schema_version": 1,
            "instance_id": task.instance_id,
            "base_digest": states[0].digest,
            "final_state": states[-1].to_dict(),
            "certificate": certificate,
            "strategy": "cross one bounded energy barrier before simplifying",
        },
    )

    replay = replay_submission(
        load_submission(path, task),
        task=task,
        incumbent=states[0],
        client=FakeReplayClient(transitions),
        timeout_s=1,
    )

    assert replay.peak_crossings == 4
    assert replay.submission.final_state.crossing_count == 1


def test_verifier_alone_retains_improvement_and_rolls_workspace_forward(tmp_path: Path) -> None:
    before, after = _state(1), _state(0)
    task = _task(before)
    workspace = tmp_path / "workspace"
    verifier = KnotFeedbackVerifier(
        task,
        workspace=workspace,
        submission_versions=tmp_path / "versions",
        round_budget=1,
        timeout_s=1,
        evidence_path=tmp_path / "evidence.json",
        client=FakeReplayClient({(before.digest, "R1_REMOVE"): after}),
    )
    write_json(
        workspace / "candidate.json",
        _submission_payload(task, before, after, operation="R1_REMOVE"),
    )

    candidate = json.dumps(_submission_payload(task, before, after, operation="R1_REMOVE"))
    evaluated = verifier.verify(_request("evaluate", candidate))
    finished = verifier.verify(_request("finish"))

    assert evaluated.verdict == "pass"
    assert evaluated.details["status"] == "improved"
    assert verifier.best == after
    assert json.loads((workspace / "incumbent.json").read_text()) == after.to_dict()
    reset = json.loads((workspace / "candidate.json").read_text())
    assert reset["base_digest"] == after.digest
    assert reset["certificate"] == []
    assert finished.verdict == "pass"
    assert finished.details["valid_replays"] == 1
    assert finished.details["invalid_rounds"] == 0
    assert "1 trusted certificate replay, 0 invalid rounds" in finished.feedback
    evidence = json.loads((tmp_path / "evidence.json").read_text())
    assert evidence["run"]["optimization_rounds"] == 1
    assert evidence["run"]["valid_replays"] == 1
    assert evidence["run"]["invalid_rounds"] == 0
    assert evidence["cases"][0]["solutions"][-1]["best"]["state"] == after.to_dict()
    assert evidence["cases"][0]["solutions"][-1]["status"] == "improved"
    assert evidence["suite"]["case_split"] == "public_demo"
    assert evidence["suite"]["public_demo_case_count"] == 1
    assert "training_case_count" not in evidence["suite"]
    assert "evaluation_case_count" not in evidence["suite"]
    assert evidence["run"]["iterations"][0]["candidate_changed"] is True
    assert "code_changed" not in evidence["run"]["iterations"][0]
    feedback = evidence["run"]["iterations"][0]["verifier_feedback"]
    assert "replayed successfully: improved" in feedback
    assert after.digest in feedback


def test_mixed_valid_and_invalid_rounds_finish_with_truthful_counts(
    tmp_path: Path,
) -> None:
    before, after = _state(1), _state(0)
    task = _task(before)
    verifier = KnotFeedbackVerifier(
        task,
        workspace=tmp_path / "workspace",
        submission_versions=tmp_path / "versions",
        round_budget=2,
        timeout_s=1,
        client=FakeReplayClient({(before.digest, "R1_REMOVE"): after}),
    )
    valid = json.dumps(_submission_payload(task, before, after, operation="R1_REMOVE"))

    assert verifier.verify(_request("evaluate", valid)).verdict == "pass"
    assert verifier.verify(_request("evaluate", "not-json")).verdict == "fail"
    finished = verifier.verify(_request("finish"))

    assert finished.verdict == "pass"
    assert finished.details["optimization_rounds"] == 2
    assert finished.details["valid_replays"] == 1
    assert finished.details["invalid_rounds"] == 1
    assert "1 trusted certificate replay, 1 invalid round" in finished.feedback


def test_invalid_submission_cannot_replace_retained_incumbent(tmp_path: Path) -> None:
    before, claimed = _state(1), _state(0)
    task = _task(before)
    workspace = tmp_path / "workspace"
    verifier = KnotFeedbackVerifier(
        task,
        workspace=workspace,
        submission_versions=tmp_path / "versions",
        round_budget=1,
        timeout_s=1,
        client=FakeReplayClient({(before.digest, "R1_REMOVE"): before}),
    )
    write_json(
        workspace / "candidate.json",
        _submission_payload(task, before, claimed, operation="R1_REMOVE"),
    )

    candidate = json.dumps(_submission_payload(task, before, claimed, operation="R1_REMOVE"))
    result = verifier.verify(_request("evaluate", candidate))
    finished = verifier.verify(_request("finish"))

    assert result.verdict == "fail"
    assert result.details["status"] == "invalid"
    assert verifier.best == before
    assert "trusted Regina replay" in result.feedback
    assert finished.verdict == "fail"
    assert finished.details["valid_replays"] == 0
    assert finished.details["invalid_rounds"] == 1
    assert "0 trusted certificate replays, 1 invalid round" in finished.feedback


def test_valid_regression_is_scored_but_cannot_replace_incumbent(tmp_path: Path) -> None:
    incumbent, regressed = _state(1), _state(2)
    task = _task(incumbent)
    workspace = tmp_path / "workspace"
    verifier = KnotFeedbackVerifier(
        task,
        workspace=workspace,
        submission_versions=tmp_path / "versions",
        round_budget=1,
        timeout_s=1,
        client=FakeReplayClient({(incumbent.digest, "R1_ADD"): regressed}),
    )
    payload = _submission_payload(task, incumbent, regressed, operation="R1_ADD")
    payload["certificate"][0]["move"] = {
        "operation": "R1_ADD",
        "arc_id": 0,
        "side": 0,
        "sign": 1,
    }

    result = verifier.verify(_request("evaluate", json.dumps(payload)))

    assert result.verdict == "pass"
    assert result.details["status"] == "regressed"
    assert verifier.best == incumbent


def test_submission_schema_rejects_agent_owned_acceptance_field(tmp_path: Path) -> None:
    state = _state(1)
    task = _task(state)
    payload = submission_template(task, state)
    payload["accepted"] = True
    path = tmp_path / "candidate.json"
    write_json(path, payload)

    with pytest.raises(KnotSubmissionError, match="fields must be exactly"):
        load_submission(path, task)


def test_real_regina_replays_the_published_monster_certificate(tmp_path: Path) -> None:
    regina = pytest.importorskip("regina", reason="requires the optional math-regina extra")
    link = regina.ExampleLink.monster()
    initial = KnotState.build(
        [list(crossing) for crossing in link.pdData()],
        zero_crossing_components=int(link.countTrivialComponents()),
        component_count=int(link.countComponents()),
    )
    task = KnotTask("monster", "simplify", initial, 16, 2)
    client = ReginaProcessClient()
    moves = (
        {"operation": "R3", "crossing_index": 3, "side": 0},
        {"operation": "R2_REMOVE", "crossing_index": 7},
        {"operation": "R3", "crossing_index": 3, "side": 1},
        {"operation": "R2_REMOVE", "crossing_index": 5},
        {"operation": "R3", "crossing_index": 0, "side": 0},
        {"operation": "R1_REMOVE", "crossing_index": 3},
        {"operation": "R2_REMOVE", "crossing_index": 2},
        {"operation": "R2_REMOVE", "crossing_index": 0},
        {"operation": "R1_REMOVE", "crossing_index": 0},
    )
    current = initial
    records = []
    for move in moves:
        result = client.invoke(
            {
                "action": "apply",
                "state": current.to_dict(),
                "move": move,
                "max_temporary_crossing_increase": 2,
            },
            timeout_s=30,
        )
        after = KnotState.from_mapping(result["after_state"])
        records.append(
            {
                "move": move,
                "before_digest": current.digest,
                "after_digest": after.digest,
                "after_state": after.to_dict(),
            }
        )
        current = after
    path = tmp_path / "candidate.json"
    write_json(
        path,
        {
            "schema_version": 1,
            "instance_id": task.instance_id,
            "base_digest": initial.digest,
            "final_state": current.to_dict(),
            "certificate": records,
            "strategy": "deterministic Regina smoke certificate",
        },
    )

    replay = replay_submission(
        load_submission(path, task),
        task=task,
        incumbent=initial,
        client=client,
        timeout_s=30,
    )

    assert replay.submission.final_state.crossing_count == 0
