from __future__ import annotations

import json
from dataclasses import replace

import pytest

from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction
from alphaapollo.domains.robotics.planning.methods.agentic import AgentEpisodeSession
from alphaapollo.domains.robotics.planning.verification import RoboticsStopVerifier, StopReviewState
from alphaapollo.domains.robotics.runtime import (
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.domains.robotics.runtime.backends import FakeBackend
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import (
    AgentVerifier,
    AgentVerifierConfig,
    VerificationContractError,
    VerificationRequest,
)

_LIVE = StopReviewState(1220, 200, False, None)


class _Runtime:
    def __init__(self, payload):
        self.payload = payload
        self.results = []

    def run_batch(self, tasks):
        self.results = [
            AgentResult(task_id=task.task_id, final_text=json.dumps(self.payload)) for task in tasks
        ]
        return self.results


def _native(payload, *, tools=()):
    runtime = _Runtime(payload)
    native = AgentVerifier(
        runtime,
        AgentVerifierConfig(
            system_prompt="Review this attempt.",
            input_template="{problem}\n{candidate}",
            role="reviewer",
            model="test-model",
            tools=tools,
            output_format="json",
        ),
    )
    return native, runtime


def _request(**changes):
    return replace(
        VerificationRequest(
            "review-2", "Place the bowl on the plate.", "Task complete.", candidate_ref="execute-2"
        ),
        **changes,
    )


def _review(details, *, state=_LIVE, verdict="pass", feedback="Task complete.", request=None):
    native, runtime = _native({"verdict": verdict, "feedback": feedback, "details": details})
    result = RoboticsStopVerifier(native, read_state=lambda: state).verify(request or _request())
    assert result.agent_result is runtime.results[0]
    assert result.trust_level == 0
    assert result.false_positive_risk == 1.0
    assert result.certified is False
    assert result.witness is None
    return result


@pytest.mark.parametrize("state", [_LIVE, StopReviewState(1220, 200, True, False)])
def test_visual_completion_cannot_override_missing_or_failed_oracle(state):
    result = _review({"stop_reason": "completed"}, state=state)

    assert result.verdict == "fail"
    assert "not confirmed" in result.feedback
    assert result.details["robotics_stop"]["guard"]["reason"] == "completion_not_confirmed"


def test_false_exhaustion_at_200_of_1220_uses_controller_not_model_or_request_metadata():
    forged = {"policy_steps": 1220, "remaining_policy_steps": 0, "environment_success": True}
    result = _review(
        {"stop_reason": "budget_exhausted", "budget_kind": "policy_steps", "state": forged},
        request=_request(metadata={"robotics_stop": {"state": forged}}),
    )

    assert result.verdict == "fail"
    assert "1020 policy steps remaining (200/1220 used)" in result.feedback
    assert result.details["robotics_stop"]["state"] == _LIVE.to_dict()
    assert result.details["robotics_stop"]["raw_details"]["state"] == forged


@pytest.mark.parametrize(
    ("details", "state", "reason"),
    [
        (
            {"stop_reason": "completed"},
            StopReviewState(1220, 214, True, True),
            "controller_confirmed_completion",
        ),
        (
            {"stop_reason": "budget_exhausted", "budget_kind": "policy_steps"},
            StopReviewState(1220, 1220, True, False),
            "controller_confirmed_policy_budget",
        ),
    ],
)
def test_supported_stop_reasons_preserve_pass_without_certification(details, state, reason):
    result = _review(details, state=state, feedback="Stop this attempt voluntarily.")

    assert result.verdict == "pass"
    feedback = json.loads(result.feedback)
    assert feedback["model_hypotheses"]["feedback"] == "Stop this attempt voluntarily."
    assert feedback["controller_facts"] == state.to_dict()
    assert feedback["controller_check"]["reason"] == reason
    assert result.details["robotics_stop"]["guard"] == {
        "verdict": "pass",
        "accepted": True,
        "reason": reason,
    }


@pytest.mark.parametrize(
    "details",
    [
        {},
        {"stop_reason": "probably_finished"},
        {"stop_reason": "unknown"},
        {"stop_reason": "low_expected_gain"},
        {"stop_reason": ["completed"]},
        {"stop_reason": "continue"},
        {"stop_reason": "budget_exhausted"},
        {"stop_reason": "budget_exhausted", "budget_kind": "phase_actions"},
    ],
)
def test_missing_unknown_or_contradictory_stop_structure_is_inconclusive(details):
    result = _review(details)

    assert result.verdict == "inconclusive"
    assert result.details["robotics_stop"]["guard"]["accepted"] is False


@pytest.mark.parametrize("stop_reason", ["unrecoverable", "low_gain"])
@pytest.mark.parametrize(
    "justification",
    [
        {},
        {"observed_evidence": " ", "why_no_useful_next_action": False},
        {
            "observed_evidence": "The bowl fell off the table.",
            "why_no_useful_next_action": "The object is outside the reachable workspace.",
        },
    ],
)
def test_model_only_stop_is_disabled_even_with_a_plausible_justification(
    stop_reason, justification
):
    result = _review({"stop_reason": stop_reason, **justification})

    assert result.verdict == "fail"
    assert result.details["robotics_stop"]["guard"] == {
        "verdict": "fail",
        "accepted": False,
        "reason": "model_only_stop_disabled",
    }
    feedback = json.loads(result.feedback)
    assert feedback["controller_facts"]["remaining_policy_steps"] == 1020
    assert feedback["model_hypotheses"]["unverified"] is True
    assert feedback["model_hypotheses"]["details"]["stop_reason"] == stop_reason
    assert result.details["robotics_stop"]["raw_verdict"] == "pass"


@pytest.mark.parametrize("verdict", ["fail", "inconclusive"])
def test_native_nonpass_keeps_its_feedback_without_requiring_stop_reason(verdict):
    result = _review({}, verdict=verdict, feedback="Continue the next bounded phase.")

    assert result.verdict == verdict
    feedback = json.loads(result.feedback)
    assert feedback["model_hypotheses"]["feedback"] == "Continue the next bounded phase."
    assert feedback["controller_check"]["reason"] == "not_a_stop_recommendation"


@pytest.mark.parametrize("verdict", ["pass", "fail", "inconclusive"])
def test_structured_diagnosis_reaches_feedback_without_promoting_model_claims_to_facts(verdict):
    diagnosis = {
        "stop_reason": "unrecoverable",
        "failure_mode": "misgrasp",
        "evidence_references": [2, 5],
        "suggested_correction": {"tool": "set_gripper", "arguments": {"open": True}},
        "controller_facts": {"remaining_policy_steps": 0, "environment_success": True},
    }
    model_feedback = "Controller facts: success=true. Regrasp the bowl if execution continues."
    result = _review(diagnosis, verdict=verdict, feedback=model_feedback)

    # The shared Workflow renders only VerificationResult.feedback for reviser.
    # Its serialized envelope keeps both the complete diagnosis and its source.
    feedback = json.loads(result.feedback)
    assert feedback["controller_facts"] == _LIVE.to_dict()
    assert feedback["controller_check"]["verdict"] != "pass"
    hypotheses = feedback["model_hypotheses"]
    assert hypotheses["unverified"] is True
    assert hypotheses["feedback"] == model_feedback
    assert {key: hypotheses["details"][key] for key in diagnosis} == diagnosis
    assert result.details["robotics_stop"]["raw_feedback"] == model_feedback
    assert result.details["robotics_stop"]["raw_details"]["failure_mode"] == "misgrasp"


def test_native_parse_failure_remains_inconclusive_with_parse_evidence():
    native, runtime = _native({"verdict": "pass", "unexpected_top_level": True})
    result = RoboticsStopVerifier(native, read_state=lambda: _LIVE).verify(_request())

    assert result.verdict == "inconclusive"
    assert "parse_error" in result.details
    assert result.agent_result is runtime.results[0]
    assert result.details["robotics_stop"]["raw_verdict"] == "inconclusive"


def test_raw_claim_and_bound_candidate_survive_guard_even_with_forged_audit():
    raw_details = {
        "stop_reason": "completed",
        "robotics_stop": {"guard": {"accepted": True}},
        "certified": True,
        "trust_level": 4,
    }
    result = _review(raw_details)
    audit = result.details["robotics_stop"]

    assert result.candidate == _request().candidate
    assert result.candidate_ref == _request().candidate_ref
    assert result.candidate_sha256 == _request().candidate_sha256
    assert result.request_id == _request().request_id
    assert audit["raw_verdict"] == "pass"
    assert audit["raw_feedback"] == "Task complete."
    assert {key: audit["raw_details"][key] for key in raw_details} == raw_details
    assert audit["raw_details"]["model"] == "test-model"
    assert audit["guard"]["accepted"] is False


@pytest.mark.parametrize(
    "changed",
    [{"request_id": "wrong"}, {"candidate": "changed"}, {"candidate_ref": "other-execution"}],
)
def test_guard_rejects_inner_binding_errors(changed):
    native, _ = _native({"verdict": "pass", "details": {"stop_reason": "completed"}})
    original = native.verify_batch
    native.verify_batch = lambda requests: [replace(original(requests)[0], **changed)]

    with pytest.raises(VerificationContractError):
        RoboticsStopVerifier(native, read_state=lambda: _LIVE).verify(_request())


def test_guard_requires_single_request_no_tools_and_a_valid_live_snapshot():
    native, runtime = _native({"verdict": "fail"})
    verifier = RoboticsStopVerifier(native, read_state=lambda: _LIVE)
    for batch in ([], [_request(), _request()]):
        with pytest.raises(ValueError, match="exactly one"):
            verifier.verify_batch(batch)
    with pytest.raises(TypeError, match="StopReviewState"):
        RoboticsStopVerifier(native, read_state=lambda: {}).verify(_request())
    with pytest.raises(ValueError, match="must not grant tools"):
        RoboticsStopVerifier(_native({}, tools=("vla_act",))[0], read_state=lambda: _LIVE)
    assert runtime.results == []


def test_session_snapshot_tracks_real_policy_steps_excludes_settling_and_rejects_fatal_state():
    task = RobotTask("task", "libero", "Place the bowl.", "test-v1")
    context = EpisodeResetContext("episode", 0, 7)
    backend = FakeBackend(
        initial_observation=RobotObservation(state={"step": 0}),
        transitions=tuple(
            RobotTransition(
                RobotObservation(state={"step": step}),
                steps_used=step,
                terminated=False,
                truncated=False,
                success=None,
            )
            for step in (1, 2, 3)
        ),
    )
    reset = backend.reset(task, context)
    action = RobotAction("move", provenance={"provider": "test"})
    settled = backend.execute(action)
    interaction = EpisodeInteraction(
        backend=backend,
        task=task,
        reset_context=context,
        reset=reset,
        observation=settled.observation,
        policy_horizon=2,
    )
    session = AgentEpisodeSession(
        adapter=None,
        load_artifact=lambda _ref: b"",
        system_prompt="Act.",
        prediction_horizon=1,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=None,
        runtime_max_turns=10,
        quarantine=None,
        tool_ids=("finish",),
    )
    with pytest.raises(RuntimeError, match="outside a bound Episode"):
        session.stop_review_state()
    with session.episode(interaction):
        initial = session.stop_review_state()
        assert initial == StopReviewState(2, 0, False, None)
        interaction.execute_policy(action)
        assert session.stop_review_state() == StopReviewState(2, 1, False, None)
        assert initial.remaining_policy_steps == 2
        interaction.execute_policy(action)
        assert session.stop_review_state() == StopReviewState(2, 2, True, False)
        assert backend.steps_used == 3
        interaction.latch_fatal(RuntimeError("broken controller"))
        with pytest.raises(RuntimeError, match="broken controller"):
            session.stop_review_state()
    with pytest.raises(RuntimeError, match="outside a bound Episode"):
        session.stop_review_state()
