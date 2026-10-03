"""Research tool journal identity, concurrency and exact-value checks."""

import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from pydantic import ValidationError

from alphaapollo.common.execution.tools.bio.research_protocol import (
    ExperimentInterpretation,
    ExperimentPlan,
    ObservationClaim,
    ResearchJournal,
    ResearchProtocolConfig,
)


def _claim_in_process(arguments):
    path, binding, index = arguments
    try:
        ResearchJournal(path).claim(binding, f"process-{index}", ["G1", "G2"])
        return True
    except ValueError:
        return False


def _planned(tmp_path, *, limit=20):
    journal = ResearchJournal(tmp_path / "research-rounds.json")
    journal.initialize("run")
    binding = journal.open_round("run", max_tool_calls=limit)
    plan = ExperimentPlan(
        hypothesis="G1 changes expression",
        candidate_ids=["G1", "G2"],
        predicted_observation="G1 effect exceeds G2",
        falsification_condition="G2 exceeds G1",
    )
    journal.plan(binding, plan, candidates=["G1", "G2"])
    return journal, binding, plan


def _observed(tmp_path):
    journal, binding, plan = _planned(tmp_path)
    journal.claim(binding, "state", plan.candidate_ids)
    journal.observe(
        binding,
        "state",
        artifact_id="response",
        effects={"G1": 0.123456789, "G2": -2},
        evidence_refs=["matrix", "receipt"],
    )
    return journal, binding


def test_binding_plan_and_order_are_immutable(tmp_path):
    journal, binding, plan = _planned(tmp_path)
    for invalid in (
        replace(binding, run_id="other"),
        replace(binding, round_id=2),
        replace(binding, nonce="wrong"),
    ):
        with pytest.raises(ValueError, match="binding"):
            journal.claim(invalid, "state", plan.candidate_ids)
    with pytest.raises(ValueError, match="awaiting_plan"):
        journal.plan(binding, plan, candidates=plan.candidate_ids)
    with pytest.raises(ValueError, match="ordered"):
        journal.claim(binding, "state", list(reversed(plan.candidate_ids)))
    assert journal.public_records()[0]["phase"] == "planned"


def test_only_one_concurrent_execution_claim_succeeds(tmp_path):
    journal, binding, plan = _planned(tmp_path)

    def claim(index):
        try:
            ResearchJournal(journal.path).claim(binding, f"state-{index}", plan.candidate_ids)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(claim, range(8))) == 1


def test_independent_processes_share_the_execution_lock(tmp_path):
    journal, binding, _ = _planned(tmp_path)
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        assert sum(pool.map(_claim_in_process, [(journal.path, binding, i) for i in range(8)])) == 1


@pytest.mark.parametrize(
    "candidate,artifact,value",
    [
        ("G3", "response", 0.123456789),
        ("G1", "other", 0.123456789),
        ("G1", "response", 0.123457),
        ("G1", "response", -0.123456789),
    ],
)
def test_invalid_claims_leave_round_observed_and_can_be_corrected(
    tmp_path, candidate, artifact, value
):
    journal, binding = _observed(tmp_path)
    invalid = ExperimentInterpretation(
        interpretation="changed",
        claims=[
            ObservationClaim(candidate_id=candidate, response_artifact_id=artifact, value=value)
        ],
    )
    with pytest.raises(ValueError, match="exact value"):
        journal.interpret(binding, invalid)
    assert journal.public_records()[0]["phase"] == "observed"
    journal.interpret(
        binding,
        ExperimentInterpretation(
            interpretation="changed",
            claims=[
                ObservationClaim(
                    candidate_id="G1", response_artifact_id="response", value=0.123456789
                )
            ],
        ),
    )
    journal.close_round(binding)
    next_binding = journal.open_round("run", max_tool_calls=20)
    with pytest.raises(ValueError, match="binding"):
        journal.count_attempt(binding)
    assert next_binding.round_id == 2
    public = json.dumps(journal.public_records())
    assert binding.nonce not in public and "nonce" not in public and "state_call_id" not in public
    assert journal.path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("value", [True, "0.1", float("nan"), float("inf")])
def test_non_numeric_and_nonfinite_claims_are_rejected(value):
    with pytest.raises(ValidationError):
        ObservationClaim(candidate_id="G1", response_artifact_id="response", value=value)


def test_duplicate_or_empty_claims_and_excessive_history_are_rejected(tmp_path):
    journal, binding = _observed(tmp_path)
    claim = ObservationClaim(candidate_id="G1", response_artifact_id="response", value=0.123456789)
    with pytest.raises(ValueError, match="distinct"):
        journal.interpret(
            binding, ExperimentInterpretation(interpretation="changed", claims=[claim, claim])
        )
    with pytest.raises(ValidationError):
        ExperimentInterpretation(interpretation="changed", claims=[])
    oversized = ResearchJournal(tmp_path / "oversized.json")
    oversized.initialize("oversized")
    large_binding = oversized.open_round("oversized", max_tool_calls=20)
    with pytest.raises(ValueError, match="byte limit"):
        oversized.plan(
            large_binding,
            ExperimentPlan(
                hypothesis="x",
                candidate_ids=["G" * 17000],
                predicted_observation="x",
                falsification_condition="x",
            ),
            candidates=["G" * 17000],
        )


def test_configured_tool_budget_never_changes_inference_state(tmp_path):
    journal, binding, _ = _planned(tmp_path, limit=3)
    for _ in range(3):
        journal.count_attempt(binding)
    with pytest.raises(ValueError, match="exhausted"):
        journal.count_attempt(binding)
    assert journal.public_records()[0]["tool_attempts"] == 3
    assert journal.public_records()[0]["phase"] == "planned"
    assert ResearchProtocolConfig().max_tool_calls_per_inference == 20
    for value in (True, 0, 2, 1001):
        with pytest.raises(ValidationError):
            ResearchProtocolConfig(max_tool_calls_per_inference=value)


def test_notebook_limit_rejects_updates_without_truncating_history(tmp_path):
    journal = ResearchJournal(tmp_path / "research-rounds.json")
    journal.initialize("run")
    for _ in range(30):
        previous = journal.path.read_bytes()
        try:
            binding = journal.open_round("run", max_tool_calls=20)
            plan = ExperimentPlan(
                hypothesis="x" * 2000,
                candidate_ids=["G1"],
                predicted_observation="x" * 2000,
                falsification_condition="x" * 2000,
            )
            journal.plan(binding, plan, candidates=["G1"])
            journal.claim(binding, "state", ["G1"])
            journal.observe(
                binding, "state", artifact_id="response", effects={"G1": 1}, evidence_refs=[]
            )
            journal.interpret(
                binding,
                ExperimentInterpretation(
                    interpretation="x" * 2000,
                    claims=[
                        ObservationClaim(
                            candidate_id="G1", response_artifact_id="response", value=1
                        )
                    ],
                ),
            )
            journal.close_round(binding)
        except ValueError as exc:
            assert "byte limit" in str(exc)
            retained = journal.path.read_bytes()
            assert len(retained) <= 128 * 1024
            assert len(json.loads(retained)["rounds"]) >= len(json.loads(previous)["rounds"])
            assert (
                json.loads(retained)["rounds"][: len(json.loads(previous)["rounds"])]
                == json.loads(previous)["rounds"]
            )
            break
    else:
        pytest.fail("notebook byte limit was not enforced")
