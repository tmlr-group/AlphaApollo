"""Protocol tool checks precede charging and survive publication failures."""

import json

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.bio import (
    CORE_BIO_TOOL_IDS,
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
)
from alphaapollo.common.execution.tools.bio.research_protocol import (
    RESEARCH_TOOL_IDS,
    ResearchJournal,
)
from examples.bio.adaptive_vc import AdaptiveVCBudget, AdaptiveVCBudgetLedger


def _setup(tmp_path, *, limit=20, extra_tools=()):
    journal = ResearchJournal(tmp_path / "research-rounds.json")
    journal.initialize("run")
    binding = journal.open_round("run", max_tool_calls=limit)
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "inference.json",
        budget=AdaptiveVCBudget(24, 3, 24, (1, 2, 3)),
        candidates=("G1",),
        cells_per_candidate=8,
    )
    ledger.initialize()
    store = ArtifactStore(tmp_path / "artifacts")
    basal = store.ref(store.put(b"{}", type_="application/json", created_by="test"))
    matrix = store.ref(store.put(b"matrix", type_=PREDICTED_CELLS_ARTIFACT_TYPE, created_by="test"))

    def predictor(**kwargs):
        call_id = kwargs["request"].call_id
        ledger.reserve(call_id, kwargs["candidate_ids"])
        ledger.complete(
            call_id,
            effects={"G1": 0.123456789},
            predicted_cells_artifact_id=matrix.id,
            evidence_artifact_id="receipt",
            elapsed_ms=1,
        )
        return StatePrediction(data={"effects": {"G1": 0.123456789}}, predicted_cells=matrix)

    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=predictor,
        benchmark_validator=lambda **_: {},
        state_revision="state",
        benchmark_revision="benchmark",
        frozen_candidate_ids=("G1",),
        state_basal_artifact=basal,
        allowed_tool_ids=("state_predict", *RESEARCH_TOOL_IDS, *extra_tools),
        research_journal=journal,
        research_binding=binding,
    )
    return executor, journal, binding, ledger


def _call(executor, tool, args, index):
    return executor.execute(
        ToolRequest(call_id=f"call-{index}", tool_id=tool, source="test", arguments=args),
        ExecutionContext(session_id="run"),
    )


def _plan(executor, index=1):
    return _call(
        executor,
        "record_experiment_plan",
        {
            "hypothesis": "G1 changes expression",
            "candidate_ids": ["G1"],
            "predicted_observation": "G1 effect is positive",
            "falsification_condition": "G1 effect is nonpositive",
        },
        index,
    )


def test_plan_and_interpretation_are_task_bound_and_canonical(tmp_path):
    executor, journal, binding, ledger = _setup(tmp_path)
    assert not set(RESEARCH_TOOL_IDS) & set(CORE_BIO_TOOL_IDS)
    assert tuple(spec.tool_id for spec in executor.catalog.list_specs()) == (
        *RESEARCH_TOOL_IDS,
        "state_predict",
    )
    assert _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 0).exit_code != 0
    assert ledger.snapshot()["calls"] == []
    assert _plan(executor).exit_code == 0
    assert _plan(executor, 2).exit_code != 0
    response = _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 3)
    assert response.exit_code == 0
    manifest = json.loads(response.stdout)["result"]["response_manifest_artifact_id"]
    assert _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 4).exit_code != 0
    args = {
        "interpretation": "G1 changed",
        "claims": [{"candidate_id": "G1", "response_artifact_id": manifest, "value": 0.123457}],
    }
    assert _call(executor, "record_experiment_interpretation", args, 5).exit_code != 0
    assert journal.public_records()[0]["phase"] == "observed"
    args["claims"][0]["value"] = 0.123456789
    assert _call(executor, "record_experiment_interpretation", args, 6).exit_code == 0
    journal.close_round(binding)
    assert len(ledger.snapshot()["calls"]) == 1
    assert ledger.snapshot()["budget"]["used_candidate_cells"] == 8


def test_failed_publication_retains_charge_and_incomplete_state(tmp_path, monkeypatch):
    executor, journal, _, ledger = _setup(tmp_path)
    assert _plan(executor).exit_code == 0

    def fail(*args, **kwargs):
        raise OSError("private storage path must not leak")

    monkeypatch.setattr(executor, "_store_result", fail)
    response = _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 2)
    assert response.exit_code != 0 and "private storage" not in response.stderr
    assert ledger.snapshot()["calls"][0]["status"] == "completed"
    assert ledger.snapshot()["budget"]["used_candidate_cells"] == 8
    assert journal.public_records()[0]["phase"] == "incomplete"
    assert _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 3).exit_code != 0
    assert len(ledger.snapshot()["calls"]) == 1


def test_invalid_arguments_count_toward_tool_budget_without_vc_charge(tmp_path):
    executor, journal, _, ledger = _setup(tmp_path, limit=3)
    for index in range(4):
        assert _call(executor, "record_experiment_plan", {}, index).exit_code != 0
    assert journal.public_records()[0]["tool_attempts"] == 3
    assert ledger.snapshot()["calls"] == []


def test_analysis_attempts_share_budget_and_cannot_add_state_calls(tmp_path):
    executor, journal, _, ledger = _setup(tmp_path, limit=3, extra_tools=("response_analyze",))
    assert _plan(executor).exit_code == 0
    response = _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 2)
    manifest = json.loads(response.stdout)["result"]["response_manifest_artifact_id"]
    assert _call(executor, "response_analyze", {"response_artifact_id": manifest}, 3).exit_code == 0
    assert _call(executor, "response_analyze", {"response_artifact_id": manifest}, 4).exit_code != 0
    assert _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 5).exit_code != 0
    assert journal.public_records()[0]["tool_attempts"] == 3
    assert len(ledger.snapshot()["calls"]) == 1


def test_stale_executor_cannot_charge_next_round(tmp_path):
    executor, journal, binding, ledger = _setup(tmp_path)
    assert _plan(executor).exit_code == 0
    response = _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 2)
    manifest = json.loads(response.stdout)["result"]["response_manifest_artifact_id"]
    assert (
        _call(
            executor,
            "record_experiment_interpretation",
            {
                "interpretation": "positive",
                "claims": [
                    {"candidate_id": "G1", "response_artifact_id": manifest, "value": 0.123456789}
                ],
            },
            3,
        ).exit_code
        == 0
    )
    journal.close_round(binding)
    journal.open_round("run", max_tool_calls=20)
    assert _plan(executor, 4).exit_code != 0
    assert _call(executor, "state_predict", {"candidate_ids": ["G1"]}, 5).exit_code != 0
    assert len(ledger.snapshot()["calls"]) == 1
