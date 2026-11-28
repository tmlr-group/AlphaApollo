"""Budget contracts for adaptive STATE evidence acquisition."""

from __future__ import annotations

import fcntl
import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest
from alphadiana.data_preprocess.bio import CONTROL, DATASET_ID, PreparedGeneDiscovery
from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping
from alphadiana.scorer.bio import load_packaged_bio_grading_config

from alphaapollo.domains.bio.runtime.evolution import RankingStrategy, RevisionEvaluation
from alphaapollo.domains.bio.tools import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    StateBudgetExhausted,
    StatePrediction,
)
from alphaapollo.tool_execution import ExecutionContext, ToolRequest
from alphaapollo.workflows.config import ConfigError
from examples.bio import adaptive_vc, gene_discovery
from examples.bio.adaptive_vc import (
    AdaptiveVCBudget,
    AdaptiveVCBudgetLedger,
    create_adaptive_state_executor,
)
from examples.bio.agent import AgentProposalTrace, AgentToolEvidence
from examples.bio.gene_discovery import _adaptive_round_records


def _ledger(tmp_path, *, total: int = 32, per_candidate: int = 16):
    budget = AdaptiveVCBudget(
        total_candidate_cells=total,
        max_state_calls=3,
        max_cells_per_candidate=per_candidate,
        seed_schedule=(42, 43, 44),
    )
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json",
        budget=budget,
        candidates=("G1", "G2"),
        cells_per_candidate=8,
    )
    ledger.initialize()
    return ledger


@pytest.mark.parametrize("fail", [False, True])
def test_ledger_lock_is_exclusive_and_released_on_exit(tmp_path, fail) -> None:
    ledger = _ledger(tmp_path)
    with ledger._lock_path.open("a+") as probe:
        with pytest.raises(ValueError, match="locked operation failed") if fail else nullcontext():
            with ledger._locked():
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                if fail:
                    raise ValueError("locked operation failed")
        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe.fileno(), fcntl.LOCK_UN)


def test_ledger_accumulates_seeded_effect_evidence_and_cells(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    first = ledger.reserve("scout", ("G1", "G2"))
    ledger.complete(
        "scout",
        effects={"G1": 1.0, "G2": 3.0},
        predicted_cells_artifact_id="matrix-1",
        evidence_artifact_id="evidence-1",
        elapsed_ms=10,
    )
    second = ledger.reserve("focused", ("G1",))
    snapshot = ledger.complete(
        "focused",
        effects={"G1": 3.0},
        predicted_cells_artifact_id="matrix-2",
        evidence_artifact_id="evidence-2",
        elapsed_ms=20,
    )

    assert (first["seed"], second["seed"]) == (42, 43)
    assert snapshot["evidence"]["G1"] == {
        "effect_mean": 2.0,
        "effect_std": 1.0,
        "observations": 2,
        "sampled_cells": 16,
    }
    assert snapshot["budget"]["used_candidate_cells"] == 24
    assert snapshot["budget"]["remaining_candidate_cells"] == 8


def test_ledger_charges_failed_calls_and_blocks_budget_overrun(tmp_path) -> None:
    ledger = _ledger(tmp_path, total=24, per_candidate=8)
    ledger.reserve("scout", ("G1", "G2"))
    ledger.fail("scout")

    with pytest.raises(StateBudgetExhausted, match="per-candidate"):
        ledger.reserve("retry", ("G1",))
    assert ledger.snapshot()["budget"]["used_candidate_cells"] == 16


def test_ledger_records_a_bounded_sandbox_failure_diagnostic(tmp_path) -> None:
    ledger = _ledger(tmp_path)
    ledger.reserve("scout", ("G1",))
    ledger.fail(
        "scout",
        error={"sandbox_code": "backend_failure", "diagnostic": "crun: hook failed"},
    )

    call = ledger.snapshot()["calls"][0]
    assert call["status"] == "failed"
    assert call["error"] == {"sandbox_code": "backend_failure", "diagnostic": "crun: hook failed"}


def test_adaptive_executor_surfaces_and_records_a_sandbox_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alphaapollo.domains.bio.tools.sandbox_diagnostics import BioSandboxFailure

    class FailingSandboxedVCPredictor:
        def __init__(self, *, artifact_store, basal_path, **_):
            self.basal_artifact = artifact_store.ref(
                artifact_store.put_file(
                    basal_path, type_="application/x-anndata+h5ad", created_by="test"
                )
            )

        def __call__(self, **_):
            raise BioSandboxFailure(
                "STATE sandbox inference failed",
                code="backend_failure",
                diagnostic="PodmanBackendError: crun: error executing hook /usr/bin/hook",
            )

    monkeypatch.setattr(adaptive_vc, "SandboxedVCPredictor", FailingSandboxedVCPredictor)
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    basal.write_bytes(b"basal")
    candidates.write_text("perturbation\tnum_cells\nG1\t8\nG2\t8\n", encoding="utf-8")
    ledger = _ledger(tmp_path)
    executor = create_adaptive_state_executor(
        {
            "candidates": ["G1", "G2"],
            "basal_path": str(basal),
            "candidate_tsv": str(candidates),
            "binding_path": str(
                Path(__file__).resolve().parents[4]
                / "alphaapollo/configs/domains/bio/state/models/state-fewshot-k562.yaml"
            ),
            "gpu": "6",
            "cells_per_candidate": 8,
            "artifact_store": str(tmp_path / "artifacts"),
            "budget_ledger": str(ledger.path),
            "budget": {
                "total_candidate_cells": 32,
                "max_state_calls": 3,
                "max_cells_per_candidate": 16,
                "seed_schedule": [42, 43, 44],
            },
        }
    )

    response = executor.execute(
        ToolRequest(call_id="scout", tool_id="state_predict", arguments={"candidate_ids": ["G1"]}),
        ExecutionContext(session_id="test"),
    )

    details = {
        "sandbox_code": "backend_failure",
        "diagnostic": "PodmanBackendError: crun: error executing hook /usr/bin/hook",
    }
    assert response.exit_code == 1
    assert json.loads(response.stderr) == {"error": {"code": "backend_failure", "details": details}}
    call = ledger.snapshot()["calls"][0]
    assert call["status"] == "failed"
    assert call["error"] == details


def test_budget_requires_one_unique_seed_per_call() -> None:
    with pytest.raises(ValueError, match="unique"):
        AdaptiveVCBudget(
            total_candidate_cells=16,
            max_state_calls=2,
            max_cells_per_candidate=8,
            seed_schedule=(42, 42),
        )


@pytest.fixture
def patch_state_predictor(monkeypatch):
    class FakeSandboxedVCPredictor:
        def __init__(self, *, artifact_store, basal_path, seed, **_):
            self._store = artifact_store
            self._seed = seed
            self.basal_artifact = self._store.ref(
                self._store.put_file(
                    basal_path,
                    type_="application/x-anndata+h5ad",
                    created_by="test",
                )
            )

        def __call__(self, *, candidate_ids, **_):
            matrix = self._store.ref(
                self._store.put(
                    b"matrix",
                    type_=PREDICTED_CELLS_ARTIFACT_TYPE,
                    created_by="test",
                )
            )
            evidence = self._store.ref(
                self._store.put(b"{}", type_="application/json", created_by="test")
            )
            digest = f"sha256:{'a' * 64}"
            return StatePrediction(
                data={"effects": {gene: float(self._seed) for gene in candidate_ids}},
                predicted_cells=matrix,
                sandbox_receipt={
                    "image_digest": digest,
                    "policy_digest": digest,
                    "request_digest": digest,
                    "output_digest": digest,
                    "exit_code": 0,
                    "timed_out": False,
                    "duration_ms": 7,
                    "cost_usd": None,
                    "cost_unavailable": True,
                },
                sandbox_evidence_artifact=evidence,
            )

    monkeypatch.setattr(adaptive_vc, "SandboxedVCPredictor", FakeSandboxedVCPredictor)


@pytest.mark.parametrize("target_scoring", [False, True])
def test_adaptive_executor_charges_the_real_state_predictor_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_scoring: bool, patch_state_predictor
) -> None:
    store_path = tmp_path / "artifacts"
    basal = tmp_path / "basal.h5ad"
    candidates = tmp_path / "candidates.tsv"
    basal.write_bytes(b"basal")
    candidates.write_text("perturbation\tnum_cells\nG1\t8\nG2\t8\n", encoding="utf-8")
    budget = AdaptiveVCBudget(32, 2, 16, (42, 43))
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json",
        budget=budget,
        candidates=("G1", "G2"),
        cells_per_candidate=8,
    )
    ledger.initialize()

    binding = (
        Path(__file__).resolve().parents[4]
        / "alphaapollo/configs/domains/bio/state/models/state-fewshot-k562.yaml"
    )
    target_mapping = None
    if target_scoring:
        from alphadiana.data_preprocess.bio import target_scoring as scoring

        target_mapping = {
            "phenotype": "target",
            "checkpoint_sha256": adaptive_vc.load_state_model_binding(binding).checkpoint_sha256,
        }
        target_mapping["digest"] = hashlib.sha256(
            json.dumps(
                target_mapping, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        monkeypatch.setattr(
            scoring, "score_matrix", lambda *args, **kwargs: {"G1": -3.0, "G2": 1.0}
        )
    executor = create_adaptive_state_executor(
        {
            "target_mapping": target_mapping,
            "candidates": ["G1", "G2"],
            "basal_path": str(basal),
            "candidate_tsv": str(candidates),
            "binding_path": str(binding),
            "gpu": "6",
            "cells_per_candidate": 8,
            "artifact_store": str(store_path),
            "budget_ledger": str(ledger.path),
            "budget": {
                "total_candidate_cells": 32,
                "max_state_calls": 2,
                "max_cells_per_candidate": 16,
                "seed_schedule": [42, 43],
            },
        }
    )
    response = executor.execute(
        ToolRequest(
            call_id="scout",
            tool_id="state_predict",
            arguments={"candidate_ids": ["G1", "G2"]},
        ),
        ExecutionContext(session_id="test"),
    )

    assert response.exit_code == 0, response.stderr
    result = json.loads(response.stdout)["result"]
    assert result["allocation"] == {
        "call_index": 0,
        "seed": 42,
        "cells_per_candidate": 8,
        "candidate_cells": 16,
    }
    assert ledger.snapshot()["calls"][0]["status"] == "completed"
    expected_effects = {"G1": -3.0, "G2": 1.0} if target_scoring else {"G1": 42.0, "G2": 42.0}
    assert ledger.snapshot()["calls"][0]["effects"] == expected_effects
    assert result["cumulative_evidence"] == ledger.snapshot()["evidence"]
    if target_scoring:
        assert result["global_abs_effects"] == {"G1": 42.0, "G2": 42.0}
        assert result["score_direction"] == "higher_is_better"


def test_adaptive_rounds_withhold_metrics_until_the_final_ranking() -> None:
    seed = RankingStrategy(strategy_id="seed", ranking=("G1", "G2"), revision=0)
    final = RankingStrategy(
        strategy_id="final",
        ranking=("G2", "G1"),
        parent_id="seed",
        revision=1,
        state_evidence_refs=("evidence",),
    )
    evaluation = RevisionEvaluation(
        recall_at_budget=1.0,
        recall_at_fdr=0.5,
        cost=1.0,
        ranking_ref="ranking",
        state_evidence_refs=("evidence",),
        sandboxed=True,
    )

    records = _adaptive_round_records((seed, final), (), evaluation)

    assert records[0]["metrics"] == {}
    assert records[0]["reason"] == "evaluation withheld"
    assert records[1]["metrics"] == {
        "recall_at_budget": 1.0,
        "recall_at_fdr": 0.5,
    }


def test_inference_only_launcher_has_no_parquet_or_evaluator(
    tmp_path, monkeypatch, patch_state_predictor
):
    import importlib
    from types import SimpleNamespace

    from examples.bio import agent, run_gene_discovery

    ad = pytest.importorskip("anndata")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    root = Path(__file__).resolve().parents[4]
    release = tmp_path / "model"
    checkpoint = release / "checkpoints" / "best.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"test checkpoint identity")
    real = release / "eval_best.ckpt" / "adata_real.h5ad"
    real.parent.mkdir()
    write_options = (
        ad.settings.override(allow_write_nullable_strings=True)
        if hasattr(ad.settings, "allow_write_nullable_strings")
        else nullcontext()
    )
    with write_options:
        ad.AnnData(X=np.zeros((8, 1)), obs={"gene": [CONTROL] * 8}).write_h5ad(real)
    binding = adaptive_vc.load_state_model_binding(
        root / "alphaapollo/configs/domains/bio/state/models/state-fewshot-k562.yaml"
    )
    supported = sorted(
        set(load_state_public_mapping(binding.model_spec).perturbation_axis) - {CONTROL}
    )
    candidates = tuple(supported[:2])
    model_spec = binding.model_spec.model_copy(
        update={"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    )
    runtime_binding = binding.runtime_binding.model_copy(
        update={"model_spec_digest": model_spec.digest}
    )
    binding_path = tmp_path / "binding.yaml"
    binding = binding.model_copy(
        update={"model_spec": model_spec, "runtime_binding": runtime_binding}
    )
    binding_path.write_text(binding.model_dump_json(), encoding="utf-8")

    def fixture_release_pins(spec):
        assert spec.checkpoint_sha256 == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        # Only the basal release exists in this inference-only fixture.
        return SimpleNamespace(adata_real_sha256=hashlib.sha256(real.read_bytes()).hexdigest())

    monkeypatch.setattr(
        importlib.import_module("alphadiana.data_preprocess.bio.prepare_gene_discovery"),
        "load_state_release_pins",
        fixture_release_pins,
        raising=False,
    )
    split = tmp_path / "split-3.json"
    members = {
        candidates[0]: "val",
        candidates[1]: "val",
        supported[2]: "train",
        supported[3]: "test",
        CONTROL: "val",
        "UNSUPPORTED_TEST_FIXTURE": "val",
    }
    manifest = {
        "dataset_id": DATASET_ID,
        "unit_id": f"{DATASET_ID}-seed3",
        "seed": 3,
        "members": [
            {"perturbation": gene, "split": partition}
            for gene, partition in sorted(members.items())
        ],
        "generator_revision": "fixture",
        "environment_digest": "sha256:" + "a" * 64,
        "evidence_source": "artifact-derived",
    }
    split.write_text(json.dumps(manifest), encoding="utf-8")
    destination = tmp_path / "run"
    monkeypatch.setenv("BIO_STATE_MODEL_DIR", str(release))
    monkeypatch.setenv("BIO_STATE_MODEL_BINDING", str(binding_path))
    monkeypatch.setenv("BIO_SPLIT_MANIFEST", str(split))
    monkeypatch.setenv("BIO_RUN_DIR", str(destination))
    monkeypatch.setenv("BIO_PERTURBHD_DATASET_ID", DATASET_ID)
    monkeypatch.setenv("BIO_PI_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("POOL_API_KEY", "unused-in-fixture")
    monkeypatch.delenv("BIO_PERTURBHD_PARQUET", raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("inference-only called benchmark Parquet or evaluator")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(gene_discovery, "build_evaluator_image", forbidden)
    monkeypatch.setattr(gene_discovery, "run_aggregate", forbidden)
    started = []
    closed = []

    class AgentRuntime:
        def close(self):
            closed.append(True)

    def start_agent(**kwargs):
        started.append(kwargs)
        return AgentRuntime()

    class Proposer:
        def __init__(self, runtime, *, trace_sink, task_context, **_):
            assert isinstance(runtime, AgentRuntime)
            assert "metric" not in task_context
            self.trace_sink = trace_sink

        def __call__(self, context):
            bridge = json.loads((destination / "adaptive-state-tool.json").read_text())
            assert bridge["candidates"] == list(candidates)
            executor = create_adaptive_state_executor(bridge)
            evidence = []
            for offset in range(1, len(bridge["budget"]["seed_schedule"])):
                call_id = f"agent:{offset}"
                arguments = {"candidate_ids": [candidates[1]]}
                response = executor.execute(
                    ToolRequest(call_id=call_id, tool_id="state_predict", arguments=arguments),
                    ExecutionContext(session_id="agent-fixture"),
                )
                assert response.exit_code == 0, response.stderr
                evidence.append(
                    AgentToolEvidence(call_id, "state_predict", arguments, response.stdout)
                )
            strategy = RankingStrategy(
                strategy_id="final",
                ranking=candidates[::-1],
                revision=1,
                parent_id=context.accepted_head.strategy_id,
                rationale="Fixture ranking.",
            )
            self.trace_sink(
                AgentProposalTrace(
                    task_id="agent-fixture",
                    strategy_id=strategy.strategy_id,
                    rationale=strategy.rationale,
                    tool_evidence=tuple(evidence),
                    termination_reason="final",
                )
            )
            return strategy

    monkeypatch.setattr(agent, "build_gene_discovery_pi_runtime", start_agent)
    monkeypatch.setattr(gene_discovery, "ExternalAgentRankingProposer", Proposer)
    args = ["--config", str(root / "examples/bio/configs/gene_discovery_inference.yaml")]
    split.write_text(
        json.dumps({**manifest, "seed": 2, "unit_id": f"{DATASET_ID}-seed2"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split-3 manifest"):
        run_gene_discovery.main([*args, "--validate-config"])
    split.write_text(json.dumps(manifest), encoding="utf-8")
    with monkeypatch.context() as missing_binding:
        missing_binding.delenv("BIO_STATE_MODEL_BINDING")
        with pytest.raises(ConfigError, match="BIO_STATE_MODEL_BINDING"):
            run_gene_discovery.main([*args, "--validate-config"])
    assert run_gene_discovery.main([*args, "--validate-config"]) == 0
    assert run_gene_discovery.main(args) == 0

    payload = json.loads((destination / "demo_run.json").read_text())
    assert payload["final_prediction"]["candidate_ids"] == list(candidates[::-1])
    assert payload["evaluation_status"] == "skipped"
    assert payload["task"]["metrics"] == []
    assert "comparison" not in payload
    assert payload["provenance"]["final_evaluation_calls"] == 0
    assert payload["provenance"]["candidate_split_manifest_digest"].startswith("sha256:")
    assert payload["rounds"][-1]["status"] == "final"
    assert [call["seed"] for call in payload["state_forward_calls"]] == [42, 43, 44, 45]
    assert all(call["status"] == "completed" for call in payload["state_forward_calls"])
    assert len(started) == len(closed) == 1
    assert not list(tmp_path.rglob("*.pq"))
    assert not list(tmp_path.rglob("adata_pred.h5ad"))


@pytest.mark.parametrize(
    "state_rounds,completion", [(1, "complete"), (3, "complete"), (3, "early"), (3, "failed")]
)
@pytest.mark.parametrize("custom_protocol", [False, True])
def test_adaptive_harness_evaluates_scout_and_final_in_one_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state_rounds: int,
    completion: str,
    custom_protocol: bool,
) -> None:
    state_output = tmp_path / "state.h5ad"
    state_output.write_bytes(b"state")
    prepared = PreparedGeneDiscovery(
        candidates=("G1", "G2"),
        effects={"G1": 0.1, "G2": 0.9},
        labels={"G1": False, "G2": True},
        checkpoint_sha256="a" * 64,
        state_image_reference="localhost/state@sha256:" + "b" * 64,
        state_image_digest="sha256:" + "b" * 64,
        state_output_sha256=hashlib.sha256(b"state").hexdigest(),
        train_count=0,
        calibration_r2=0.0,
        state_output=state_output,
    )
    budget = AdaptiveVCBudget(64, state_rounds, 32, tuple(range(42, 42 + state_rounds)))
    ledger = AdaptiveVCBudgetLedger(
        tmp_path / "budget.json",
        budget=budget,
        candidates=prepared.candidates,
        cells_per_candidate=8,
    )
    ledger.initialize()
    ledger.reserve("scout", prepared.candidates)
    ledger.complete(
        "scout",
        effects=prepared.effects,
        predicted_cells_artifact_id="matrix-scout",
        evidence_artifact_id="evidence-scout",
        elapsed_ms=1,
    )

    grading = load_packaged_bio_grading_config()
    if custom_protocol:
        grading = replace(
            grading, metrics=replace(grading.metrics, budget_fraction=0.75, fdr_target=0.15)
        )

    class FakeProposer:
        def __init__(self, _runtime, *, trace_sink, proposal_top_k, task_context, **_):
            assert proposal_top_k == (2 if custom_protocol else 1)
            assert task_context["metric"] == (
                "Recall@Budget=75%, with Recall@FDR=15% as guardrail"
                if custom_protocol
                else "Recall@Budget=5%, with Recall@FDR=20% as guardrail"
            )
            self._trace_sink = trace_sink

        def __call__(self, context):
            for index in range(1, state_rounds if completion != "early" else 1):
                ledger.reserve(f"agent:{index}", ("G2",))
                if completion == "failed":
                    ledger.fail(f"agent:{index}")
                    continue
                ledger.complete(
                    f"agent:{index}",
                    effects={"G2": 1.1},
                    predicted_cells_artifact_id=f"matrix-{index}",
                    evidence_artifact_id=f"evidence-{index}",
                    elapsed_ms=2,
                )
            strategy = RankingStrategy(
                strategy_id="adaptive-final",
                ranking=("G2", "G1"),
                parent_id=context.accepted_head.strategy_id,
                revision=1,
                state_evidence_refs=("evidence-scout", "evidence-agent"),
            )
            self._trace_sink(
                AgentProposalTrace(
                    task_id="agent-task",
                    strategy_id=strategy.strategy_id,
                    rationale="G2 retains the lead.",
                    tool_evidence=tuple(
                        AgentToolEvidence(str(i), "artifact_get", {}, "analysis") for i in range(20)
                    )
                    + tuple(
                        AgentToolEvidence(
                            str(i), "state_predict", {"candidate_ids": ["G2"]}, "result"
                        )
                        for i in range(1, state_rounds)
                    ),
                    termination_reason="final",
                )
            )
            return strategy

    calls = []

    def evaluator(request):
        calls.append(request)
        assert set(request["submissions"]) == {
            "vc_scout",
            "agent_adaptive",
            "state_accumulated_auto",
        }
        return {
            "schema_version": 1,
            "aggregates": {
                "state_accumulated_auto": {"recall_at_budget": 0.0, "recall_at_fdr": 0.0},
                "vc_scout": {"recall_at_budget": 0.0, "recall_at_fdr": 0.0},
                "agent_adaptive": {"recall_at_budget": 1.0, "recall_at_fdr": 1.0},
            },
        }

    monkeypatch.setattr(gene_discovery, "ExternalAgentRankingProposer", FakeProposer)

    def execute():
        return gene_discovery._run_adaptive_prepared_demo(
            prepared,
            run_dir=tmp_path / "run",
            runtime=object(),
            evaluator=evaluator,
            ledger=ledger,
            rounds=state_rounds,
            model="test-model",
            thinking="high",
            grading=grading,
            config_digest="config",
        )

    if completion != "complete":
        with pytest.raises(RuntimeError, match="STATE forward rounds did not complete"):
            execute()
        assert calls == []
        return
    payload = execute()
    assert len(calls) == 1
    assert payload["task"]["metrics"] == (
        ["Recall@Budget=75%", "Recall@FDR=15%"]
        if custom_protocol
        else ["Recall@Budget=5%", "Recall@FDR=20%"]
    )
    assert payload["provenance"]["grading_config_digest"] == grading.digest
    assert payload["comparison"]["delta"]["recall_at_budget"] == 1.0
    assert payload["provenance"]["evaluation_calls_during_episode"] == 0
    assert payload["provenance"]["final_evaluation_calls"] == 1

    assert payload["runtime"]["state_rounds_completed"] == state_rounds
    assert payload["runtime"]["agent_sessions"] == 1
