"""Compose canonical Bio tools with a paired-block predictor instead of live STATE."""

import json

from alphaapollo.common.execution import ToolResponse
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    PathwayEnrichmentProfile,
    StatePrediction,
    create_analysis_sandbox_suite,
    create_response_matrix_sandbox,
)
from alphaapollo.common.execution.tools.bio.research_protocol import RESEARCH_TOOL_IDS
from examples.bio.tool_config import ANALYSIS_TOOLS

from .preflight import FrozenRetriever

CORE = ("state_predict", "artifact_get", "response_analyze", "effect_to_hit_rank")


class AllocationExecutor(BioScientificToolExecutor):
    """Reject a malformed five-candidate plan before the canonical journal locks it."""

    def execute(self, request, context):
        ids = request.arguments.get("candidate_ids")
        invalid_plan = request.tool_id == "record_experiment_plan" and (
            not isinstance(ids, list)
            or len(ids) != 5
            or any(not isinstance(c, str) for c in ids)
            or len(set(ids)) != 5
        )
        denied = request.tool_id not in self._allowed
        if invalid_plan or denied:
            if self._research_journal is not None:
                try:
                    self._research_journal.count_attempt(self._research_binding)
                except ValueError:
                    return ToolResponse(
                        call_id=request.call_id,
                        tool_id=request.tool_id,
                        stderr='{"error":"research_round_or_budget_invalid"}',
                        exit_code=2,
                    )
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stderr=json.dumps(
                    {
                        "error": "plan_requires_five_distinct_candidates"
                        if invalid_plan
                        else "tool_not_allowed"
                    }
                ),
                exit_code=2,
            )
        return super().execute(request, context)


def grants(arm):
    result = list(CORE) + list(RESEARCH_TOOL_IDS)
    if arm in {"T", "A_analysis"}:
        result.extend(sorted(ANALYSIS_TOOLS))
    if arm in {"T", "A_database"}:
        result.append("bio_database_retrieve")
    return tuple(result)


class ReplayPredictor:
    def __init__(self, bank, group, phenotype, ledger, store):
        self.bank, self.group, self.ledger, self.store = bank, group, ledger, store
        self.effects = bank.mapped(group, phenotype)
        self.basal = store.ref(
            store.put(
                json.dumps(
                    {"kind": "frozen_basal_identity", "sha256": bank.manifest["basal_sha256"]}
                ).encode(),
                type_="application/json",
                created_by="minicell-allocation",
            )
        )

    def __call__(self, *, candidate_ids, request, **_):
        snapshot = self.ledger.snapshot()
        expected = 100 if not snapshot["calls"] else 5
        if len(candidate_ids) != expected:
            raise ValueError(f"this purchase requires exactly {expected} candidates")
        if expected == 100 and list(candidate_ids) != self.bank.ids:
            raise ValueError("scout must cover the complete canonical axis")
        counts = {
            c: sum(c in call["candidate_ids"] for call in snapshot["calls"]) for c in candidate_ids
        }
        self.ledger.reserve(request.call_id, candidate_ids)
        purchases = [(c, counts[c]) for c in candidate_ids]
        matrix = self.bank.matrix(self.group, purchases)
        # Only purchased blocks are copied into this episode's artifact store.
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "response.h5ad"
            matrix.write_h5ad(path)
            ref = self.store.ref(
                self.store.put(
                    path.read_bytes(),
                    type_=PREDICTED_CELLS_ARTIFACT_TYPE,
                    created_by="minicell-block-replay",
                )
            )
        effects = {c: float(self.effects[self.bank.ids.index(c), o]) for c, o in purchases}
        evidence = {
            "mode": "purchased_block_replay",
            "new_gpu_calls": 0,
            "blocks": [
                {
                    k: self.bank.entries[self.group, c, o][k]
                    for k in ["group", "candidate", "ordinal", "sha256", "seed"]
                }
                for c, o in purchases
            ],
        }
        receipt = self.store.ref(
            self.store.put(
                json.dumps(evidence).encode(),
                type_="application/json",
                created_by="minicell-block-replay",
            )
        )
        after = self.ledger.complete(
            request.call_id,
            effects=effects,
            predicted_cells_artifact_id=ref.id,
            evidence_artifact_id=receipt.id,
            elapsed_ms=None,
        )
        return StatePrediction(
            data={
                "effects": effects,
                "effect_units": "signed_Hallmark_mapper_effect_latest_block",
                "score_direction": "higher_is_better",
                "effect_semantics": "TRAIN-only Hallmark mapper on paired gene deltas",
                "target_mapping_digest": self.bank.manifest["files"]["head.npz"],
                "cumulative_evidence": after["evidence"],
                "replay_receipt_id": receipt.id,
            },
            predicted_cells=ref,
            sandbox_evidence_artifact=receipt,
        )


def executor(config, arm, predictor, journal=None, binding=None, granted=(), manager=None):
    suite = matrix = retriever = None
    if arm in {"T", "A_analysis"}:
        cfg = config.analysis
        suite = create_analysis_sandbox_suite(
            image=cfg.image,
            artifact_store=predictor.store,
            pathway_profile=PathwayEnrichmentProfile(**cfg.pathway_profile),
            candidate_column=cfg.candidate_column,
            cell_context_column=cfg.cell_context_column,
            control_label=cfg.control_label,
            max_result_bytes=cfg.max_result_bytes,
            manager=manager,
        )
        matrix = create_response_matrix_sandbox(
            image=cfg.image, artifact_store=predictor.store, manager=manager
        )
    if arm in {"T", "A_database"}:
        retriever = FrozenRetriever(config.retrieval, config.active_database_sources)
    allowed = grants(arm) if journal else CORE
    return AllocationExecutor(
        artifact_store=predictor.store,
        state_predictor=predictor,
        benchmark_validator=lambda **_: (_ for _ in ()).throw(
            ValueError("private evaluator unavailable")
        ),
        state_revision=predictor.bank.manifest["source_identity"]["checkpoint_sha256"],
        benchmark_revision="minicell-allocation-v1",
        frozen_candidate_ids=predictor.bank.ids,
        state_basal_artifact=predictor.basal,
        granted_artifacts=granted,
        allowed_tool_ids=allowed,
        analysis_sandbox_suite=suite,
        response_matrix_sandbox=matrix,
        database_retriever=retriever,
        research_journal=journal,
        research_binding=binding,
    )


def provider_tools(tool_executor):
    specs = [
        {"type": "function", **s.to_openai_tool()["function"]}
        for s in tool_executor.catalog.list_specs()
    ]
    for spec in specs:
        if spec["name"] == "bio_database_retrieve":
            spec["parameters"]["properties"]["max_records_per_candidate"]["enum"] = [5]
    return specs
