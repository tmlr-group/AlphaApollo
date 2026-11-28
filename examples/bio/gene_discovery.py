"""Compose a STATE-only gene-discovery demo on a real PerturbHD task slice.

The coordinator owns benchmark labels and sandbox evaluation.  The external
agent sees only a frozen candidate vocabulary, aggregate validation feedback,
and the ``state_predict`` MCP tool backed by a real STATE checkpoint run.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from inspect import signature
from pathlib import Path
from typing import Any

from alphacore.memory import MemoryMode
from alphadiana.data_preprocess.bio import (
    CONTROL,
    PERTURBHD_REVISION,
    PHENOTYPE,
    GeneDiscoveryInputs,
    PreparedGeneDiscovery,
    PreparedGeneDiscoveryInputs,
    load_gene_discovery_evidence,
    prepare_gene_discovery_inputs,
)
from alphadiana.scorer.bio import (
    AggregateMetrics,
    AggregateRunner,
    BioGradingConfig,
    EvaluationKey,
    PodmanEvaluationSandbox,
    RankingRow,
    RankingSubmission,
    ValidationBudget,
    evaluate_validation,
    run_aggregate,
)

from alphaapollo.domains.bio.runtime import (
    StateModelBinding,
    load_state_inference_receipt,
    load_state_model_binding,
    rank_vc_effects,
    run_state_inference,
    state_inference_output_is_reusable,
    state_inference_receipt_path,
)
from alphaapollo.domains.bio.runtime.evolution import (
    ProposalContext,
    RankingStrategy,
    RevisionEvaluation,
    StateEvolutionRunner,
)
from alphaapollo.domains.bio.tools import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
)
from alphaapollo.domains.bio.tools.database_retrieval import (
    DatabaseRetrievalConfig,
    preflight_databases,
)
from alphaapollo.domains.bio.tools.mcp import bio_external_bridge
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.workflows.memory.bio import BioMemoryConfig, BioMemorySession

from .adaptive_vc import (
    AdaptiveVCBudget,
    AdaptiveVCBudgetLedger,
    create_adaptive_state_executor,
)
from .agent import AgentProposalTrace, ExternalAgentRankingProposer
from .config import load_bio_experiment_config
from .gene_loci import load_gene_locus_view
from .pi_backend import pi_model_provider, validate_pi_audit_route
from .pi_backend import pi_network_environment as _pi_network_environment
from .prompts import BioPromptConfig
from .tool_config import (
    AnalysisToolConfig,
    ResearchProtocolConfig,
    TargetScoringConfig,
    effective_adaptive_tools,
    validate_adaptive_tools,
)

_GENE_EXPERIMENT = load_bio_experiment_config("gene_discovery")
_DEFAULT_GRADING = _GENE_EXPERIMENT.grading
DEFAULT_BUDGET = _DEFAULT_GRADING.metrics.budget_fraction
DEFAULT_FDR = _DEFAULT_GRADING.metrics.fdr_target
DEFAULT_MODEL = _GENE_EXPERIMENT.model
DEFAULT_ROUNDS = _GENE_EXPERIMENT.rounds
DEFAULT_THINKING = _GENE_EXPERIMENT.reasoning_effort


def _metric_labels(grading: BioGradingConfig) -> list[str]:
    return [
        f"Recall@Budget={100 * grading.metrics.budget_fraction:.12g}%",
        f"Recall@FDR={100 * grading.metrics.fdr_target:.12g}%",
    ]


def _metric_instruction(grading: BioGradingConfig) -> str:
    primary, guardrail = _metric_labels(grading)
    return f"{primary}, with {guardrail} as guardrail"


class SandboxedRankingClient:
    """Convert complete gene rankings into aggregate-only sandbox evaluations."""

    sandboxed = True

    def __init__(
        self,
        *,
        runner: AggregateRunner,
        candidates: Sequence[str],
        phenotype: str,
        artifacts: ArtifactStore,
        validation_budget: ValidationBudget,
    ) -> None:
        self._runner = runner
        self._candidates = tuple(candidates)
        self._phenotype = phenotype
        self._index = tuple(EvaluationKey(gene, phenotype) for gene in self._candidates)
        self._artifacts = artifacts
        self._budget = validation_budget

    def evaluate(self, strategy: RankingStrategy) -> RevisionEvaluation:
        size = len(strategy.ranking)
        rows = tuple(
            RankingRow(gene, self._phenotype, float(size - rank))
            for rank, gene in enumerate(strategy.ranking)
        )
        submission = RankingSubmission.validate(rows, self._index)
        aggregate = evaluate_validation(self._runner, self._budget, submission)
        ranking_bytes = json.dumps(
            submission.to_wire(), sort_keys=True, separators=(",", ":")
        ).encode()
        ranking_ref = self._artifacts.ref(
            self._artifacts.put(
                ranking_bytes,
                type_="application/vnd.alphaapollo.bio.ranking+json",
                created_by="apollo-bio-gene-demo",
            )
        )
        return RevisionEvaluation(
            recall_at_budget=aggregate.recall_at_budget,
            recall_at_fdr=aggregate.recall_at_fdr,
            cost=1.0,
            ranking_ref=ranking_ref.id,
            state_evidence_refs=strategy.state_evidence_refs,
            aggregate_metrics={},
            sandboxed=True,
        )


def create_state_only_executor(config: Mapping[str, Any]) -> BioScientificToolExecutor:
    """Trusted MCP factory; deliberately exposes only precomputed STATE evidence."""

    candidates = tuple(str(value) for value in config["candidates"])
    effects = {str(key): float(value) for key, value in dict(config["effects"]).items()}
    if set(effects) != set(candidates) or any(
        not math.isfinite(value) for value in effects.values()
    ):
        raise ValueError("STATE evidence must exactly cover the frozen candidates")
    store = ArtifactStore(Path(str(config["artifact_store"])))
    basal_payload = dict(config["basal_payload"])
    basal = store.ref(
        store.put(
            _json_bytes(basal_payload),
            type_="application/vnd.alphaapollo.bio.basal+json",
            created_by="apollo-bio-gene-demo",
        )
    )
    predicted_cells = store.ref(
        store.put_file(
            Path(str(config["state_output"])),
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="apollo-bio-state",
        )
    )

    def predict(*, candidate_ids: tuple[str, ...], **_: Any) -> StatePrediction:
        return StatePrediction(
            data={
                "effects": {gene: effects[gene] for gene in candidate_ids},
                "effect_semantics": (
                    "predicted change in target pathway activity; larger is stronger"
                ),
                "checkpoint_sha256": str(config["state_revision"]),
                "state_image_reference": str(config["state_image_reference"]),
                "state_image_digest": str(config["state_image_digest"]),
                "calibration_split": "PerturbHD train",
            },
            predicted_cells=predicted_cells,
        )

    def blocked_validator(**_: Any) -> Mapping[str, Any]:
        raise RuntimeError("benchmark validation is not an Agent-visible tool")

    return BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=predict,
        benchmark_validator=blocked_validator,
        state_revision=str(config["state_revision"]),
        benchmark_revision=PERTURBHD_REVISION,
        frozen_candidate_ids=candidates,
        state_basal_artifact=basal,
        allowed_tool_ids=_GENE_EXPERIMENT.tool_ids,
    )


def write_state_bridge_config(prepared: PreparedGeneDiscovery, run_dir: Path) -> tuple[Path, str]:
    """Persist the label-free config inherited by each pi-owned MCP process."""

    basal_payload = {
        "kind": "basal_control",
        "dataset": prepared.dataset_id,
        "control": CONTROL,
        "response_cells_included": False,
    }
    basal_id = hashlib.sha256(_json_bytes(basal_payload)).hexdigest()
    payload = {
        "candidates": list(prepared.candidates),
        "effects": dict(prepared.effects),
        "artifact_store": str((run_dir / "tool-artifacts").resolve()),
        "state_output": str(prepared.state_output.resolve()),
        "basal_payload": basal_payload,
        "state_revision": prepared.checkpoint_sha256,
        "state_image_reference": prepared.state_image_reference,
        "state_image_digest": prepared.state_image_digest,
    }
    path = run_dir / "state-tool.json"
    path.write_bytes(_json_bytes(payload))
    path.chmod(0o600)
    return path, basal_id


def build_evaluator_image(
    prepared: PreparedGeneDiscovery,
    grading: BioGradingConfig = _DEFAULT_GRADING,
) -> PodmanEvaluationSandbox:
    """Seal hidden labels into a local image and return its digest-pinned runner."""

    if prepared.labels is None:
        raise ValueError("evaluation requires the PerturbHD benchmark Parquet")
    protected = {
        "phenotype": PHENOTYPE,
        "budget": grading.metrics.budget_fraction,
        "fdr": grading.metrics.fdr_target,
        "labels": dict(prepared.labels),
    }
    digest = hashlib.sha256(_json_bytes(protected)).hexdigest()
    tag = f"localhost/apollo-bio-gene-demo:{digest[:12]}"
    context = Path(tempfile.mkdtemp(prefix="apollo-bio-evaluator-"))
    context.chmod(0o700)
    try:
        (context / "labels.json").write_bytes(_json_bytes(protected))
        evaluator = context / "evaluate.py"
        evaluator.write_text(_EVALUATOR_PROGRAM, encoding="utf-8")
        evaluator.chmod(0o700)
        (context / "Containerfile").write_text(
            "FROM docker.io/library/python:3.11-slim\n"
            "ENV PYTHONDONTWRITEBYTECODE=1\n"
            "RUN mkdir -p /opt/perturb-hd/bin\n"
            "COPY labels.json /opt/perturb-hd/labels.json\n"
            "COPY evaluate.py /opt/perturb-hd/bin/evaluate\n"
            "RUN chmod 500 /opt/perturb-hd/bin/evaluate\n",
            encoding="utf-8",
        )
        built = subprocess.run(
            [
                "podman",
                "build",
                "--network=none",
                "--pull=false",
                "--tag",
                tag,
                str(context),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if built.returncode != 0:
            detail = built.stderr.strip() or built.stdout.strip() or "podman returned no output"
            raise RuntimeError(f"could not build protected evaluator image: {detail}")
        inspected = subprocess.run(
            ["podman", "image", "inspect", tag, "--format", "{{.Digest}}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        image_digest = inspected.stdout.strip()
        if inspected.returncode != 0 or not image_digest.startswith("sha256:"):
            raise RuntimeError("could not resolve protected evaluator image digest")
    finally:
        shutil.rmtree(context)
    return grading.sandbox.build(image=f"{tag}@{image_digest}")


def run_gene_discovery(
    paths: GeneDiscoveryInputs,
    *,
    rounds: int = DEFAULT_ROUNDS,
    model: str = DEFAULT_MODEL,
    thinking: str = DEFAULT_THINKING,
    memory_mode: MemoryMode | str = MemoryMode.OFF,
    memory_profile: str = "semantic",
    memory_cross_run: bool = False,
    memory_backend: str | None = None,
    memory_backend_config: Mapping[str, Any] | None = None,
    precomputed_state_output: Path | None = None,
    precomputed_state_evidence: Path | None = None,
    grading_config: BioGradingConfig | None = None,
    agent: str = "codex_via_pi",
    session_timeout_s: float = 600.0,
    tool_ids: tuple[str, ...] = _GENE_EXPERIMENT.tool_ids,
    config_digest: str | None = None,
    inference_budget: AdaptiveVCBudget | None = None,
    analysis: AnalysisToolConfig | None = None,
    target_scoring: TargetScoringConfig | None = None,
    proposal_top_k: int | None = None,
    prompts: BioPromptConfig | None = None,
    retrieval: DatabaseRetrievalConfig | None = None,
    research_protocol: ResearchProtocolConfig | None = None,
    pi_audit_directory: Path | None = None,
    pi_environment: Mapping[str, str] | None = None,
) -> Path:
    """Prepare and execute a STATE-backed evolution run with Pi."""

    if paths.perturbhd_parquet is None and (inference_budget is None or target_scoring is not None):
        raise ValueError("a split manifest requires budgeted inference with target_scoring: null")
    grading = grading_config or _DEFAULT_GRADING
    prompts = prompts if prompts is not None else _GENE_EXPERIMENT.prompts
    if inference_budget is None and (
        target_scoring is not None
        or proposal_top_k is not None
        or retrieval is not None
        or research_protocol is not None
    ):
        raise ValueError(
            "target_scoring, proposal_top_k, retrieval and research_protocol "
            "require adaptive inference"
        )
    if inference_budget is None and rounds < 5:
        raise ValueError("the gene-discovery demo requires at least five evolution rounds")
    if inference_budget is None and rounds + 1 > grading.validation_max_calls:
        raise ValueError("configured Bio validation budget cannot cover the requested rounds")
    if not thinking.strip():
        raise ValueError("thinking must be non-empty")
    pi_model_provider(agent, model)
    if pi_environment is None:
        pi_environment = _pi_network_environment()
        if pi_audit_directory is not None:
            validate_pi_audit_route(agent, model, environment=pi_environment)
    elif pi_audit_directory is not None:
        validate_pi_audit_route(agent, model)
    if session_timeout_s <= 0:
        raise ValueError("session_timeout_s must be positive")
    if inference_budget is not None:
        validate_adaptive_tools(tool_ids, analysis, retrieval)
        effective_adaptive_tools(tool_ids, research_protocol)
    elif tool_ids != ("state_predict",) or analysis is not None:
        raise ValueError(
            "legacy Gene Discovery requires exactly state_predict; use YAML for analysis"
        )
    if precomputed_state_output is not None and precomputed_state_evidence is not None:
        raise ValueError(
            "precomputed_state_output and precomputed_state_evidence are mutually exclusive"
        )
    binding = load_state_model_binding(paths.state_model_binding)
    database_report = None
    if retrieval is not None:
        database_report = preflight_databases(retrieval, paths.run_dir / "database-preflight.json")
        if not database_report["active_sources"]:
            tool_ids = tuple(tool for tool in tool_ids if tool != "bio_database_retrieve")
            retrieval = None
    preparation_options = {}
    if inference_budget is not None and target_scoring is None:
        if "require_released_prediction" in signature(prepare_gene_discovery_inputs).parameters:
            preparation_options["require_released_prediction"] = False
        elif not (paths.state_model_dir / "eval_best.ckpt" / "adata_pred.h5ad").is_file():
            raise RuntimeError(
                "Gene Discovery without adata_pred.h5ad requires an AlphaDiana build "
                "that supports require_released_prediction=False in input preparation. "
                "Install the AlphaDiana build documented for this recipe."
            )
    prepared_inputs = prepare_gene_discovery_inputs(
        paths,
        reuse_state_output=False,
        **preparation_options,
    )
    if inference_budget is not None:
        if precomputed_state_output is not None or precomputed_state_evidence is not None:
            raise ValueError("adaptive inference cannot reuse precomputed STATE evidence")
        if (
            MemoryMode(memory_mode) is not MemoryMode.OFF
            or memory_cross_run
            or memory_backend is not None
            or memory_backend_config is not None
        ):
            raise ValueError("adaptive inference currently requires memory.mode=off")
        return _run_adaptive_gene_discovery(
            paths,
            prepared_inputs,
            binding=binding,
            budget=inference_budget,
            rounds=rounds,
            model=model,
            thinking=thinking,
            grading=grading,
            agent=agent,
            session_timeout_s=session_timeout_s,
            tool_ids=tool_ids,
            config_digest=config_digest,
            prompts=prompts,
            analysis=analysis,
            target_scoring=target_scoring,
            retrieval=retrieval,
            database_report=database_report,
            proposal_top_k=proposal_top_k,
            research_protocol=research_protocol,
            pi_audit_directory=pi_audit_directory,
            pi_environment=pi_environment,
        )
    if precomputed_state_evidence is not None:
        prepared = _load_precomputed_state_evidence(
            prepared_inputs,
            precomputed_state_evidence,
            binding=binding,
        )
    else:
        prepared = None
    if precomputed_state_output is not None:
        source = precomputed_state_output.resolve()
        if not source.is_file():
            raise FileNotFoundError(f"precomputed STATE output is missing: {source}")
        load_state_inference_receipt(
            source,
            expected_seed=binding.seed,
            expected_checkpoint_sha256=binding.checkpoint_sha256,
        )
        if source != prepared_inputs.state_output.resolve():
            shutil.copyfile(source, prepared_inputs.state_output)
            shutil.copyfile(
                state_inference_receipt_path(source),
                state_inference_receipt_path(prepared_inputs.state_output),
            )
    if prepared is None and not state_inference_output_is_reusable(
        output=prepared_inputs.state_output,
        basal_path=prepared_inputs.basal_path,
        candidate_tsv=prepared_inputs.candidate_tsv,
        control_perturbation=CONTROL,
        binding=binding,
    ):
        if precomputed_state_output is not None:
            raise ValueError(
                "precomputed STATE output does not match the prepared basal cells and candidates"
            )
        run_state_inference(
            state_cli=paths.state_cli,
            model_dir=paths.state_model_dir,
            checkpoint=prepared_inputs.checkpoint,
            basal_path=prepared_inputs.basal_path,
            candidate_tsv=prepared_inputs.candidate_tsv,
            output=prepared_inputs.state_output,
            gpu=paths.gpu,
            control_perturbation=CONTROL,
            binding=binding,
        )
    if prepared is None:
        prepared = load_gene_discovery_evidence(prepared_inputs)
    bridge_config, _ = write_state_bridge_config(prepared, paths.run_dir)
    bridge = bio_external_bridge(
        factory="examples.bio.gene_discovery:create_state_only_executor",
        config=bridge_config,
        tool_ids=tool_ids,
        max_tool_calls=8,
    )
    from .agent import build_gene_discovery_pi_runtime

    runtime = build_gene_discovery_pi_runtime(
        agent=agent,
        model=model,
        bridge=bridge,
        thinking=thinking,
        timeout_s=session_timeout_s,
        environment=pi_environment,
        workspace_root=paths.run_dir / "agent-workspaces",
        audit_directory=pi_audit_directory,
    )
    evaluator = build_evaluator_image(prepared, grading)
    try:
        _run_prepared_demo(
            prepared,
            run_dir=paths.run_dir,
            runtime=runtime,
            evaluator=evaluator,
            rounds=rounds,
            model=model,
            agent=agent,
            thinking=thinking,
            memory_mode=memory_mode,
            memory_profile=memory_profile,
            memory_cross_run=memory_cross_run,
            memory_backend=memory_backend,
            memory_backend_config=memory_backend_config,
            grading=grading,
            tool_ids=tool_ids,
            config_digest=config_digest,
            prompts=prompts,
        )
    finally:
        runtime.close()
    return paths.run_dir / "demo_run.json"


def _run_adaptive_gene_discovery(
    paths: GeneDiscoveryInputs,
    prepared_inputs: PreparedGeneDiscoveryInputs,
    *,
    binding: StateModelBinding,
    budget: AdaptiveVCBudget,
    rounds: int,
    model: str,
    thinking: str,
    grading: BioGradingConfig,
    agent: str,
    session_timeout_s: float,
    tool_ids: tuple[str, ...],
    config_digest: str | None,
    pi_environment: Mapping[str, str],
    prompts: BioPromptConfig | None = None,
    analysis: AnalysisToolConfig | None = None,
    target_scoring: TargetScoringConfig | None = None,
    proposal_top_k: int | None = None,
    retrieval: DatabaseRetrievalConfig | None = None,
    database_report: Mapping[str, Any] | None = None,
    research_protocol: ResearchProtocolConfig | None = None,
    pi_audit_directory: Path | None = None,
) -> Path:
    """Run scout, Agent-directed batches, then one hidden evaluation."""

    budget.validate_episode(
        candidates=prepared_inputs.candidates,
        cells_per_candidate=paths.cells_per_perturbation,
        state_rounds=rounds,
    )
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    if proposal_top_k is not None and not 1 <= proposal_top_k <= len(prepared_inputs.candidates):
        raise ValueError("proposal_top_k must fit the frozen candidate set")
    ledger_path = paths.run_dir / "inference-budget.json"
    ledger = AdaptiveVCBudgetLedger(
        ledger_path,
        budget=budget,
        candidates=prepared_inputs.candidates,
        cells_per_candidate=paths.cells_per_perturbation,
    )
    ledger.initialize()
    bridge_config = paths.run_dir / "adaptive-state-tool.json"
    bridge_payload = {
        "retrieval": retrieval.model_dump(mode="json") if retrieval else None,
        "active_database_sources": database_report["active_sources"] if retrieval else [],
        "allowed_tool_ids": list(tool_ids),
        "analysis": analysis.model_dump(mode="json") if analysis else None,
        "candidates": list(prepared_inputs.candidates),
        "basal_path": str(prepared_inputs.basal_path.resolve()),
        "candidate_tsv": str(prepared_inputs.candidate_tsv.resolve()),
        "binding_path": str(paths.state_model_binding.resolve()),
        "gpu": paths.gpu,
        "cells_per_candidate": paths.cells_per_perturbation,
        "artifact_store": str((paths.run_dir / "tool-artifacts").resolve()),
        "budget_ledger": str(ledger_path.resolve()),
        "budget": {
            "total_candidate_cells": budget.total_candidate_cells,
            "max_state_calls": budget.max_state_calls,
            "max_cells_per_candidate": budget.max_cells_per_candidate,
            "seed_schedule": list(budget.seed_schedule),
        },
    }
    target_mapping = None
    if target_scoring is not None:
        import pandas as pd
        from alphadiana.data_preprocess.bio.state_mapping import load_state_public_mapping
        from alphadiana.data_preprocess.bio.target_scoring import fit_train_mapping, freeze_mapping

        expected_sha256 = getattr(prepared_inputs, "released_prediction_sha256", None)
        if expected_sha256 is None:
            raise ValueError("target scoring requires the prepared released prediction SHA-256")
        if _file_sha256(prepared_inputs.released_prediction) != expected_sha256:
            raise ValueError("released prediction no longer matches its prepared SHA-256")
        calibration, train_ids, train_r2 = fit_train_mapping(
            prepared_inputs.released_prediction,
            pd.read_parquet(paths.perturbhd_parquet),
            phenotype=PHENOTYPE,
            split_column="split-3",
            control="non-targeting",
            alphas=target_scoring.alphas,
        )
        if set(train_ids) & set(prepared_inputs.candidates):
            raise ValueError("target mapping TRAIN candidates overlap the evaluation candidates")
        target_mapping = freeze_mapping(
            calibration,
            feature_ids=load_state_public_mapping(binding.model_spec).gene_axis,
            phenotype=PHENOTYPE,
            train_ids=train_ids,
        )
        target_mapping["training_r2"] = train_r2
        target_mapping["checkpoint_sha256"] = binding.checkpoint_sha256
        target_mapping["digest"] = hashlib.sha256(_json_bytes(target_mapping)).hexdigest()
        (paths.run_dir / "frozen-target-mapping.json").write_bytes(_json_bytes(target_mapping))
        bridge_payload["target_mapping"] = target_mapping
    bridge_config.write_bytes(_json_bytes(bridge_payload))
    bridge_config.chmod(0o600)

    scout_executor = create_adaptive_state_executor(bridge_payload)
    scout_request = ToolRequest(
        call_id="state-scout",
        tool_id="state_predict",
        source="apollo-bio-coordinator",
        arguments={"candidate_ids": list(prepared_inputs.candidates)},
    )
    scout_response = scout_executor.execute(
        scout_request,
        ExecutionContext(session_id="adaptive-vc-scout", branch_id="scout"),
    )
    (paths.run_dir / "scout-trajectory.json").write_bytes(
        _json_bytes(
            {
                "schema_version": 1,
                "request": {
                    "call_id": scout_request.call_id,
                    "tool_id": scout_request.tool_id,
                    "arguments": scout_request.arguments,
                    "source": scout_request.source,
                },
                "response": {
                    "call_id": scout_response.call_id,
                    "tool_id": scout_response.tool_id,
                    "stdout": scout_response.stdout,
                    "stderr": scout_response.stderr,
                    "exit_code": scout_response.exit_code,
                    "artifacts": [ref.model_dump(mode="json") for ref in scout_response.artifacts],
                },
            }
        )
    )
    if scout_response.exit_code != 0:
        # The tool error is typed, and any sandbox diagnostic in it is bounded and redacted.
        raise RuntimeError(
            f"STATE scout inference failed: {scout_response.stderr}; "
            "inspect scout-trajectory.json and inference-budget.json"
        )
    scout_body = json.loads(scout_response.stdout)
    scout_result = scout_body["result"]
    effects = {gene: float(value) for gene, value in scout_result["effects"].items()}
    if set(effects) != set(prepared_inputs.candidates):
        raise RuntimeError("STATE scout inference did not cover every frozen candidate")
    matrix_ref = scout_executor.resolve_response_matrix(
        scout_result["response_manifest_artifact_id"]
    )
    store = ArtifactStore(paths.run_dir / "tool-artifacts")
    if matrix_ref.location is None or matrix_ref.hash is None:
        raise RuntimeError("STATE scout matrix lacks a stored location or digest")
    state_output = (store.root / matrix_ref.location).resolve()
    receipt = scout_result["sandbox_receipt"]
    prepared = PreparedGeneDiscovery(
        candidates=prepared_inputs.candidates,
        effects=effects,
        labels=prepared_inputs.labels,
        checkpoint_sha256=binding.checkpoint_sha256,
        state_image_reference=binding.image_reference,
        state_image_digest=str(receipt["image_digest"]),
        state_output_sha256=matrix_ref.hash,
        train_count=len(target_mapping["train_candidate_ids"]) if target_mapping else 0,
        calibration_r2=target_mapping["training_r2"] if target_mapping else 0.0,
        calibration_alpha=target_mapping["selected_alpha"] if target_mapping else None,
        state_output=state_output,
        dataset_id=prepared_inputs.dataset_id,
    )
    split_manifest_digest = (
        prepared_inputs.split_manifest_digest if prepared_inputs.labels is None else None
    )

    bridge_payload["granted_artifacts"] = [
        ref.model_dump(mode="json") for ref in scout_response.artifacts
    ]
    bridge_config.write_bytes(_json_bytes(bridge_payload))
    if research_protocol is not None:
        from .research_rounds import run_research_rounds

        effective_tools = effective_adaptive_tools(tool_ids, research_protocol)
        run_id = f"gene-adaptive-{uuid.uuid4().hex[:10]}"
        research_result = run_research_rounds(
            run_dir=paths.run_dir,
            run_id=run_id,
            protocol=research_protocol,
            bridge_payload=bridge_payload,
            tool_ids=effective_tools,
            ledger=ledger,
            rounds=rounds,
            seed=_adaptive_seed(prepared, ledger),
            candidates=prepared.candidates,
            agent=agent,
            model=model,
            thinking=thinking,
            session_timeout_s=session_timeout_s,
            network_environment=pi_environment,
            pi_audit_directory=pi_audit_directory,
            prompts=prompts or _GENE_EXPERIMENT.prompts,
            task_context={
                "dataset": prepared.dataset_id,
                "phenotype": PHENOTYPE,
                "objective": "rank genes likely to be PerturbHD hits",
                **(
                    {"metric": _metric_instruction(grading)}
                    if prepared.labels is not None and grading.metrics != _DEFAULT_GRADING.metrics
                    else {}
                ),
                "scout_response_manifest_artifact_id": scout_body["artifact"]["id"],
                "effect_semantics": "TRAIN-only signed target phenotype prediction"
                if target_scoring is not None
                else "global mean absolute expression change",
            },
            proposal_top_k=proposal_top_k
            or math.ceil(grading.metrics.budget_fraction * len(prepared.candidates)),
        )
        _run_adaptive_prepared_demo(
            prepared,
            run_dir=paths.run_dir,
            runtime=None,
            evaluator=(
                build_evaluator_image(prepared, grading) if prepared.labels is not None else None
            ),
            ledger=ledger,
            rounds=rounds,
            model=model,
            agent=agent,
            thinking=thinking,
            grading=grading,
            config_digest=config_digest,
            tool_ids=effective_tools,
            research_result=research_result,
            research_run_id=run_id,
            split_manifest_digest=split_manifest_digest,
        )
        return paths.run_dir / "demo_run.json"
    bridge = bio_external_bridge(
        factory="examples.bio.adaptive_vc:create_adaptive_state_executor",
        config=bridge_config,
        tool_ids=tool_ids,
        max_tool_calls=None,
    )
    from .agent import build_gene_discovery_pi_runtime

    runtime = build_gene_discovery_pi_runtime(
        agent=agent,
        model=model,
        bridge=bridge,
        thinking=thinking,
        timeout_s=session_timeout_s,
        environment=pi_environment,
        workspace_root=paths.run_dir / "agent-workspaces",
        audit_directory=pi_audit_directory,
    )
    evaluator = build_evaluator_image(prepared, grading) if prepared.labels is not None else None
    try:
        _run_adaptive_prepared_demo(
            prepared,
            run_dir=paths.run_dir,
            runtime=runtime,
            evaluator=evaluator,
            ledger=ledger,
            rounds=rounds,
            model=model,
            agent=agent,
            thinking=thinking,
            grading=grading,
            config_digest=config_digest,
            prompts=prompts,
            tool_ids=tool_ids,
            scout_manifest_id=scout_body["artifact"]["id"],
            proposal_top_k=proposal_top_k,
            target_scoring_active=target_scoring is not None,
            database_sources=tuple(database_report["active_sources"]) if database_report else (),
            split_manifest_digest=split_manifest_digest,
        )
    finally:
        runtime.close()
    return paths.run_dir / "demo_run.json"


def _adaptive_seed(
    prepared: PreparedGeneDiscovery, ledger: AdaptiveVCBudgetLedger
) -> RankingStrategy:
    scout_call = ledger.snapshot()["calls"][0]
    seed = rank_vc_effects(prepared.candidates, prepared.effects)
    return RankingStrategy(
        strategy_id="vc-scout-seed",
        ranking=seed.ranking,
        revision=0,
        rationale="VC scout effect descending; candidate id ascending for ties.",
        state_evidence_refs=(scout_call["evidence_artifact_id"],),
    )


def _run_adaptive_prepared_demo(
    prepared: PreparedGeneDiscovery,
    *,
    run_dir: Path,
    runtime: ExternalAgentRuntime | None,
    evaluator: AggregateRunner | None,
    ledger: AdaptiveVCBudgetLedger,
    rounds: int,
    model: str,
    thinking: str,
    grading: BioGradingConfig,
    config_digest: str | None,
    prompts: BioPromptConfig | None = None,
    tool_ids: tuple[str, ...] = ("state_predict",),
    scout_manifest_id: str | None = None,
    proposal_top_k: int | None = None,
    database_sources: tuple[str, ...] = (),
    target_scoring_active: bool = False,
    research_result: tuple[RankingStrategy, tuple[AgentProposalTrace, ...], list[dict[str, Any]]]
    | None = None,
    research_run_id: str | None = None,
    agent: str = "codex_via_pi",
    split_manifest_digest: str | None = None,
) -> dict[str, Any]:
    """Accept evidence-driven rankings without exposing evaluation during the episode."""

    prompts = prompts if prompts is not None else _GENE_EXPERIMENT.prompts
    run_dir.mkdir(parents=True, exist_ok=True)
    traces: list[AgentProposalTrace] = []
    budget_count = math.ceil(grading.metrics.budget_fraction * len(prepared.candidates))
    head = _adaptive_seed(prepared, ledger)
    strategies = [head]
    proposer = (
        ExternalAgentRankingProposer(
            runtime,
            candidates=prepared.candidates,
            tool_ids=tool_ids,
            task_prefix=f"perturbhd-{prepared.dataset_id}-adaptive-state",
            audit_directory=run_dir / "agent-audit",
            require_tool_use=False,
            prompts=prompts,
            task_context={
                "active_database_sources": list(database_sources),
                "dataset": prepared.dataset_id,
                "phenotype": PHENOTYPE,
                "objective": "rank genes likely to be PerturbHD hits",
                **({"metric": _metric_instruction(grading)} if evaluator is not None else {}),
                "discovery_budget_count": budget_count,
                "tool_policy": prompts.adaptive_tool_instruction,
                "hidden_evaluation_policy": "No metric is returned until the episode ends."
                if evaluator is not None
                else "This run ends with a prediction and does not perform evaluation.",
                "feedback_mode": "evidence_only",
                "effect_semantics": "TRAIN-only signed target phenotype prediction"
                if target_scoring_active
                else "global mean absolute expression change; not target-specific",
                "scout_response_manifest_artifact_id": scout_manifest_id,
                "state_rounds_total": rounds,
                "state_rounds_remaining": rounds - len(ledger.snapshot()["calls"]),
            },
            task_context_provider=lambda: {"vc_evidence": ledger.snapshot()},
            trace_sink=traces.append,
            proposal_top_k=proposal_top_k or budget_count,
        )
        if research_result is None
        else None
    )
    head = (
        proposer(
            ProposalContext(accepted_head=head, gold_free_artifact_refs=head.state_evidence_refs)
        )
        if research_result is None
        else research_result[0]
    )
    if research_result is not None:
        traces.extend(research_result[1])
        if len(research_result[2]) != rounds - 1 or any(
            record["phase"] != "closed" for record in research_result[2]
        ):
            raise RuntimeError("research protocol is incomplete; no evaluation is released")
    snapshot = ledger.snapshot()
    state_calls = [
        item for trace in traces for item in trace.tool_evidence if item.tool_id == "state_predict"
    ]
    if len(state_calls) < rounds - 1:
        raise RuntimeError(
            "Agent must complete all remaining STATE rounds before its final solution"
        )
    if len(snapshot["calls"]) != rounds or any(
        call["status"] != "completed" for call in snapshot["calls"]
    ):
        raise RuntimeError("STATE forward rounds did not complete; no evaluation is released")
    strategies.append(head)

    automatic = RankingStrategy(
        strategy_id="state-accumulated-auto",
        revision=0,
        ranking=rank_vc_effects(
            prepared.candidates,
            {gene: row["effect_mean"] for gene, row in snapshot["evidence"].items()},
        ).ranking,
    )
    final_evaluation = comparison = None
    if evaluator is not None:
        final_evaluation, comparison = _evaluate_adaptive_rankings(
            evaluator, grading, prepared.candidates, automatic, strategies[0], head
        )
    payload = {
        "schema_version": 3,
        "kind": "state_gene_discovery_demo",
        "run_id": research_run_id or f"gene-adaptive-{uuid.uuid4().hex[:10]}",
        **(
            {"research_protocol": "hypothesis_loop_v1", "research_records": research_result[2]}
            if research_result is not None
            else {}
        ),
        "task": {
            "name": "gene discovery",
            "dataset": prepared.dataset_id,
            "phenotype": PHENOTYPE,
            "split": (
                "validation; hidden until episode end" if evaluator is not None else "validation"
            ),
            "candidate_count": len(prepared.candidates),
            "metrics": _metric_labels(grading) if evaluator is not None else [],
        },
        "runtime": {
            "agent": agent.replace("_", "-"),
            "model": model,
            "thinking": thinking,
            "allowed_tools": list(tool_ids),
            "rounds_requested": rounds,
            "round_unit": "state_forward_including_scout",
            "state_rounds_completed": len(snapshot["calls"]),
            "agent_sessions": rounds - 1 if research_result is not None else 1,
            "locked": True,
            "accepted_head": head.strategy_id,
        },
        "provenance": {
            "state_checkpoint_sha256": prepared.checkpoint_sha256,
            "state_image_reference": prepared.state_image_reference,
            "state_image_digest": prepared.state_image_digest,
            "hidden_labels_visible_to_agent": False,
            "evaluation_calls_during_episode": 0,
            "final_evaluation_calls": int(evaluator is not None),
            **(
                {
                    "perturbhd_revision": PERTURBHD_REVISION,
                    "grading_config_digest": grading.digest,
                    "evaluation_sandbox": "rootless Podman, network=none, read-only, digest-pinned",
                }
                if evaluator is not None
                else {"candidate_split_manifest_digest": split_manifest_digest}
            ),
            "config_digest": config_digest,
        },
        "inference_budget": ledger.snapshot(),
        "automatic_ranking": list(automatic.ranking),
        "final_prediction": {
            "strategy_id": head.strategy_id,
            "candidate_ids": list(head.ranking),
            "rationale": head.rationale,
        },
        **(
            {"comparison": comparison}
            if comparison is not None
            else {"evaluation_status": "skipped"}
        ),
        "state_forward_calls": snapshot["calls"],
        "round_records_kind": "scout_and_final_rankings",
        "rounds": _adaptive_round_records(strategies, traces, final_evaluation),
        "updated_at": time.time(),
    }
    return _write_payload(run_dir, payload)


def _evaluate_adaptive_rankings(
    evaluator: AggregateRunner,
    grading: BioGradingConfig,
    candidates: Sequence[str],
    automatic: RankingStrategy,
    scout: RankingStrategy,
    head: RankingStrategy,
) -> tuple[AggregateMetrics, dict[str, Any]]:
    evaluation_index = tuple(EvaluationKey(candidate, PHENOTYPE) for candidate in candidates)
    evaluation_budget = grading.validation_budget()
    evaluation_budget.claim()
    compared = run_aggregate(
        evaluator,
        {
            "state_accumulated_auto": _ranking_submission(automatic, evaluation_index),
            "vc_scout": _ranking_submission(scout, evaluation_index),
            "agent_adaptive": _ranking_submission(head, evaluation_index),
        },
    )
    final_evaluation = compared["agent_adaptive"]
    initial_evaluation = compared["vc_scout"]
    return final_evaluation, {
        "agent_minus_automatic": {
            "recall_at_budget": final_evaluation.recall_at_budget
            - compared["state_accumulated_auto"].recall_at_budget,
            "recall_at_fdr": final_evaluation.recall_at_fdr
            - compared["state_accumulated_auto"].recall_at_fdr,
        },
        "state_accumulated_auto": {
            "recall_at_budget": compared["state_accumulated_auto"].recall_at_budget,
            "recall_at_fdr": compared["state_accumulated_auto"].recall_at_fdr,
        },
        "vc_scout": {
            "recall_at_budget": initial_evaluation.recall_at_budget,
            "recall_at_fdr": initial_evaluation.recall_at_fdr,
        },
        "agent_adaptive": {
            "recall_at_budget": final_evaluation.recall_at_budget,
            "recall_at_fdr": final_evaluation.recall_at_fdr,
        },
        "delta": {
            "recall_at_budget": (
                final_evaluation.recall_at_budget - initial_evaluation.recall_at_budget
            ),
            "recall_at_fdr": final_evaluation.recall_at_fdr - initial_evaluation.recall_at_fdr,
        },
        "evaluator_invocations": 1,
        "resource_note": (
            "state_accumulated_auto and agent_adaptive use the identical accumulated STATE "
            "evidence; vc_scout uses only the first forward. With unequal candidate "
            "allocations the automatic comparator is conditional on Agent allocation."
        ),
    }


def _ranking_submission(
    strategy: RankingStrategy,
    evaluation_index: tuple[EvaluationKey, ...],
) -> RankingSubmission:
    size = len(strategy.ranking)
    return RankingSubmission.validate(
        tuple(
            RankingRow(candidate, PHENOTYPE, float(size - rank))
            for rank, candidate in enumerate(strategy.ranking)
        ),
        evaluation_index,
    )


def _adaptive_round_records(
    strategies: Sequence[RankingStrategy],
    traces: Sequence[AgentProposalTrace],
    final_evaluation: AggregateMetrics | RevisionEvaluation | None,
) -> list[dict[str, Any]]:
    trace_by_strategy = {trace.strategy_id: trace for trace in traces}
    records = []
    for index, strategy in enumerate(strategies):
        trace = trace_by_strategy.get(strategy.strategy_id)
        metrics = {}
        reason = "prediction only" if final_evaluation is None else "evaluation withheld"
        is_final = index == len(strategies) - 1
        if is_final and final_evaluation is not None:
            reason = "hidden evaluation"
            metrics = {
                "recall_at_budget": final_evaluation.recall_at_budget,
                "recall_at_fdr": final_evaluation.recall_at_fdr,
            }
        records.append(
            {
                "round": index,
                "strategy_id": strategy.strategy_id,
                "parent_id": strategy.parent_id,
                "status": "final" if is_final else "proposed",
                "reason": reason,
                "rationale": strategy.rationale,
                "ranking_top10": list(strategy.ranking[:10]),
                "metrics": metrics,
                "tool_evidence": []
                if trace is None
                else [
                    {
                        "tool": item.tool_id,
                        "call_id": item.call_id,
                        "queried_candidates": list(item.arguments.get("candidate_ids", ())),
                        "artifact_refs": list(item.artifact_refs),
                        "top_effects": _top_effects(item.observation),
                        "proposal_effects": _proposal_effects(
                            item.observation, strategy.ranking[:10]
                        ),
                    }
                    for item in trace.tool_evidence
                ],
            }
        )
    return records


def _load_precomputed_state_evidence(
    prepared_inputs: PreparedGeneDiscoveryInputs,
    state_tool_path: Path,
    *,
    binding: StateModelBinding | None = None,
) -> PreparedGeneDiscovery:
    """Reuse a legacy real STATE run only when its published provenance still binds."""

    source = state_tool_path.resolve()
    if not source.is_file() or source.name != "state-tool.json":
        raise FileNotFoundError(f"precomputed STATE evidence is missing: {source}")
    demo_path = source.parent / "demo_run.json"
    if not demo_path.is_file():
        raise FileNotFoundError(f"precomputed STATE demo receipt is missing: {demo_path}")
    tool = json.loads(source.read_text(encoding="utf-8"))
    demo = json.loads(demo_path.read_text(encoding="utf-8"))
    provenance = demo.get("provenance")
    if not isinstance(tool, Mapping) or not isinstance(provenance, Mapping):
        raise ValueError("precomputed STATE evidence has an invalid schema")
    candidates = tuple(str(item) for item in tool.get("candidates", ()))
    if candidates != prepared_inputs.candidates:
        raise ValueError("precomputed STATE evidence has a different candidate vocabulary")
    raw_effects = tool.get("effects")
    if not isinstance(raw_effects, Mapping) or set(raw_effects) != set(candidates):
        raise ValueError("precomputed STATE evidence has incomplete candidate effects")
    effects = {gene: float(raw_effects[gene]) for gene in candidates}
    if any(not math.isfinite(value) for value in effects.values()):
        raise ValueError("precomputed STATE evidence contains a non-finite effect")
    output = Path(str(tool.get("state_output", ""))).resolve()
    if not output.is_file() or not output.is_relative_to(source.parent):
        raise ValueError("precomputed STATE output is not bound to its source run")
    output_sha256 = _file_sha256(output)
    expected = {
        "state_checkpoint_sha256": prepared_inputs.checkpoint_sha256,
        "state_output_sha256": output_sha256,
        "state_image_reference": str(tool.get("state_image_reference", "")),
        "state_image_digest": str(tool.get("state_image_digest", "")),
    }
    if not expected["state_image_reference"] or not expected["state_image_digest"].startswith(
        "sha256:"
    ):
        raise ValueError("precomputed STATE evidence has an invalid image identity")
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("precomputed STATE evidence does not match its published provenance")
    if binding is not None and expected["state_image_reference"] != binding.image_reference:
        raise ValueError("precomputed STATE evidence uses a different runtime binding")
    if tool.get("state_revision") != prepared_inputs.checkpoint_sha256:
        raise ValueError("precomputed STATE evidence uses a different checkpoint")
    return PreparedGeneDiscovery(
        candidates=candidates,
        effects=effects,
        labels=prepared_inputs.labels,
        checkpoint_sha256=prepared_inputs.checkpoint_sha256,
        state_image_reference=expected["state_image_reference"],
        state_image_digest=expected["state_image_digest"],
        state_output_sha256=output_sha256,
        train_count=int(provenance["calibration_examples"]),
        calibration_r2=float(provenance["calibration_r2"]),
        state_output=output,
        dataset_id=prepared_inputs.dataset_id,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_prepared_demo(
    prepared: PreparedGeneDiscovery,
    *,
    run_dir: Path,
    runtime: ExternalAgentRuntime,
    evaluator: AggregateRunner,
    rounds: int,
    model: str,
    thinking: str = DEFAULT_THINKING,
    memory_mode: MemoryMode | str = MemoryMode.OFF,
    memory_profile: str = "semantic",
    memory_cross_run: bool = False,
    memory_backend: str | None = None,
    memory_backend_config: Mapping[str, Any] | None = None,
    grading: BioGradingConfig = _DEFAULT_GRADING,
    tool_ids: tuple[str, ...] = _GENE_EXPERIMENT.tool_ids,
    config_digest: str | None = None,
    prompts: BioPromptConfig | None = None,
    agent: str = "codex_via_pi",
) -> dict[str, Any]:
    prompts = prompts if prompts is not None else _GENE_EXPERIMENT.prompts
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts = ArtifactStore(run_dir / "artifacts")
    seed_evidence = artifacts.ref(
        artifacts.put(
            _json_bytes(
                {
                    "kind": "vc_ridge_baseline",
                    "score_semantics": "calibrated predicted mean difference descending",
                    "labels_used": False,
                }
            ),
            type_="application/vnd.alphaapollo.bio.seed+json",
            created_by="apollo-bio-gene-demo",
        )
    )
    traces: list[AgentProposalTrace] = []
    run_id = f"gene-state-{uuid.uuid4().hex[:10]}"
    budget_count = math.ceil(grading.metrics.budget_fraction * len(prepared.candidates))
    mode = MemoryMode(memory_mode)
    with BioMemorySession(
        BioMemoryConfig(
            task_id=_memory_task_id(
                "gene",
                prepared.dataset_id,
                prepared.candidates,
                PHENOTYPE,
            ),
            run_id=run_id,
            journal_path=run_dir / "reasoning-memory.jsonl",
            discovery_budget_count=budget_count,
            mode=mode,
            profile=memory_profile,
            cross_run=memory_cross_run,
            persistent_backend=(memory_backend or "mem0")
            if mode is MemoryMode.PERSISTENT
            else memory_backend,
            persistent_config=memory_backend_config,
        )
    ) as memory_session:
        proposer = ExternalAgentRankingProposer(
            runtime,
            candidates=prepared.candidates,
            tool_ids=tool_ids,
            task_prefix=f"perturbhd-{prepared.dataset_id}-state",
            prompts=prompts,
            task_context={
                "dataset": prepared.dataset_id,
                "phenotype": PHENOTYPE,
                "objective": "rank genes likely to be PerturbHD hits",
                "metric": _metric_instruction(grading),
                "discovery_budget_count": budget_count,
                "only_tool": "state_predict",
                "tool_policy": prompts.fixed_tool_instruction,
                "tool_call_example": {
                    "candidate_ids": list(prepared.candidates),
                },
                "effect_direction": "larger predicted pathway change is stronger evidence",
                "benchmark_scope": (
                    "compatibility-filtered real validation slice; not leaderboard-comparable"
                ),
            },
            trace_sink=traces.append,
            proposal_top_k=min(10, len(prepared.candidates)),
            reasoning_context_provider=(
                memory_session.recall if mode is not MemoryMode.OFF else None
            ),
            scratchpad_sink=(
                lambda content, source_event_id: memory_session.sync_scratchpad(
                    content,
                    source_event_id=source_event_id,
                )
            )
            if mode is not MemoryMode.OFF and memory_session.config.resolved_profile.scratchpad
            else None,
            aggregate_history_window=(
                memory_session.config.history_window if mode is not MemoryMode.OFF else None
            ),
        )
        client = SandboxedRankingClient(
            runner=evaluator,
            candidates=prepared.candidates,
            phenotype=PHENOTYPE,
            artifacts=artifacts,
            validation_budget=grading.validation_budget(),
        )
        evolution = StateEvolutionRunner(
            candidates=prepared.candidates,
            proposer=proposer,
            scientific_client=client,
            event_log=run_dir / "trajectory.jsonl",
            artifact_store=artifacts,
            run_id=run_id,
            result_observer=(memory_session.observe if mode is not MemoryMode.OFF else None),
        )
        vc_seed = rank_vc_effects(prepared.candidates, prepared.effects)
        seed = RankingStrategy(
            strategy_id="vc-ridge-seed",
            ranking=vc_seed.ranking,
            revision=0,
            rationale=(
                "VC-only Ridge baseline: calibrated predicted mean difference descending, "
                "candidate id ascending for ties."
            ),
            state_evidence_refs=(seed_evidence.id,),
        )
        results = [evolution.seed(seed)]
        _write_demo_view(
            run_dir,
            prepared,
            evolution,
            results,
            traces,
            model,
            thinking,
            agent=agent,
            tool_ids=tool_ids,
            config_digest=config_digest,
            grading=grading,
        )
        for _ in range(rounds):
            results.append(evolution.evolve())
            _write_demo_view(
                run_dir,
                prepared,
                evolution,
                results,
                traces,
                model,
                thinking,
                agent=agent,
                tool_ids=tool_ids,
                config_digest=config_digest,
                grading=grading,
            )
        if not any(result.candidate is not None for result in results[1:]):
            raise RuntimeError(
                "all ranking proposals failed before scientific evaluation; "
                "inspect the external-Agent and MCP configuration"
            )
        evolution.lock()
        return _write_demo_view(
            run_dir,
            prepared,
            evolution,
            results,
            traces,
            model,
            thinking,
            agent=agent,
            tool_ids=tool_ids,
            config_digest=config_digest,
            grading=grading,
        )


def _memory_task_id(
    domain: str,
    dataset_id: str,
    candidates: Sequence[str],
    phenotype: str,
) -> str:
    identity = _json_bytes(
        {
            "domain": domain,
            "dataset": dataset_id,
            "candidates": sorted(candidates),
            "phenotype": phenotype,
        }
    )
    return f"{domain}-{hashlib.sha256(identity).hexdigest()[:16]}"


def _write_demo_view(
    run_dir: Path,
    prepared: PreparedGeneDiscovery,
    evolution: StateEvolutionRunner,
    results: Sequence[Any],
    traces: Sequence[AgentProposalTrace],
    model: str,
    thinking: str,
    *,
    agent: str = "codex_via_pi",
    tool_ids: tuple[str, ...] = _GENE_EXPERIMENT.tool_ids,
    config_digest: str | None = None,
    grading: BioGradingConfig = _DEFAULT_GRADING,
) -> dict[str, Any]:
    trace_by_strategy = {trace.strategy_id: trace for trace in traces}
    rounds: list[dict[str, Any]] = []
    cumulative_calls = 0
    cumulative_genes: set[str] = set()
    cumulative_artifacts: set[str] = set()
    for index, result in enumerate(results):
        strategy = result.candidate
        trace = trace_by_strategy.get(strategy.strategy_id) if strategy is not None else None
        evidence = []
        if trace is not None:
            for item in trace.tool_evidence:
                queried = tuple(str(value) for value in item.arguments.get("candidate_ids", ()))
                cumulative_calls += 1
                cumulative_genes.update(queried)
                cumulative_artifacts.update(item.artifact_refs)
                evidence.append(
                    {
                        "tool": item.tool_id,
                        "call_id": item.call_id,
                        "queried_candidates": list(queried),
                        "artifact_refs": list(item.artifact_refs),
                        "top_effects": _top_effects(item.observation),
                        "proposal_effects": _proposal_effects(
                            item.observation, strategy.ranking[:10]
                        ),
                    }
                )
        evaluation = result.evaluation
        rounds.append(
            {
                "round": index,
                "strategy_id": strategy.strategy_id if strategy else "proposal-failed",
                "parent_id": strategy.parent_id if strategy else None,
                "status": "accepted" if result.accepted else "rejected",
                "reason": result.reason,
                "rationale": strategy.rationale if strategy else "",
                "ranking_top10": list(strategy.ranking[:10]) if strategy else [],
                "metrics": (
                    {
                        "recall_at_budget": evaluation.recall_at_budget,
                        "recall_at_fdr": evaluation.recall_at_fdr,
                    }
                    if evaluation is not None
                    else {}
                ),
                "tool_evidence": evidence,
                "cumulative": {
                    "state_calls": cumulative_calls,
                    "unique_candidates_inspected": len(cumulative_genes),
                    "artifacts": len(cumulative_artifacts),
                },
            }
        )
    payload = {
        "schema_version": 1,
        "kind": "state_gene_discovery_demo",
        "run_id": evolution.state.run_id,
        "task": {
            "name": "gene discovery",
            "dataset": prepared.dataset_id,
            "phenotype": PHENOTYPE,
            "split": "validation",
            "candidate_count": len(prepared.candidates),
            "scope_note": "PerturbHD-derived STATE-compatible slice; not leaderboard-comparable",
            "metrics": _metric_labels(grading),
        },
        "runtime": {
            "agent": agent.replace("_", "-"),
            "model": model,
            "thinking": thinking,
            "allowed_tools": list(tool_ids),
            "rounds_requested": max(0, len(results) - 1),
            "locked": evolution.state.locked,
            "accepted_head": evolution.state.head.strategy_id if evolution.state.head else None,
        },
        "provenance": {
            "state_checkpoint_sha256": prepared.checkpoint_sha256,
            "state_image_reference": prepared.state_image_reference,
            "state_image_digest": prepared.state_image_digest,
            "state_output_sha256": prepared.state_output_sha256,
            "perturbhd_revision": PERTURBHD_REVISION,
            "calibration_split": "train",
            "calibration_examples": prepared.train_count,
            "calibration_r2": prepared.calibration_r2,
            "hidden_labels_visible_to_agent": False,
            "grading_config_digest": grading.digest,
            "evaluation_sandbox": "rootless Podman, network=none, read-only, digest-pinned",
            "config_digest": config_digest,
        },
        "rounds": rounds,
        "updated_at": time.time(),
    }
    _hydrate_payload_evidence(payload, run_dir)
    return _write_payload(run_dir, payload)


def hydrate_demo_evidence(run_dir: Path) -> dict[str, Any]:
    """Repair the external-call/MCP-call identity seam from stored STATE artifacts."""

    destination = Path(run_dir) / "demo_run.json"
    payload = json.loads(destination.read_text(encoding="utf-8"))
    _hydrate_payload_evidence(payload, Path(run_dir))
    return _write_payload(Path(run_dir), payload)


def _hydrate_payload_evidence(payload: dict[str, Any], run_dir: Path) -> None:
    artifacts = _ordered_state_artifacts(run_dir)
    cursor = 0
    cumulative_calls = 0
    cumulative_genes: set[str] = set()
    cumulative_artifacts: set[str] = set()
    for round_record in payload["rounds"]:
        for evidence in round_record["tool_evidence"]:
            if cursor < len(artifacts):
                artifact = artifacts[cursor]
                cursor += 1
                if not evidence["artifact_refs"]:
                    evidence["artifact_refs"] = [artifact["id"]]
                if not evidence["top_effects"]:
                    evidence["top_effects"] = _rank_effects(artifact["effects"])
                if not evidence.get("proposal_effects"):
                    evidence["proposal_effects"] = _proposal_effects_from_map(
                        artifact["effects"], round_record["ranking_top10"]
                    )
            cumulative_calls += 1
            cumulative_genes.update(evidence["queried_candidates"])
            cumulative_artifacts.update(evidence["artifact_refs"])
        round_record["cumulative"] = {
            "state_calls": cumulative_calls,
            "unique_candidates_inspected": len(cumulative_genes),
            "artifacts": len(cumulative_artifacts),
        }
    payload["response_matrix_view"] = _response_matrix_view(
        run_dir / "private-preparation" / "state-predicted.h5ad"
    )
    payload["gene_locus_view"] = load_gene_locus_view(run_dir / "gene-loci.json")


def _response_matrix_view(
    matrix_path: Path,
    *,
    displayed_cells: int = 8,
    displayed_features: int = 12,
) -> dict[str, Any]:
    """Extract a small, auditable UI projection from the raw STATE matrix."""

    if not matrix_path.is_file():
        return {
            "available": False,
            "reason": "STATE response matrix was not retained with this run",
        }

    import anndata as ad
    import numpy as np

    matrix = ad.read_h5ad(matrix_path, backed="r")
    labels = matrix.obs["gene"].astype(str).to_numpy()
    control_rows = np.flatnonzero(labels == CONTROL)
    if not len(control_rows):
        raise ValueError("STATE response matrix has no control cells")
    control_mean = np.asarray(matrix.X[control_rows]).mean(axis=0)
    profiles: dict[str, Any] = {}
    for gene in sorted(set(labels) - {CONTROL}):
        gene_rows = np.flatnonzero(labels == gene)
        mean_delta = np.asarray(matrix.X[gene_rows]).mean(axis=0) - control_mean
        feature_order = np.lexsort((np.arange(matrix.n_vars), -np.abs(mean_delta)))
        feature_indexes = feature_order[: min(displayed_features, matrix.n_vars)]
        sample_positions = np.linspace(
            0,
            len(gene_rows) - 1,
            min(displayed_cells, len(gene_rows)),
            dtype=int,
        )
        sampled_rows = gene_rows[sample_positions]
        values = (
            np.asarray(matrix.X[sampled_rows])[:, feature_indexes] - control_mean[feature_indexes]
        )
        scale = float(np.max(np.abs(values))) if values.size else 0.0
        profiles[gene] = {
            "feature_ids": [str(matrix.var_names[index]) for index in feature_indexes],
            "values": np.round(values, 5).tolist(),
            "scale": scale,
            "source_cell_count": int(len(gene_rows)),
            "source_feature_count": int(matrix.n_vars),
        }
    return {
        "available": True,
        "kind": "state_raw_response_projection",
        "transform": "predicted_cell_minus_control_mean",
        "sampling": "evenly_spaced_rows",
        "displayed_cells": displayed_cells,
        "displayed_features": displayed_features,
        "feature_semantics": "STATE feature IDs; checkpoint var_names are not gene symbols",
        "profiles": profiles,
    }


def _ordered_state_artifacts(run_dir: Path) -> list[dict[str, Any]]:
    root = run_dir / "tool-artifacts"
    records: list[tuple[int, str, dict[str, Any]]] = []
    for path in root.rglob("*") if root.is_dir() else ():
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if payload.get("kind") != "state_response":
            continue
        effects = payload.get("data", {}).get("effects")
        if not isinstance(effects, Mapping):
            continue
        records.append((path.stat().st_mtime_ns, path.name, dict(effects)))
    records.sort(key=lambda item: (item[0], item[1]))
    return [{"id": name, "effects": effects} for _, name, effects in records]


def _write_payload(run_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    destination = run_dir / "demo_run.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(_json_bytes(payload))
    os.replace(temporary, destination)
    return payload


def _top_effects(observation: str) -> list[dict[str, Any]]:
    return _rank_effects(_effect_map(observation))


def _proposal_effects(observation: str, candidates: Sequence[str]) -> list[dict[str, Any]]:
    return _proposal_effects_from_map(_effect_map(observation), candidates)


def _effect_map(observation: str) -> dict[str, float]:
    try:
        value = json.loads(observation)
    except (TypeError, json.JSONDecodeError):
        return {}

    def find(item: Any) -> Mapping[str, Any] | None:
        if isinstance(item, Mapping):
            effects = item.get("effects")
            if isinstance(effects, Mapping):
                return effects
            for child in item.values():
                found = find(child)
                if found is not None:
                    return found
        if isinstance(item, list):
            for child in item:
                found = find(child)
                if found is not None:
                    return found
        return None

    effects = find(value)
    if effects is None:
        return {}
    try:
        return {str(gene): float(effect) for gene, effect in effects.items()}
    except (TypeError, ValueError):
        return {}


def _proposal_effects_from_map(
    effects: Mapping[str, Any], candidates: Sequence[str]
) -> list[dict[str, Any]]:
    selected = []
    for gene in candidates:
        if gene not in effects:
            continue
        try:
            effect = float(effects[gene])
        except (TypeError, ValueError):
            continue
        selected.append({"gene": gene, "effect": effect})
    return selected


def _rank_effects(effects: Mapping[str, Any]) -> list[dict[str, Any]]:
    ranked = sorted(
        ((str(gene), float(effect)) for gene, effect in effects.items()),
        key=lambda item: (-item[1], item[0]),
    )
    return [{"gene": gene, "effect": effect} for gene, effect in ranked[:5]]


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


_EVALUATOR_PROGRAM = r"""#!/usr/local/bin/python3
import json, math, sys
protected=json.load(open("/opt/perturb-hd/labels.json", encoding="utf-8"))
request=json.load(sys.stdin)
expected=set(protected["labels"])
out={}
for name, rows in request["submissions"].items():
    if len(rows)!=len(expected) or {row["pert"] for row in rows}!=expected:
        raise SystemExit(2)
    if any(row["pheno"]!=protected["phenotype"] for row in rows):
        raise SystemExit(2)
    ranked=sorted(rows, key=lambda row: row["hit_score"], reverse=True)
    hits=[bool(protected["labels"][row["pert"]]) for row in ranked]
    positives=sum(hits)
    k=math.ceil(protected["budget"]*len(hits))
    recall_budget=sum(hits[:k])/positives
    recall_fdr=0.0
    found=0
    for index, hit in enumerate(hits, 1):
        found+=hit
        if (index-found)/index<=protected["fdr"]:
            recall_fdr=max(recall_fdr, found/positives)
    out[name]={"recall_at_budget":recall_budget,"recall_at_fdr":recall_fdr}
json.dump({"schema_version":1,"aggregates":out}, sys.stdout, separators=(",",":"))
"""


__all__ = [
    "GeneDiscoveryInputs",
    "PreparedGeneDiscovery",
    "SandboxedRankingClient",
    "build_evaluator_image",
    "create_state_only_executor",
    "hydrate_demo_evidence",
    "run_gene_discovery",
    "write_state_bridge_config",
]
