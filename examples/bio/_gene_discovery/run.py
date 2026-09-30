"""Compose fixed-evidence and adaptive STATE gene-discovery runs.

This module owns the scientific session lifecycle: tool binding, protected
assessment, and the two coordinators. Fixed-evidence revisions receive aggregate
feedback; adaptive inference withholds it until the episode ends. Reporting is
owned by report.py; neither path releases hidden labels to the external agent.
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
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.bio import (
    StateModelBinding,
    load_state_inference_receipt,
    load_state_model_binding,
    rank_vc_effects,
    run_state_inference,
    state_inference_output_is_reusable,
    state_inference_receipt_path,
)
from alphaapollo.common.execution.bio.evolution import (
    ProposalContext,
    RankingStrategy,
    RevisionEvaluation,
    StateEvolutionRunner,
)
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    StatePrediction,
)
from alphaapollo.common.execution.tools.bio.mcp import bio_external_bridge
from alphaapollo.common.grader.bio import (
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
from alphaapollo.data_preprocess.bio import (
    CONTROL,
    PERTURBHD_REVISION,
    PHENOTYPE,
    GeneDiscoveryInputs,
    PreparedGeneDiscovery,
    PreparedGeneDiscoveryInputs,
    load_gene_discovery_evidence,
    prepare_gene_discovery_inputs,
)
from alphaapollo.data_preprocess.bio.prepare_gene_discovery import SPLIT_COLUMN
from alphaapollo.data_preprocess.bio.target_scoring import TargetScoringConfig
from alphaapollo.evolving.memory import MemoryMode
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime
from alphaapollo.workflows.memory.bio import BioMemoryConfig, BioMemorySession
from alphaapollo.workflows.resources import validate_external_runtime_config

from ..adaptive_vc import (
    AdaptiveVCBudget,
    AdaptiveVCBudgetLedger,
    create_adaptive_state_executor,
)
from ..agent import AgentProposalTrace, ExternalAgentRankingProposer, bio_external_runtime_config
from ..config import GeneDiscoveryRunConfig, load_bio_experiment_config
from ..prompts import BioPromptConfig
from ..tool_config import AnalysisToolConfig, validate_adaptive_tools
from .report import _json_bytes, _proposal_effects, _top_effects, _write_demo_view, _write_payload

_GENE_EXPERIMENT = load_bio_experiment_config("gene_discovery")
_DEFAULT_GRADING = _GENE_EXPERIMENT.grading
DEFAULT_BUDGET = _DEFAULT_GRADING.metrics.budget_fraction
DEFAULT_FDR = _DEFAULT_GRADING.metrics.fdr_target
DEFAULT_MODEL = _GENE_EXPERIMENT.model
DEFAULT_ROUNDS = _GENE_EXPERIMENT.rounds
DEFAULT_THINKING = _GENE_EXPERIMENT.reasoning_effort
DEFAULT_FIXED_TOOL_MAX_CALLS = 8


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
                "score_direction": "higher_is_better",
                "execution_mode": "cached_response",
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
        "phenotype": prepared.phenotype,
        "split_column": prepared.split_column,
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

    protected = {
        "phenotype": prepared.phenotype,
        "split_column": prepared.split_column,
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


def run_gene_discovery_config(config: GeneDiscoveryRunConfig) -> Path:
    """Execute a resolved recipe identically from Python and the YAML launcher."""
    config.write_provenance()
    backend_config = (
        json.loads(config.memory_backend_config_path.read_text(encoding="utf-8"))
        if config.memory_backend_config_path is not None
        else None
    )
    return run_gene_discovery(
        config.inputs,
        rounds=config.experiment.rounds,
        model=config.experiment.model,
        thinking=config.experiment.reasoning_effort,
        memory_mode=config.memory_mode,
        memory_profile=config.memory_profile,
        memory_cross_run=config.memory_cross_run,
        memory_backend=config.memory_backend,
        memory_backend_config=backend_config,
        grading_config=config.experiment.grading,
        agent=config.agent,
        provider=config.provider,
        session_timeout_s=config.session_timeout_s,
        tool_ids=config.experiment.tool_ids,
        config_digest=config.digest,
        inference_budget=config.inference_budget,
        prompts=config.experiment.prompts,
        analysis=config.analysis,
        target_scoring=config.target_scoring,
        proposal_top_k=config.experiment.proposal_top_k,
    )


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
    provider: str | None = None,
    session_timeout_s: float = 600.0,
    tool_ids: tuple[str, ...] = _GENE_EXPERIMENT.tool_ids,
    config_digest: str | None = None,
    inference_budget: AdaptiveVCBudget | None = None,
    analysis: AnalysisToolConfig | None = None,
    target_scoring: TargetScoringConfig | None = None,
    proposal_top_k: int | None = None,
    fixed_tool_max_calls: int = DEFAULT_FIXED_TOOL_MAX_CALLS,
    prompts: BioPromptConfig | None = None,
) -> Path:
    """Prepare and execute a STATE-backed run with the configured external agent."""

    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    grading = grading_config or _DEFAULT_GRADING
    prompts = prompts if prompts is not None else _GENE_EXPERIMENT.prompts
    if inference_budget is None and target_scoring is not None:
        raise ValueError("target_scoring requires adaptive inference")
    if (
        isinstance(fixed_tool_max_calls, bool)
        or not isinstance(fixed_tool_max_calls, int)
        or fixed_tool_max_calls < 1
    ):
        raise ValueError("fixed_tool_max_calls must be a positive integer")
    if proposal_top_k is not None and (
        isinstance(proposal_top_k, bool)
        or not isinstance(proposal_top_k, int)
        or proposal_top_k < 1
    ):
        raise ValueError("proposal_top_k must be a positive integer or None")
    if inference_budget is None and rounds + 1 > grading.validation_max_calls:
        raise ValueError("configured Bio validation budget cannot cover the requested rounds")
    if not thinking.strip():
        raise ValueError("thinking must be non-empty")
    if (
        isinstance(session_timeout_s, bool)
        or not isinstance(session_timeout_s, (int, float))
        or not math.isfinite(session_timeout_s)
        or session_timeout_s <= 0
    ):
        raise ValueError("session_timeout_s must be positive")
    if inference_budget is not None:
        validate_adaptive_tools(tool_ids, analysis)
    elif tool_ids != ("state_predict",) or analysis is not None:
        raise ValueError(
            "legacy Gene Discovery requires exactly state_predict; use YAML for analysis"
        )
    if precomputed_state_output is not None and precomputed_state_evidence is not None:
        raise ValueError(
            "precomputed_state_output and precomputed_state_evidence are mutually exclusive"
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
    validate_external_runtime_config(
        bio_external_runtime_config(
            agent=agent,
            model=model,
            bridge=None,
            session_options={
                "thinking": thinking,
                "timeout_s": session_timeout_s,
                **({"provider": provider} if provider is not None else {}),
            },
        )
    )
    binding = load_state_model_binding(paths.state_model_binding)
    prepared_inputs = prepare_gene_discovery_inputs(
        paths,
        reuse_state_output=False,
    )
    if proposal_top_k is not None and proposal_top_k > len(prepared_inputs.candidates):
        raise ValueError("proposal_top_k must fit the frozen candidate set")
    if inference_budget is not None:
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
            provider=provider,
            session_timeout_s=session_timeout_s,
            tool_ids=tool_ids,
            config_digest=config_digest,
            prompts=prompts,
            analysis=analysis,
            target_scoring=target_scoring,
            proposal_top_k=proposal_top_k,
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
        max_tool_calls=fixed_tool_max_calls,
    )
    from ..agent import build_bio_external_agent_runtime

    runtime = build_bio_external_agent_runtime(
        agent=agent,
        model=model,
        bridge=bridge,
        session_options={
            "thinking": thinking,
            "timeout_s": session_timeout_s,
            "env": _pi_network_environment(),
            **({"provider": provider} if provider is not None else {}),
        },
        workspace_root=paths.run_dir / "agent-workspaces",
    )
    try:
        evaluator = build_evaluator_image(prepared, grading)
        _run_prepared_demo(
            prepared,
            run_dir=paths.run_dir,
            runtime=runtime,
            evaluator=evaluator,
            agent=agent,
            provider=provider,
            rounds=rounds,
            model=model,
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
            proposal_top_k=proposal_top_k,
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
    provider: str | None,
    session_timeout_s: float,
    tool_ids: tuple[str, ...],
    config_digest: str | None,
    prompts: BioPromptConfig | None = None,
    analysis: AnalysisToolConfig | None = None,
    target_scoring: TargetScoringConfig | None = None,
    proposal_top_k: int | None = None,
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
            "call_policy": budget.call_policy,
        },
    }
    target_mapping = None
    if target_scoring is not None:
        import pandas as pd

        from alphaapollo.common.execution.bio.state_model import load_state_public_mapping
        from alphaapollo.data_preprocess.bio.target_scoring import fit_train_mapping, freeze_mapping

        calibration, train_ids, train_r2 = fit_train_mapping(
            prepared_inputs.released_prediction,
            pd.read_parquet(paths.perturbhd_parquet),
            phenotype=prepared_inputs.phenotype,
            split_column=prepared_inputs.split_column,
            control=CONTROL,
            alphas=target_scoring.alphas,
            cv_folds=target_scoring.cv_folds,
            cv_seed=target_scoring.cv_seed,
            standardize=target_scoring.standardize,
        )
        if set(train_ids) & set(prepared_inputs.candidates):
            raise ValueError("target mapping TRAIN candidates overlap the evaluation candidates")
        target_mapping = freeze_mapping(
            calibration,
            feature_ids=load_state_public_mapping(binding.model_spec).gene_axis,
            phenotype=prepared_inputs.phenotype,
            train_ids=train_ids,
        )
        from alphaapollo.common.execution.tools.bio.state_image_identity import (
            state_expression_contract,
        )

        target_mapping["expression_identity"] = state_expression_contract(
            binding.model_spec.model_dump(mode="json"), control=CONTROL
        )
        (paths.run_dir / "private-preparation" / "mapper-validation.json").write_bytes(
            _json_bytes(calibration.calibration_diagnostics_)
        )
        target_mapping["training_r2"] = train_r2
        target_mapping["checkpoint_sha256"] = binding.checkpoint_sha256
        target_mapping["digest"] = hashlib.sha256(_json_bytes(target_mapping)).hexdigest()
        (paths.run_dir / "frozen-target-mapping.json").write_bytes(_json_bytes(target_mapping))
        bridge_payload["target_mapping"] = target_mapping
    bridge_config.write_bytes(_json_bytes(bridge_payload))
    bridge_config.chmod(0o600)

    scout_executor = create_adaptive_state_executor(bridge_payload)
    scout_response = scout_executor.execute(
        ToolRequest(
            call_id="state-scout",
            tool_id="state_predict",
            source="apollo-bio-coordinator",
            arguments={"candidate_ids": list(prepared_inputs.candidates)},
        ),
        ExecutionContext(session_id="adaptive-vc-scout", branch_id="scout"),
    )
    if scout_response.exit_code != 0:
        raise RuntimeError("STATE scout inference failed; inspect inference-budget.json")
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
        calibration_validation=target_mapping["validation"] if target_mapping else None,
        candidate_audit=prepared_inputs.candidate_audit,
        calibration_alpha=target_mapping["selected_alpha"] if target_mapping else None,
        state_output=state_output,
        dataset_id=prepared_inputs.dataset_id,
        phenotype=prepared_inputs.phenotype,
        split_column=prepared_inputs.split_column,
    )

    bridge_payload["granted_artifacts"] = [
        ref.model_dump(mode="json") for ref in scout_response.artifacts
    ]
    bridge_config.write_bytes(_json_bytes(bridge_payload))
    bridge = bio_external_bridge(
        factory="examples.bio.adaptive_vc:create_adaptive_state_executor",
        config=bridge_config,
        tool_ids=tool_ids,
        max_tool_calls=None,
    )
    from ..agent import build_bio_external_agent_runtime

    runtime = build_bio_external_agent_runtime(
        agent=agent,
        model=model,
        bridge=bridge,
        session_options={
            "thinking": thinking,
            "timeout_s": session_timeout_s,
            "env": _pi_network_environment(),
            **({"provider": provider} if provider is not None else {}),
        },
        workspace_root=paths.run_dir / "agent-workspaces",
    )
    try:
        evaluator = build_evaluator_image(prepared, grading)
        _run_adaptive_prepared_demo(
            prepared,
            run_dir=paths.run_dir,
            runtime=runtime,
            evaluator=evaluator,
            agent=agent,
            provider=provider,
            ledger=ledger,
            rounds=rounds,
            model=model,
            thinking=thinking,
            grading=grading,
            config_digest=config_digest,
            prompts=prompts,
            tool_ids=tool_ids,
            scout_manifest_id=scout_body["artifact"]["id"],
            proposal_top_k=proposal_top_k,
            target_scoring_active=target_scoring is not None,
        )
    finally:
        runtime.close()
    return paths.run_dir / "demo_run.json"


def _run_adaptive_prepared_demo(
    prepared: PreparedGeneDiscovery,
    *,
    run_dir: Path,
    runtime: ExternalAgentRuntime,
    evaluator: AggregateRunner,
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
    target_scoring_active: bool = False,
    agent: str = "codex_via_pi",
    provider: str | None = None,
) -> dict[str, Any]:
    """Accept evidence-driven rankings without exposing evaluation during the episode."""

    prompts = prompts if prompts is not None else _GENE_EXPERIMENT.prompts
    run_dir.mkdir(parents=True, exist_ok=True)
    traces: list[AgentProposalTrace] = []
    budget_count = math.ceil(grading.metrics.budget_fraction * len(prepared.candidates))
    scout_call = ledger.snapshot()["calls"][0]
    seed = rank_vc_effects(prepared.candidates, prepared.effects)
    head = RankingStrategy(
        strategy_id="vc-scout-seed",
        ranking=seed.ranking,
        revision=0,
        rationale="VC scout effect descending; candidate id ascending for ties.",
        state_evidence_refs=tuple(
            ref
            for ref in (
                scout_call["evidence_artifact_id"],
                scout_call["predicted_cells_artifact_id"],
                scout_manifest_id,
            )
            if ref is not None
        ),
    )
    strategies = [head]
    proposer = ExternalAgentRankingProposer(
        runtime,
        candidates=prepared.candidates,
        tool_ids=tool_ids,
        task_prefix=f"perturbhd-{prepared.dataset_id}-adaptive-state",
        audit_directory=run_dir / "agent-audit",
        require_tool_use=False,
        require_evidence_refs=True,
        prompts=prompts,
        task_context={
            "dataset": prepared.dataset_id,
            "phenotype": prepared.phenotype,
            "split_column": prepared.split_column,
            "objective": "rank genes likely to be PerturbHD hits",
            "metric": {
                "budget_fraction": grading.metrics.budget_fraction,
                "fdr_target": grading.metrics.fdr_target,
            },
            "discovery_budget_count": budget_count,
            "tool_policy": prompts.adaptive_tool_instruction,
            "hidden_evaluation_policy": "No metric is returned until the episode ends.",
            "feedback_mode": "evidence_only",
            "effect_semantics": "TRAIN-only signed target phenotype prediction"
            if target_scoring_active
            else "global mean absolute expression change; not target-specific",
            "scout_response_manifest_artifact_id": scout_manifest_id,
            "state_rounds_total": rounds,
            "state_call_policy": ledger.call_policy,
            "state_execution_mode": "fresh_inference",
            "input_summary": {
                "candidate_count": len(prepared.candidates),
                "initial_coverage": "all frozen candidates",
                "initial_evidence_source": "coordinator scout; charged to the shared budget",
                "control": CONTROL,
                "target_mapping": "TRAIN-only signed phenotype" if target_scoring_active else None,
            },
        },
        task_context_provider=lambda: {"vc_evidence": ledger.snapshot()},
        trace_sink=traces.append,
        proposal_top_k=proposal_top_k or budget_count,
    )
    head = proposer(
        ProposalContext(accepted_head=head, gold_free_artifact_refs=head.state_evidence_refs)
    )
    snapshot = ledger.validate_completion()
    strategies.append(head)

    evaluation_index = tuple(
        EvaluationKey(candidate, prepared.phenotype) for candidate in prepared.candidates
    )
    evaluation_budget = grading.validation_budget()
    evaluation_budget.claim()
    automatic = RankingStrategy(
        strategy_id="state-accumulated-auto",
        revision=0,
        ranking=rank_vc_effects(
            prepared.candidates,
            {gene: row["effect_mean"] for gene, row in snapshot["evidence"].items()},
        ).ranking,
    )
    compared = run_aggregate(
        evaluator,
        {
            "state_accumulated_auto": _ranking_submission(
                automatic, evaluation_index, prepared.phenotype
            ),
            "vc_scout": _ranking_submission(strategies[0], evaluation_index, prepared.phenotype),
            "agent_adaptive": _ranking_submission(head, evaluation_index, prepared.phenotype),
        },
    )
    final_evaluation = compared["agent_adaptive"]
    initial_evaluation = compared["vc_scout"]
    payload = {
        "schema_version": 5,
        "kind": "state_gene_discovery_demo",
        "run_id": f"gene-adaptive-{uuid.uuid4().hex[:10]}",
        "task": {
            "name": "gene discovery",
            "dataset": prepared.dataset_id,
            "phenotype": prepared.phenotype,
            "split_column": prepared.split_column,
            "split": "validation; hidden until episode end",
            "candidate_count": len(prepared.candidates),
            "metrics": [
                f"Recall@Budget={100 * grading.metrics.budget_fraction:g}%",
                f"Recall@FDR={100 * grading.metrics.fdr_target:g}%",
            ],
        },
        "runtime": {
            "agent": agent.replace("_", "-"),
            "provider": provider,
            "model": model,
            "thinking": thinking,
            "allowed_tools": list(tool_ids),
            "rounds_requested": rounds,
            "round_unit": "state_forward_including_scout",
            "state_rounds_completed": len(snapshot["calls"]),
            "state_call_policy": ledger.call_policy,
            "stopped_before_call_limit": len(snapshot["calls"]) < rounds,
            "termination_reason": traces[-1].termination_reason,
            "agent_sessions": 1,
            "locked": True,
            "accepted_head": head.strategy_id,
        },
        "provenance": {
            "state_checkpoint_sha256": prepared.checkpoint_sha256,
            "state_image_reference": prepared.state_image_reference,
            "state_image_digest": prepared.state_image_digest,
            "perturbhd_revision": PERTURBHD_REVISION,
            "hidden_labels_visible_to_agent": False,
            "evaluation_calls_during_episode": 0,
            "final_evaluation_calls": 1,
            "evaluation_sandbox": "rootless Podman, network=none, read-only, digest-pinned",
            "config_digest": config_digest,
        },
        "inference_budget": ledger.snapshot(),
        "automatic_ranking": list(automatic.ranking),
        "comparison": {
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
                "recall_at_fdr": (
                    final_evaluation.recall_at_fdr - initial_evaluation.recall_at_fdr
                ),
            },
            "evaluator_invocations": 1,
            "resource_note": (
                "state_accumulated_auto and agent_adaptive use the identical accumulated STATE "
                "evidence; vc_scout uses only the first forward. With unequal candidate "
                "allocations the automatic comparator is conditional on Agent allocation."
            ),
        },
        "state_forward_calls": snapshot["calls"],
        "round_records_kind": "scout_and_final_rankings",
        "rounds": _adaptive_round_records(strategies, traces, final_evaluation),
        "updated_at": time.time(),
    }
    return _write_payload(run_dir, payload)


def _ranking_submission(
    strategy: RankingStrategy,
    evaluation_index: tuple[EvaluationKey, ...],
    phenotype: str = PHENOTYPE,
) -> RankingSubmission:
    size = len(strategy.ranking)
    return RankingSubmission.validate(
        tuple(
            RankingRow(candidate, phenotype, float(size - rank))
            for rank, candidate in enumerate(strategy.ranking)
        ),
        evaluation_index,
    )


def _adaptive_round_records(
    strategies: Sequence[RankingStrategy],
    traces: Sequence[AgentProposalTrace],
    final_evaluation: Any,
) -> list[dict[str, Any]]:
    trace_by_strategy = {trace.strategy_id: trace for trace in traces}
    records = []
    for index, strategy in enumerate(strategies):
        trace = trace_by_strategy.get(strategy.strategy_id)
        metrics = {}
        if index == len(strategies) - 1:
            metrics = {
                "recall_at_budget": final_evaluation.recall_at_budget,
                "recall_at_fdr": final_evaluation.recall_at_fdr,
            }
        records.append(
            {
                "round": index,
                "strategy_id": strategy.strategy_id,
                "parent_id": strategy.parent_id,
                "status": "final" if metrics else "proposed",
                "reason": "hidden evaluation" if metrics else "evaluation withheld",
                "rationale": strategy.rationale,
                "cited_artifact_refs": [] if trace is None else list(trace.cited_artifact_refs),
                "ranking_top10": list(strategy.ranking[:10]),
                "metrics": metrics,
                "tool_evidence": []
                if trace is None
                else [
                    {
                        "tool": item.tool_id,
                        "call_id": item.call_id,
                        "queried_candidates": list(item.arguments.get("candidate_ids", ())),
                        "question": item.arguments.get("question"),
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
    if (
        tool.get("phenotype", PHENOTYPE) != prepared_inputs.phenotype
        or tool.get("split_column", SPLIT_COLUMN) != prepared_inputs.split_column
    ):
        raise ValueError("precomputed STATE evidence has a different phenotype or split column")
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
    if prepared_inputs.expression_identity is not None:
        if not provenance.get("calibration_validation"):
            raise ValueError(
                "cached scores lack TRAIN holdout validation; reuse the raw STATE output to refit"
            )
        import anndata as ad

        from alphaapollo.common.execution.tools.bio.state_image_identity import (
            state_expression_contract,
        )

        matrix = ad.read_h5ad(output, backed="r")
        try:
            expected_contract = state_expression_contract(
                dict(prepared_inputs.expression_identity), control=CONTROL
            )
            if dict(matrix.uns.get("apollo_expression", {})) != expected_contract:
                raise ValueError("cached STATE expression contract mismatch")
            if matrix.var_names.tolist() != prepared_inputs.expression_identity["gene_axis"]:
                raise ValueError("cached STATE gene axis mismatch")
        finally:
            matrix.file.close()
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
        calibration_validation=provenance.get("calibration_validation"),
        candidate_audit=prepared_inputs.candidate_audit,
        state_output=output,
        dataset_id=prepared_inputs.dataset_id,
        phenotype=prepared_inputs.phenotype,
        split_column=prepared_inputs.split_column,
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
    proposal_top_k: int | None = None,
    agent: str = "codex_via_pi",
    provider: str | None = None,
) -> dict[str, Any]:
    if proposal_top_k is not None and not 1 <= proposal_top_k <= len(prepared.candidates):
        raise ValueError("proposal_top_k must fit the frozen candidate set")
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
    memory_session = BioMemorySession(
        BioMemoryConfig(
            task_id=_memory_task_id(
                "gene",
                prepared.dataset_id,
                prepared.candidates,
                f"{prepared.phenotype}:{prepared.split_column}",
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
    )
    proposer = ExternalAgentRankingProposer(
        runtime,
        candidates=prepared.candidates,
        tool_ids=tool_ids,
        task_prefix=f"perturbhd-{prepared.dataset_id}-state",
        prompts=prompts,
        task_context={
            "dataset": prepared.dataset_id,
            "phenotype": prepared.phenotype,
            "split_column": prepared.split_column,
            "objective": "rank genes likely to be PerturbHD hits",
            "metric": {
                "budget_fraction": grading.metrics.budget_fraction,
                "fdr_target": grading.metrics.fdr_target,
            },
            "discovery_budget_count": budget_count,
            "only_tool": "state_predict",
            "state_execution_mode": "cached_response",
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
        proposal_top_k=min(
            10 if proposal_top_k is None else proposal_top_k, len(prepared.candidates)
        ),
        reasoning_context_provider=(memory_session.recall if mode is not MemoryMode.OFF else None),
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
        phenotype=prepared.phenotype,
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
        provider=provider,
        tool_ids=tool_ids,
        config_digest=config_digest,
        grading=grading,
    )
    if results[0].evaluation is None:
        _write_demo_view(
            run_dir,
            prepared,
            evolution,
            results,
            traces,
            model,
            thinking,
            agent=agent,
            provider=provider,
            tool_ids=tool_ids,
            config_digest=config_digest,
            grading=grading,
            failure="seed_evaluation_failed",
        )
        raise RuntimeError("seed evaluation failed; no evolution result was published")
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
            provider=provider,
            tool_ids=tool_ids,
            config_digest=config_digest,
            grading=grading,
        )
    if not any(result.evaluation is not None for result in results[1:]):
        _write_demo_view(
            run_dir,
            prepared,
            evolution,
            results,
            traces,
            model,
            thinking,
            agent=agent,
            provider=provider,
            tool_ids=tool_ids,
            config_digest=config_digest,
            grading=grading,
            failure="no_revision_evaluated",
        )
        raise RuntimeError(
            "all ranking proposals failed or no revision completed scientific evaluation; "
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
        provider=provider,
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


def _pi_network_environment() -> dict[str, str]:
    """Preserve auth/network state and make the MCP child import this worktree."""

    env = dict(os.environ)
    env.setdefault("NODE_USE_ENV_PROXY", "1")
    repository = str(Path(__file__).resolve().parents[3])
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repository}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repository
    )
    for uppercase, lowercase in (
        ("HTTP_PROXY", "http_proxy"),
        ("HTTPS_PROXY", "https_proxy"),
        ("ALL_PROXY", "all_proxy"),
        ("NO_PROXY", "no_proxy"),
    ):
        if uppercase not in env and lowercase in env:
            env[uppercase] = env[lowercase]
    return env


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
