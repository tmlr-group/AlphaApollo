"""Run the real Tahoe drug-reliability ranking loop with sandboxed chemistry."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphacore.memory import MemoryMode
from alphadiana.data_preprocess.bio import (
    DrugPerturbationLabels,
    DrugPerturbationTask,
    prepare_drug_perturbation_task,
)
from alphadiana.scorer.bio import BioGradingConfig, PodmanEvaluationSandbox

from alphaapollo.domains.bio.runtime.evolution import RankingStrategy, StateEvolutionRunner
from alphaapollo.domains.bio.tools import (
    BioScientificToolExecutor,
    ChemistryCatalog,
    CompoundRecord,
    StatePrediction,
    create_chemistry_sandbox_suite,
)
from alphaapollo.domains.bio.tools.mcp import bio_external_bridge
from alphaapollo.tool_execution import ArtifactStore
from alphaapollo.workflows.memory.bio import BioMemoryConfig, BioMemorySession
from alphaapollo.workflows.memory.profiles import NAMED_PROFILES

from .agent import (
    AgentProposalTrace,
    ExternalAgentRankingProposer,
    build_bio_external_agent_runtime,
)
from .config import load_bio_experiment_config
from .gene_discovery import SandboxedRankingClient, _pi_network_environment

PHENOTYPE = "state_model_failure"
_DRUG_EXPERIMENT = load_bio_experiment_config("drug_discovery")
DEFAULT_MODEL = _DRUG_EXPERIMENT.model
DEFAULT_THINKING = _DRUG_EXPERIMENT.reasoning_effort
DEFAULT_ROUNDS = _DRUG_EXPERIMENT.rounds


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _baseline_summary(
    task: DrugPerturbationTask, hidden: DrugPerturbationLabels
) -> dict[str, object]:
    """Derive the only valid VC baseline from this task's seed ranking and labels."""

    if hidden.task_id != task.task_id or len(hidden.model_failure) != len(task.candidates):
        raise ValueError("drug baseline labels do not match the prepared task")
    budget_count = math.ceil(len(task.candidates) * task.verification_budget_fraction)
    ranked = sorted(
        range(len(task.candidates)),
        key=lambda index: (-task.state_evidence[index].predicted_effect_rms, index),
    )
    failure_count = sum(hidden.model_failure)
    if failure_count == 0:
        raise ValueError("drug task has no hidden failures, so Recall@5% is undefined")
    hits = sum(hidden.model_failure[index] for index in ranked[:budget_count])
    return {
        "name": "released STATE-signal ranking",
        "metric": "recall_at_5pct",
        "budget_count": budget_count,
        "failure_count": failure_count,
        "hits_at_budget": hits,
        "recall_at_5pct": hits / failure_count,
    }


def _load_bound_base_manifest(
    path: Path,
    task: DrugPerturbationTask,
    hidden: DrugPerturbationLabels,
) -> tuple[dict[str, Any], dict[str, object]]:
    """Validate the GPU panel against this task before any model or sandbox starts."""

    base = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(base, dict) or base.get("schema_version") != 2:
        raise ValueError("drug evolution requires a schema-2 GPU acceptance manifest")
    if base.get("kind") != "state_drug_perturbation_gpu_smoke":
        raise ValueError("base manifest is not a Tahoe drug GPU acceptance run")

    task_view = base.get("task")
    if not isinstance(task_view, Mapping):
        raise ValueError("base manifest has no task binding")
    expected_task = {
        "context": task.context,
        "candidate_count": len(task.candidates),
        "compound_count": len({row.compound for row in task.candidates}),
        "hidden_model_failure_count": sum(hidden.model_failure),
    }
    if any(task_view.get(field) != expected for field, expected in expected_task.items()):
        raise ValueError("base manifest task does not match the prepared Tahoe task")
    budget = task_view.get("verification_budget_fraction")
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isclose(float(budget), task.verification_budget_fraction)
    ):
        raise ValueError("base manifest verification budget does not match the prepared task")

    expected_baseline = _baseline_summary(task, hidden)
    recorded_baseline = base.get("baseline")
    if not isinstance(recorded_baseline, Mapping) or any(
        not _same_manifest_value(recorded_baseline.get(field), expected)
        for field, expected in expected_baseline.items()
    ):
        raise ValueError("base manifest baseline was not derived from this task")

    inference = base.get("inference")
    if (
        not isinstance(inference, Mapping)
        or inference.get("checkpoint_sha256") != task.model_artifact_sha256
    ):
        raise ValueError("base manifest checkpoint does not match the prepared task")
    panel = base.get("candidates")
    if not isinstance(panel, list) or not panel:
        raise ValueError("base manifest has no GPU candidate panel")
    task_candidates = {row.candidate_id: row for row in task.candidates}
    task_evidence = {row.candidate_id: row for row in task.state_evidence}
    task_labels = {
        row.candidate_id: (
            hidden.model_failure[index],
            hidden.state_mse_delta[index],
            hidden.no_change_mse_delta[index],
        )
        for index, row in enumerate(task.candidates)
    }
    panel_ids = [row.get("candidate_id") for row in panel if isinstance(row, Mapping)]
    if len(panel_ids) != len(panel) or len(set(panel_ids)) != len(panel_ids):
        raise ValueError("base manifest GPU candidate identities are invalid")
    for row in panel:
        assert isinstance(row, Mapping)
        candidate = task_candidates.get(row["candidate_id"])
        evidence = task_evidence.get(row["candidate_id"])
        labels = task_labels.get(row["candidate_id"])
        released = row.get("released_state")
        if (
            candidate is None
            or evidence is None
            or labels is None
            or not isinstance(released, Mapping)
            or row.get("compound") != candidate.compound
            or not _same_manifest_value(row.get("dose_um"), candidate.dose_um)
            or row.get("canonical_smiles") != candidate.canonical_smiles
            or not _same_manifest_value(
                released.get("predicted_effect_rms"), evidence.predicted_effect_rms
            )
            or released.get("model_failure") is not labels[0]
            or not _same_manifest_value(released.get("state_mse_delta"), labels[1])
            or not _same_manifest_value(released.get("no_change_mse_delta"), labels[2])
        ):
            raise ValueError("base manifest GPU panel does not match the prepared task")

    base["baseline"] = expected_baseline
    return base, expected_baseline


def _same_manifest_value(recorded: object, expected: object) -> bool:
    if isinstance(expected, float):
        return (
            not isinstance(recorded, bool)
            and isinstance(recorded, (int, float))
            and math.isclose(float(recorded), expected)
        )
    return recorded == expected


def create_drug_chemistry_executor(config: Mapping[str, Any]) -> BioScientificToolExecutor:
    """MCP factory exposing only task-bound RDKit operations."""

    candidates = tuple(str(value) for value in config["candidates"])
    records = tuple(
        CompoundRecord(str(row["candidate_id"]), row["canonical_smiles"])
        for row in config["records"]
    )
    if tuple(row.candidate_id for row in records) != candidates:
        raise ValueError("chemistry records must exactly follow the frozen candidates")
    store = ArtifactStore(Path(str(config["artifact_store"])))
    suite = create_chemistry_sandbox_suite(
        image=str(config["chemistry_image"]),
        artifact_store=store,
        catalog=ChemistryCatalog(revision=str(config["catalog_revision"]), records=records),
        captured=True,
    )

    def blocked_state(**_: Any) -> StatePrediction:
        raise RuntimeError("STATE summaries are supplied in the public task context")

    def blocked_validator(**_: Any) -> Mapping[str, Any]:
        raise RuntimeError("hidden evaluation is not an Agent-visible tool")

    return BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=blocked_state,
        benchmark_validator=blocked_validator,
        state_revision=str(config["state_revision"]),
        benchmark_revision=str(config["catalog_revision"]),
        frozen_candidate_ids=candidates,
        allowed_tool_ids=_DRUG_EXPERIMENT.tool_ids,
        chemistry_sandbox_suite=suite,
    )


def _build_evaluator(
    labels: Mapping[str, bool],
    budget: float,
    grading: BioGradingConfig,
) -> PodmanEvaluationSandbox:
    if not math.isclose(budget, grading.metrics.budget_fraction):
        raise ValueError("task budget does not match the configured Bio grading budget")
    protected = {
        "phenotype": PHENOTYPE,
        "budget": budget,
        "fdr": grading.metrics.fdr_target,
        "labels": labels,
    }
    digest = hashlib.sha256(_json_bytes(protected)).hexdigest()
    tag = f"localhost/apollo-bio-drug-evaluator:{digest[:12]}"
    context = Path(tempfile.mkdtemp(prefix="apollo-bio-drug-evaluator-"))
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
        if built.returncode:
            raise RuntimeError("could not build protected drug evaluator")
        inspected = subprocess.run(
            ["podman", "image", "inspect", tag, "--format", "{{.Digest}}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        image_digest = inspected.stdout.strip()
        if inspected.returncode or not image_digest.startswith("sha256:"):
            raise RuntimeError("could not resolve protected drug evaluator digest")
    finally:
        shutil.rmtree(context)
    return grading.sandbox.build(image=f"{tag}@{image_digest}")


def _write_bridge_config(task: Any, run_dir: Path, chemistry_image: str) -> Path:
    payload = {
        "candidates": [row.candidate_id for row in task.candidates],
        "records": [
            {"candidate_id": row.candidate_id, "canonical_smiles": row.canonical_smiles}
            for row in task.candidates
        ],
        "artifact_store": str((run_dir / "tool-artifacts").resolve()),
        "chemistry_image": chemistry_image,
        "catalog_revision": f"Tahoe-100M:{task.metadata_sha256}",
        "state_revision": task.model_artifact_sha256,
    }
    path = run_dir / "chemistry-tool.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(payload))
    path.chmod(0o600)
    return path


def run(args: argparse.Namespace) -> Path:
    grading = _DRUG_EXPERIMENT.grading
    task, hidden = prepare_drug_perturbation_task(
        state_results=args.state_results,
        drug_metadata=args.drug_metadata,
        model_artifact=args.model_artifact,
        context=args.context,
    )
    if (
        args.rounds != DEFAULT_ROUNDS
        or args.model != DEFAULT_MODEL
        or args.thinking != DEFAULT_THINKING
    ):
        raise ValueError("recorded drug experiment must match the packaged Bio config")
    if args.rounds + 1 > grading.validation_max_calls:
        raise ValueError("configured Bio validation budget cannot cover the requested rounds")
    base, baseline = _load_bound_base_manifest(args.base_manifest, task, hidden)
    candidates = tuple(row.candidate_id for row in task.candidates)
    config = _write_bridge_config(task, args.run_dir, args.chemistry_image)
    bridge = bio_external_bridge(
        factory="examples.bio.drug_evolution:create_drug_chemistry_executor",
        config=config,
        tool_ids=_DRUG_EXPERIMENT.tool_ids,
        max_tool_calls=4,
    )
    runtime = build_bio_external_agent_runtime(
        agent="codex_via_pi",
        model=args.model,
        bridge=bridge,
        session_options={
            "thinking": args.thinking,
            "timeout_s": 900.0,
            "env": _pi_network_environment(),
        },
        workspace_root=args.run_dir / "agent-workspaces",
    )
    labels = dict(zip(candidates, hidden.model_failure, strict=True))
    evaluator = _build_evaluator(labels, task.verification_budget_fraction, grading)
    artifacts = ArtifactStore(args.run_dir / "artifacts")
    public_ref = artifacts.ref(
        artifacts.put(
            _json_bytes({"kind": "public_state_and_chemistry_evidence", "labels_used": False}),
            type_="application/vnd.alphaapollo.bio.drug-seed+json",
            created_by="apollo-bio-drug-evolution",
        )
    )
    traces: list[AgentProposalTrace] = []
    run_id = f"drug-state-{uuid.uuid4().hex[:10]}"
    budget_count = math.ceil(len(candidates) * task.verification_budget_fraction)
    mode = MemoryMode(getattr(args, "memory_mode", MemoryMode.OFF.value))
    backend_name = getattr(args, "memory_backend", None)
    backend_config_path = getattr(args, "memory_backend_config", None)
    backend_config = (
        json.loads(Path(backend_config_path).read_text(encoding="utf-8"))
        if backend_config_path
        else None
    )
    with BioMemorySession(
        BioMemoryConfig(
            task_id=f"drug-{task.task_id}",
            run_id=run_id,
            journal_path=args.run_dir / "reasoning-memory.jsonl",
            discovery_budget_count=budget_count,
            mode=mode,
            profile=getattr(args, "memory_profile", "semantic"),
            cross_run=bool(getattr(args, "memory_cross_run", False)),
            persistent_backend=(backend_name or "mem0")
            if mode is MemoryMode.PERSISTENT
            else backend_name,
            persistent_config=backend_config,
        )
    ) as memory_session:
        proposer = ExternalAgentRankingProposer(
            runtime,
            candidates=candidates,
            tool_ids=_DRUG_EXPERIMENT.tool_ids,
            task_prefix="tahoe-c32-drug-reliability",
            prompts=_DRUG_EXPERIMENT.prompts,
            task_context={
                "dataset": "Tahoe-100M / ST-HVG-Tahoe",
                "objective": "rank compound-dose conditions most likely to be STATE model failures",
                "metric": "Recall@5%; higher is better",
                "budget_count": budget_count,
                "public_state_evidence": [
                    {
                        "candidate_id": row.candidate_id,
                        "predicted_de_count": row.predicted_de_count,
                        "predicted_effect_rms": row.predicted_effect_rms,
                        "predicted_effect_abs_mean": row.predicted_effect_abs_mean,
                        "predicted_top50_abs_mean": row.predicted_top50_abs_mean,
                    }
                    for row in task.state_evidence
                ],
                "scientific_hint": (
                    "Treat disagreement between response magnitude, DE breadth, dose, and chemical "
                    "neighborhood as possible calibration risk; test interpretable hypotheses."
                ),
                "tool_policy": (
                    "Call compound_profile or compound_similarity on task-visible candidates "
                    "before each proposal. Hidden losses and candidate labels are unavailable."
                ),
            },
            trace_sink=traces.append,
            proposal_top_k=math.ceil(len(candidates) * task.verification_budget_fraction),
            candidate_label="compound-dose conditions",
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
            candidates=candidates,
            phenotype=PHENOTYPE,
            artifacts=artifacts,
            validation_budget=grading.validation_budget(),
        )
        evolution = StateEvolutionRunner(
            candidates=candidates,
            proposer=proposer,
            scientific_client=client,
            event_log=args.run_dir / "trajectory.jsonl",
            artifact_store=artifacts,
            run_id=run_id,
            result_observer=(memory_session.observe if mode is not MemoryMode.OFF else None),
        )
        ranking = tuple(
            candidates[index]
            for index in sorted(
                range(len(candidates)),
                key=lambda index: (-task.state_evidence[index].predicted_effect_rms, index),
            )
        )
        seed = RankingStrategy(
            strategy_id="vc-effect-rms-seed",
            ranking=ranking,
            revision=0,
            rationale="VC-only baseline: released STATE predicted effect RMS descending.",
            state_evidence_refs=(public_ref.id,),
        )
        results = []
        try:
            results.append(evolution.seed(seed))
            for _ in range(args.rounds):
                results.append(evolution.evolve())
            evolution.lock()
        finally:
            runtime.close()

    rounds = []
    trace_by_strategy = {trace.strategy_id: trace for trace in traces}
    for index, result in enumerate(results):
        strategy = result.candidate
        trace = trace_by_strategy.get(strategy.strategy_id) if strategy else None
        rounds.append(
            {
                "round": index,
                "strategy_id": strategy.strategy_id if strategy else "proposal-failed",
                "status": "accepted" if result.accepted else "rejected",
                "reason": result.reason,
                "rationale": strategy.rationale if strategy else "",
                "ranking_top37": list(strategy.ranking[:37]) if strategy else [],
                "recall_at_5pct": (
                    result.evaluation.recall_at_budget if result.evaluation else None
                ),
                "tool_calls": (
                    [
                        {
                            "tool": item.tool_id,
                            "arguments": dict(item.arguments),
                            "artifact_refs": list(item.artifact_refs),
                        }
                        for item in trace.tool_evidence
                    ]
                    if trace
                    else []
                ),
            }
        )
    seed_evaluation = results[0].evaluation
    best = evolution.state.head_evaluation
    if seed_evaluation is None or not math.isclose(
        seed_evaluation.recall_at_budget, float(baseline["recall_at_5pct"])
    ):
        raise RuntimeError("VC seed evaluation does not reproduce the derived baseline")
    if best.recall_at_budget <= seed_evaluation.recall_at_budget:
        raise RuntimeError("AlphaApollo did not beat the matched VC-only baseline")
    base["schema_version"] = 3
    base["run_id"] = args.run_dir.name
    base["evolution"] = {
        "agent": "codex-via-pi",
        "model": args.model,
        "reasoning_effort": args.thinking,
        "rounds_requested": args.rounds,
        "rounds_completed": len(results) - 1,
        "hidden_labels_visible_to_agent": False,
        "evaluator": evaluator.image,
        "accepted_head": evolution.state.head.strategy_id,
        "recall_at_5pct": best.recall_at_budget,
        "baseline_recall_at_5pct": seed_evaluation.recall_at_budget,
        "delta": best.recall_at_budget - seed_evaluation.recall_at_budget,
        "rounds": rounds,
        "completed_at": time.time(),
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    output = args.run_dir / "demo_run.json"
    output.write_text(json.dumps(base, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-results", type=Path, required=True)
    parser.add_argument("--drug-metadata", type=Path, required=True)
    parser.add_argument("--model-artifact", type=Path, required=True)
    parser.add_argument("--chemistry-image", required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--context", default="C32")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--thinking", default=DEFAULT_THINKING)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument(
        "--memory-mode",
        choices=tuple(mode.value for mode in MemoryMode),
        default=MemoryMode.OFF.value,
    )
    parser.add_argument(
        "--memory-profile",
        choices=tuple(name for name in NAMED_PROFILES if name != "off"),
        default="semantic",
    )
    parser.add_argument(
        "--memory-cross-run",
        action="store_true",
        help="persist verified outcomes across runs; requires --memory-mode persistent",
    )
    parser.add_argument("--memory-backend")
    parser.add_argument(
        "--memory-backend-config",
        type=Path,
        help="provider-specific JSON; required for persistent mode",
    )
    return parser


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


if __name__ == "__main__":
    print(run(_parser().parse_args()))
