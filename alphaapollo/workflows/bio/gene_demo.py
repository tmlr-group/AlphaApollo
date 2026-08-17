"""Runnable STATE-only gene-discovery demo on a real PerturbHD task slice.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

from .agent_runtime import AgentProposalTrace, ExternalAgentRankingProposer
from .evaluation.bundle import evaluate_validation
from .evaluation.ledger import ValidationBudget
from .evaluation.models import EvaluationKey, RankingRow, RankingSubmission
from .evaluation.sandbox import AggregateRunner, PodmanEvaluationSandbox
from .evolve import RankingStrategy, RevisionEvaluation, StateEvolutionRunner
from .external_bridge import bio_external_bridge
from .scientific_tools import BioScientificToolExecutor

DATASET_ID = "replogle_k562_essential_full"
PHENOTYPE = "HALLMARK_TNFA_SIGNALING_VIA_NFKB"
SPLIT_COLUMN = "split-3"
SPLIT_NAME = "val"
CONTROL = "non-targeting"
PERTURBHD_REVISION = "36620ca45f18fb088dd894cea5336744524dff0a"
DEFAULT_BUDGET = 0.05
DEFAULT_FDR = 0.20


@dataclass(frozen=True, slots=True)
class GeneDemoPaths:
    """Operator-owned inputs needed to prepare the frozen demo."""

    state_model_dir: Path
    perturbhd_parquet: Path
    run_dir: Path
    state_cli: Path = Path("state")
    gpu: str = "0"
    cells_per_perturbation: int = 64


@dataclass(frozen=True, slots=True)
class PreparedGeneDemo:
    """Public STATE evidence plus coordinator-only validation labels."""

    candidates: tuple[str, ...]
    effects: Mapping[str, float]
    labels: Mapping[str, bool]
    checkpoint_sha256: str
    train_count: int
    calibration_r2: float
    state_output: Path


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


def prepare_gene_demo(paths: GeneDemoPaths, *, reuse_state_output: bool = True) -> PreparedGeneDemo:
    """Run STATE on basal cells, then calibrate its outputs on public train labels."""

    import anndata as ad
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model_dir = paths.state_model_dir.resolve()
    checkpoint = model_dir / "checkpoints" / "best.ckpt"
    released_prediction = model_dir / "eval_best.ckpt" / "adata_pred.h5ad"
    released_real = model_dir / "eval_best.ckpt" / "adata_real.h5ad"
    for required in (checkpoint, released_prediction, released_real, paths.perturbhd_parquet):
        if not Path(required).is_file():
            raise FileNotFoundError(f"required demo input is missing: {required}")
    if paths.cells_per_perturbation < 1:
        raise ValueError("cells_per_perturbation must be positive")

    paths.run_dir.mkdir(parents=True, exist_ok=True)
    private = paths.run_dir / "private-preparation"
    private.mkdir(parents=True, exist_ok=True)
    private.chmod(0o700)
    benchmark = pd.read_parquet(paths.perturbhd_parquet)
    task_rows = benchmark[benchmark["pheno"] == PHENOTYPE].copy()

    released = ad.read_h5ad(released_prediction, backed="r")
    released_labels = released.obs["gene"].astype(str).to_numpy()
    supported = set(released_labels) - {CONTROL}
    validation_genes = set(task_rows.loc[task_rows[SPLIT_COLUMN] == SPLIT_NAME, "pert"].astype(str))
    candidates = tuple(sorted(validation_genes & supported))
    if len(candidates) < 2:
        raise ValueError("STATE and PerturbHD do not share enough validation candidates")

    full_validation = task_rows[task_rows[SPLIT_COLUMN] == SPLIT_NAME]
    hit_count = max(1, math.floor(0.02 * len(full_validation)))
    hit_threshold = float(full_validation["mean_diff"].nlargest(hit_count).iloc[-1])
    full_hits = set(full_validation.loc[full_validation["mean_diff"] >= hit_threshold, "pert"])
    if not full_hits.issubset(candidates):
        raise ValueError("chosen compatibility slice drops an official validation hit")
    labels = {gene: gene in full_hits for gene in candidates}

    basal_path = private / "basal.h5ad"
    candidate_tsv = private / "candidates.tsv"
    state_output = private / "state-predicted.h5ad"
    if not reuse_state_output or not state_output.is_file():
        real = ad.read_h5ad(released_real, backed="r")
        control_rows = np.flatnonzero(real.obs["gene"].astype(str).to_numpy() == CONTROL)
        if len(control_rows) < paths.cells_per_perturbation:
            raise ValueError("released data has too few basal control cells")
        basal = real[control_rows[: paths.cells_per_perturbation]].to_memory()
        basal.write_h5ad(basal_path)
        pd.DataFrame(
            {
                "perturbation": candidates,
                "num_cells": [paths.cells_per_perturbation] * len(candidates),
            }
        ).to_csv(candidate_tsv, sep="\t", index=False)
        _run_state(paths, checkpoint, basal_path, candidate_tsv, state_output)

    released_means = _mean_by_label(released, released_labels)
    released_control = released_means[CONTROL]
    train = task_rows[
        (task_rows[SPLIT_COLUMN] == "train") & task_rows["pert"].astype(str).isin(released_means)
    ]
    train_x = np.stack(
        [released_means[gene] - released_control for gene in train["pert"].astype(str)]
    )
    train_y = train["mean_diff"].to_numpy(float)
    calibration = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 16))).fit(
        train_x, train_y
    )

    live = ad.read_h5ad(state_output, backed="r")
    live_labels = live.obs["gene"].astype(str).to_numpy()
    live_means = _mean_by_label(live, live_labels)
    live_control = live_means[CONTROL]
    live_x = np.stack([live_means[gene] - live_control for gene in candidates])
    predicted = calibration.predict(live_x)
    effects = {gene: float(value) for gene, value in zip(candidates, predicted, strict=True)}
    return PreparedGeneDemo(
        candidates=candidates,
        effects=effects,
        labels=labels,
        checkpoint_sha256=_sha256(checkpoint),
        train_count=len(train),
        calibration_r2=float(calibration.score(train_x, train_y)),
        state_output=state_output,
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

    def predict(*, candidate_ids: tuple[str, ...], **_: Any) -> Mapping[str, Any]:
        return {
            "effects": {gene: effects[gene] for gene in candidate_ids},
            "effect_semantics": "predicted change in target pathway activity; larger is stronger",
            "candidate_count": len(candidate_ids),
            "checkpoint_sha256": str(config["state_revision"]),
            "calibration_split": "PerturbHD train",
        }

    def blocked_validator(**_: Any) -> Mapping[str, Any]:
        raise RuntimeError("benchmark validation is not an Agent-visible tool")

    return BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=predict,
        benchmark_validator=blocked_validator,
        state_revision=str(config["state_revision"]),
        benchmark_revision=PERTURBHD_REVISION,
        frozen_candidate_ids=candidates,
        granted_artifacts=(basal,),
        allowed_tool_ids=("state_predict",),
    )


def write_state_bridge_config(prepared: PreparedGeneDemo, run_dir: Path) -> tuple[Path, str]:
    """Persist the label-free config inherited by each pi-owned MCP process."""

    basal_payload = {
        "kind": "basal_control",
        "dataset": DATASET_ID,
        "control": CONTROL,
        "response_cells_included": False,
    }
    basal_id = hashlib.sha256(_json_bytes(basal_payload)).hexdigest()
    payload = {
        "candidates": list(prepared.candidates),
        "effects": dict(prepared.effects),
        "artifact_store": str((run_dir / "tool-artifacts").resolve()),
        "basal_payload": basal_payload,
        "state_revision": prepared.checkpoint_sha256,
    }
    path = run_dir / "state-tool.json"
    path.write_bytes(_json_bytes(payload))
    path.chmod(0o600)
    return path, basal_id


def build_evaluator_image(prepared: PreparedGeneDemo) -> PodmanEvaluationSandbox:
    """Seal hidden labels into a local image and return its digest-pinned runner."""

    protected = {
        "phenotype": PHENOTYPE,
        "budget": DEFAULT_BUDGET,
        "fdr": DEFAULT_FDR,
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
            "FROM python:3.13-slim\n"
            "ENV PYTHONDONTWRITEBYTECODE=1\n"
            "RUN mkdir -p /opt/perturb-hd/bin\n"
            "COPY labels.json /opt/perturb-hd/labels.json\n"
            "COPY evaluate.py /opt/perturb-hd/bin/evaluate\n"
            "RUN chmod 500 /opt/perturb-hd/bin/evaluate\n",
            encoding="utf-8",
        )
        built = subprocess.run(
            ["podman", "build", "--pull=false", "--tag", tag, str(context)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if built.returncode != 0:
            raise RuntimeError("could not build protected evaluator image")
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
    available_cpus = os.sched_getaffinity(0)
    if not available_cpus:
        raise RuntimeError("no CPU is available for protected evaluation")
    return PodmanEvaluationSandbox(
        image=f"{tag}@{image_digest}",
        cpus=None,
        cpu_affinity=str(min(available_cpus)),
    )


def run_gene_demo(
    paths: GeneDemoPaths,
    *,
    rounds: int = 5,
    model: str = "gpt-5.4",
) -> Path:
    """Prepare and execute a real codex-via-pi, STATE-only evolution run."""

    if rounds < 5:
        raise ValueError("the gene-discovery demo requires at least five evolution rounds")
    prepared = prepare_gene_demo(paths)
    bridge_config, basal_id = write_state_bridge_config(prepared, paths.run_dir)
    bridge = bio_external_bridge(
        factory="alphaapollo.workflows.bio.gene_demo:create_state_only_executor",
        config=bridge_config,
        tool_ids=("state_predict",),
        max_tool_calls=8,
    )
    from .agent_runtime import build_bio_external_agent_runtime

    runtime = build_bio_external_agent_runtime(
        agent="codex_via_pi",
        model=model,
        bridge=bridge,
        session_options={
            "thinking": "low",
            "timeout_s": 600.0,
            "env": _pi_network_environment(),
        },
        workspace_root=paths.run_dir / "agent-workspaces",
    )
    evaluator = build_evaluator_image(prepared)
    try:
        _run_prepared_demo(
            prepared,
            run_dir=paths.run_dir,
            runtime=runtime,
            evaluator=evaluator,
            basal_id=basal_id,
            rounds=rounds,
            model=model,
        )
    finally:
        runtime.close()
    return paths.run_dir / "demo_run.json"


def _run_prepared_demo(
    prepared: PreparedGeneDemo,
    *,
    run_dir: Path,
    runtime: ExternalAgentRuntime,
    evaluator: AggregateRunner,
    basal_id: str,
    rounds: int,
    model: str,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts = ArtifactStore(run_dir / "artifacts")
    seed_evidence = artifacts.ref(
        artifacts.put(
            _json_bytes({"kind": "alphabetical_baseline", "labels_used": False}),
            type_="application/vnd.alphaapollo.bio.seed+json",
            created_by="apollo-bio-gene-demo",
        )
    )
    traces: list[AgentProposalTrace] = []
    proposer = ExternalAgentRankingProposer(
        runtime,
        candidates=prepared.candidates,
        tool_ids=("state_predict",),
        task_prefix="perturbhd-k562-state",
        task_context={
            "dataset": DATASET_ID,
            "phenotype": PHENOTYPE,
            "objective": "rank genes likely to be PerturbHD hits",
            "metric": "Recall@Budget=5%, with Recall@FDR=20% as guardrail",
            "only_tool": "state_predict",
            "tool_policy": (
                "Call state_predict exactly once per revision, with all frozen candidates. "
                "Use the returned effects and prior aggregate feedback to produce the ranking."
            ),
            "required_basal_artifact_id": basal_id,
            "tool_call_example": {
                "basal_artifact_id": basal_id,
                "candidate_ids": list(prepared.candidates),
            },
            "effect_direction": "larger predicted pathway change is stronger evidence",
            "benchmark_scope": (
                "compatibility-filtered real validation slice; not leaderboard-comparable"
            ),
        },
        trace_sink=traces.append,
        proposal_top_k=min(10, len(prepared.candidates)),
    )
    client = SandboxedRankingClient(
        runner=evaluator,
        candidates=prepared.candidates,
        phenotype=PHENOTYPE,
        artifacts=artifacts,
        validation_budget=ValidationBudget(rounds + 1),
    )
    evolution = StateEvolutionRunner(
        candidates=prepared.candidates,
        proposer=proposer,
        scientific_client=client,
        event_log=run_dir / "trajectory.jsonl",
        artifact_store=artifacts,
        run_id=f"gene-state-{uuid.uuid4().hex[:10]}",
    )
    seed = RankingStrategy(
        strategy_id="alphabetical-seed",
        ranking=tuple(sorted(prepared.candidates)),
        revision=0,
        rationale="Label-free alphabetical baseline.",
        state_evidence_refs=(seed_evidence.id,),
    )
    results = [evolution.seed(seed)]
    _write_demo_view(run_dir, prepared, evolution, results, traces, model)
    for _ in range(rounds):
        results.append(evolution.evolve())
        _write_demo_view(run_dir, prepared, evolution, results, traces, model)
    evolution.lock()
    return _write_demo_view(run_dir, prepared, evolution, results, traces, model)


def _write_demo_view(
    run_dir: Path,
    prepared: PreparedGeneDemo,
    evolution: StateEvolutionRunner,
    results: Sequence[Any],
    traces: Sequence[AgentProposalTrace],
    model: str,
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
            "dataset": DATASET_ID,
            "phenotype": PHENOTYPE,
            "split": "validation",
            "candidate_count": len(prepared.candidates),
            "scope_note": "PerturbHD-derived STATE-compatible slice; not leaderboard-comparable",
            "metrics": ["Recall@Budget=5%", "Recall@FDR=20%"],
        },
        "runtime": {
            "agent": "codex-via-pi",
            "model": model,
            "allowed_tools": ["state_predict"],
            "rounds_requested": max(0, len(results) - 1),
            "locked": evolution.state.locked,
            "accepted_head": evolution.state.head.strategy_id if evolution.state.head else None,
        },
        "provenance": {
            "state_checkpoint_sha256": prepared.checkpoint_sha256,
            "perturbhd_revision": PERTURBHD_REVISION,
            "calibration_split": "train",
            "calibration_examples": prepared.train_count,
            "calibration_r2": prepared.calibration_r2,
            "hidden_labels_visible_to_agent": False,
            "evaluation_sandbox": "rootless Podman, network=none, read-only, digest-pinned",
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
            cumulative_calls += 1
            cumulative_genes.update(evidence["queried_candidates"])
            cumulative_artifacts.update(evidence["artifact_refs"])
        round_record["cumulative"] = {
            "state_calls": cumulative_calls,
            "unique_candidates_inspected": len(cumulative_genes),
            "artifacts": len(cumulative_artifacts),
        }


def _ordered_state_artifacts(run_dir: Path) -> list[dict[str, Any]]:
    root = run_dir / "tool-artifacts"
    records: list[tuple[int, str, dict[str, Any]]] = []
    for path in root.rglob("*") if root.is_dir() else ():
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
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


def _run_state(
    paths: GeneDemoPaths,
    checkpoint: Path,
    basal_path: Path,
    candidate_tsv: Path,
    output: Path,
) -> None:
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=paths.gpu, WANDB_MODE="disabled")
    command = [
        str(paths.state_cli),
        "tx",
        "infer",
        "--model-dir",
        str(paths.state_model_dir),
        "--checkpoint",
        str(checkpoint),
        "--adata",
        str(basal_path),
        "--pert-col",
        "gene",
        "--celltype-col",
        "cell_line",
        "--batch-col",
        "gem_group",
        "--control-pert",
        CONTROL,
        "--tsv",
        str(candidate_tsv),
        "--output",
        str(output),
        "--seed",
        "42",
        "--quiet",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, env=env, timeout=1800)
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError("STATE inference failed")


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


def _mean_by_label(adata: Any, labels: Any) -> dict[str, Any]:
    import numpy as np

    return {
        label: np.asarray(adata.X[np.flatnonzero(labels == label)]).mean(axis=0)
        for label in np.unique(labels)
    }


def _top_effects(observation: str) -> list[dict[str, Any]]:
    try:
        value = json.loads(observation)
    except (TypeError, json.JSONDecodeError):
        return []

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
        return []
    return _rank_effects(effects)


def _rank_effects(effects: Mapping[str, Any]) -> list[dict[str, Any]]:
    ranked = sorted(
        ((str(gene), float(effect)) for gene, effect in effects.items()),
        key=lambda item: (-item[1], item[0]),
    )
    return [{"gene": gene, "effect": effect} for gene, effect in ranked[:5]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    "GeneDemoPaths",
    "PreparedGeneDemo",
    "SandboxedRankingClient",
    "build_evaluator_image",
    "create_state_only_executor",
    "hydrate_demo_evidence",
    "prepare_gene_demo",
    "run_gene_demo",
    "write_state_bridge_config",
]
