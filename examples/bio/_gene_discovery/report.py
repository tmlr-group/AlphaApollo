"""Render stored gene-discovery evidence without running scientific tools."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.bio.evolution import (
    StateEvolutionRunner,
)
from alphaapollo.common.grader.bio import BioGradingConfig
from alphaapollo.data_preprocess.bio import (
    CONTROL,
    PERTURBHD_REVISION,
    PreparedGeneDiscovery,
)

from ..agent import AgentProposalTrace
from ..config import load_bio_experiment_config
from ..gene_loci import load_gene_locus_view

_GENE_EXPERIMENT = load_bio_experiment_config("gene_discovery")


def hydrate_demo_evidence(run_dir: Path) -> dict[str, Any]:
    """Repair the external-call/MCP-call identity seam from stored STATE artifacts."""

    destination = Path(run_dir) / "demo_run.json"
    payload = json.loads(destination.read_text(encoding="utf-8"))
    _hydrate_payload_evidence(payload, Path(run_dir))
    return _write_payload(Path(run_dir), payload)


def _write_demo_view(
    run_dir: Path,
    prepared: PreparedGeneDiscovery,
    evolution: StateEvolutionRunner,
    results: Sequence[Any],
    traces: Sequence[AgentProposalTrace],
    model: str,
    thinking: str,
    *,
    tool_ids: tuple[str, ...] = _GENE_EXPERIMENT.tool_ids,
    config_digest: str | None = None,
    grading: BioGradingConfig = _GENE_EXPERIMENT.grading,
    failure: str | None = None,
    agent: str = "codex_via_pi",
    provider: str | None = None,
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
                "status": "failed"
                if evaluation is None
                else "accepted"
                if result.accepted
                else "rejected",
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
        "status": "failed" if failure else "completed" if evolution.state.locked else "running",
        "failure": failure,
        "run_id": evolution.state.run_id,
        "task": {
            "name": "gene discovery",
            "dataset": prepared.dataset_id,
            "phenotype": prepared.phenotype,
            "split_column": prepared.split_column,
            "split": "validation",
            "candidate_count": len(prepared.candidates),
            "scope_note": "PerturbHD-derived STATE-compatible slice; not leaderboard-comparable",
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
            "calibration_r2_scope": "in_sample_train",
            "calibration_validation": prepared.calibration_validation,
            "candidate_audit": prepared.candidate_audit,
            "hidden_labels_visible_to_agent": False,
            "evaluation_sandbox": "rootless Podman, network=none, read-only, digest-pinned",
            "config_digest": config_digest,
        },
        "rounds": rounds,
        "updated_at": time.time(),
    }
    _hydrate_payload_evidence(payload, run_dir)
    return _write_payload(run_dir, payload)


def _hydrate_payload_evidence(payload: dict[str, Any], run_dir: Path) -> None:
    artifacts = {item["id"]: item for item in _state_response_artifacts(run_dir)}
    cumulative_calls = 0
    cumulative_genes: set[str] = set()
    cumulative_artifacts: set[str] = set()
    for round_record in payload["rounds"]:
        for evidence in round_record["tool_evidence"]:
            matches = [artifacts[ref] for ref in set(evidence["artifact_refs"]) if ref in artifacts]
            # Missing or ambiguous identity is absence, never an ordinal join.
            if len(matches) == 1:
                artifact = matches[0]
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
    try:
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
                np.asarray(matrix.X[sampled_rows])[:, feature_indexes]
                - control_mean[feature_indexes]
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
    finally:
        matrix.file.close()


def _state_response_artifacts(run_dir: Path) -> list[dict[str, Any]]:
    root = run_dir / "tool-artifacts"
    records: list[dict[str, Any]] = []
    if not root.is_dir():
        return records
    store = ArtifactStore(root)
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            content = store.get(ArtifactRef(id=path.name, hash=path.name))
            payload = json.loads(content)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping) or payload.get("kind") != "state_response":
            continue
        data = payload.get("data")
        if not isinstance(data, Mapping):
            continue
        effects = data.get("effects")
        if not isinstance(effects, Mapping):
            continue
        records.append({"id": path.name, "effects": dict(effects)})
    return records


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
