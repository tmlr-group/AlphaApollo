"""Compose the deterministic VC-Ridge baseline with the protected evaluator."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

from alphaapollo.common.execution.bio import (
    STATE_INFERENCE_SEED,
    load_state_model_binding,
    rank_vc_effects,
    run_state_inference,
    state_inference_output_is_reusable,
)
from alphaapollo.common.grader.bio import AggregateRunner, ValidationBudget, evaluate_validation
from alphaapollo.data_preprocess.bio import (
    CONTROL,
    PERTURBHD_REVISION,
    PHENOTYPE,
    GeneDiscoveryInputs,
    PreparedGeneDiscovery,
    load_gene_discovery_evidence,
    prepare_gene_discovery_inputs,
)

from .gene_discovery import DEFAULT_BUDGET, DEFAULT_FDR, build_evaluator_image

VC_BASELINE_MANIFEST = "vc_baseline_run.json"


def run_vc_baseline(paths: GeneDiscoveryInputs) -> Path:
    """Run STATE once, rank by its calibrated effects, and evaluate once."""

    binding = load_state_model_binding(paths.state_model_binding)
    prepared_inputs = prepare_gene_discovery_inputs(
        paths,
        reuse_state_output=False,
    )
    if not state_inference_output_is_reusable(
        output=prepared_inputs.state_output,
        basal_path=prepared_inputs.basal_path,
        candidate_tsv=prepared_inputs.candidate_tsv,
        control_perturbation=CONTROL,
        binding=binding,
    ):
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
    prepared = load_gene_discovery_evidence(prepared_inputs)
    evaluator = build_evaluator_image(prepared)
    write_vc_baseline_result(prepared, evaluator=evaluator, run_dir=paths.run_dir)
    return paths.run_dir / VC_BASELINE_MANIFEST


def write_vc_baseline_result(
    prepared: PreparedGeneDiscovery,
    *,
    evaluator: AggregateRunner,
    run_dir: Path,
) -> Mapping[str, object]:
    """Evaluate one prepared VC-only ranking and atomically write its manifest."""

    if (
        prepared.calibration_alpha is None
        or not math.isfinite(prepared.calibration_alpha)
        or prepared.calibration_alpha <= 0
    ):
        raise ValueError("VC baseline requires a positive fitted Ridge alpha")
    baseline = rank_vc_effects(prepared.candidates, prepared.effects)
    submission = baseline.to_submission(PHENOTYPE)
    metrics = evaluate_validation(evaluator, ValidationBudget(1), submission)
    ranked_rows = [
        {
            "rank": rank,
            "candidate_id": candidate,
            "score": baseline.scores[candidate],
        }
        for rank, candidate in enumerate(baseline.ranking, start=1)
    ]
    identity = {
        "method_revision": baseline.method_revision,
        "checkpoint_sha256": prepared.checkpoint_sha256,
        "state_image_digest": prepared.state_image_digest,
        "perturbhd_revision": PERTURBHD_REVISION,
        "phenotype": PHENOTYPE,
        "ranking": ranked_rows,
    }
    run_id = f"vc-ridge-{hashlib.sha256(_json_bytes(identity)).hexdigest()[:12]}"
    payload: dict[str, object] = {
        "schema_version": 1,
        "kind": "state_gene_discovery_vc_baseline",
        "run_id": run_id,
        "task": {
            "dataset": prepared.dataset_id,
            "phenotype": PHENOTYPE,
            "split": "validation",
            "candidate_count": len(prepared.candidates),
            "budget_fraction": DEFAULT_BUDGET,
            "fdr_target": DEFAULT_FDR,
            "scope_note": "PerturbHD-derived STATE-compatible slice; not leaderboard-comparable",
        },
        "method": {
            "name": "VC-Ridge",
            "revision": baseline.method_revision,
            "uses_agent": False,
            "uses_evolution": False,
            "allowed_tools": [],
            "score_semantics": "VC-predicted mean_diff; larger ranks first",
            "tie_break": "candidate_id ascending",
        },
        "provenance": {
            "state_checkpoint_sha256": prepared.checkpoint_sha256,
            "state_image_reference": prepared.state_image_reference,
            "state_image_digest": prepared.state_image_digest,
            "state_output_sha256": prepared.state_output_sha256,
            "state_inference_seed": STATE_INFERENCE_SEED,
            "perturbhd_revision": PERTURBHD_REVISION,
            "calibration_split": "train",
            "calibration_examples": prepared.train_count,
            "calibration_r2": prepared.calibration_r2,
            "calibration_r2_scope": "in_sample_train",
            "calibration_validation": prepared.calibration_validation,
            "candidate_audit": prepared.candidate_audit,
            "calibration_alpha": prepared.calibration_alpha,
            "validation_labels_visible_to_scorer": False,
            "evaluation_sandbox": "rootless Podman, network=none, read-only, digest-pinned",
        },
        "ranking": ranked_rows,
        "metrics": metrics.to_wire(),
        "updated_at": time.time(),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    destination = run_dir / VC_BASELINE_MANIFEST
    _write_json_atomic(destination, payload)
    return payload


def _write_json_atomic(destination: Path, payload: Mapping[str, object]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(_json_bytes(payload))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


__all__ = ["VC_BASELINE_MANIFEST", "run_vc_baseline", "write_vc_baseline_result"]
