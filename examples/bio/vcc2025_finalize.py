"""Generate an honest result package for a compatibility-blocked VCC run."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


class FinalizeError(RuntimeError):
    """Raised when final artifacts would overstate the completed experiment."""


REPRODUCIBLE_FILES = (
    "protocol/split_manifest.json",
    "methods/analog_map.jsonl",
    "methods/random_analog_sets.jsonl",
    "methods/identifier_mapping.jsonl",
    "methods/mapping_manifest.json",
    "methods/frozen_method_manifest.json",
    "methods/frozen_method_manifest.sha256",
    "evaluation/comparison.json",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FinalizeError(f"required JSON is missing or invalid: {path}") from error
    if not isinstance(value, dict):
        raise FinalizeError(f"required JSON is not an object: {path}")
    return value


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _record_blocked_ledger(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, object]] = []
    if path.exists():
        try:
            existing = [json.loads(line) for line in path.read_text().splitlines() if line]
        except json.JSONDecodeError as error:
            raise FinalizeError("test-once ledger contains invalid JSON") from error
    if any(item.get("event") in {"locked", "test_evaluated"} for item in existing):
        raise FinalizeError("cannot record a pre-lock blocker after method lock or test evaluation")
    identity = (record["event"], record["method_manifest_sha256"])
    if any(
        (item.get("event"), item.get("method_manifest_sha256")) == identity for item in existing
    ):
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def _phase_durations(path: Path) -> dict[str, float]:
    durations: dict[str, float] = {}
    try:
        records = [json.loads(line) for line in path.read_text().splitlines() if line]
    except (OSError, json.JSONDecodeError) as error:
        raise FinalizeError("commands ledger is missing or invalid") from error
    for record in records:
        try:
            started = datetime.fromisoformat(record["started_at"])
            completed = datetime.fromisoformat(record["completed_at"])
            phase = str(record["phase"])
        except (KeyError, TypeError, ValueError):
            continue
        durations[phase] = max(0.0, (completed - started).total_seconds())
    return durations


def compare_reproduction(primary_run_dir: Path, reproduction_run_dir: Path) -> int:
    """Compare deterministic artifacts from two independently materialized run dirs."""

    comparisons: list[dict[str, object]] = []
    for relative in REPRODUCIBLE_FILES:
        primary = primary_run_dir / relative
        reproduction = reproduction_run_dir / relative
        if not primary.is_file() or not reproduction.is_file():
            raise FinalizeError(f"reproduction artifact is missing: {relative}")
        primary_digest = _sha256(primary)
        reproduction_digest = _sha256(reproduction)
        comparisons.append(
            {
                "relative_path": relative,
                "primary_sha256": primary_digest,
                "reproduction_sha256": reproduction_digest,
                "identical": primary_digest == reproduction_digest,
            }
        )
    identical = all(item["identical"] is True for item in comparisons)
    record = {
        "schema_version": 1,
        "experiment_id": "vcc2025-frozen-vc-analog",
        "status": "passed" if identical else "failed",
        "primary_run_dir": str(primary_run_dir.resolve()),
        "reproduction_run_dir": str(reproduction_run_dir.resolve()),
        "artifacts": comparisons,
        "predictions_compared": False,
        "aggregate_metrics_compared": False,
        "reason_predictions_and_metrics_absent": ("state_output_gene_axis_not_identical_to_vcc"),
        "classification_unchanged": identical,
    }
    _write_json_atomic(primary_run_dir / "evaluation/reproducibility.json", record)
    return 0 if identical else 2


def finalize_engineering_blocked(run_dir: Path) -> int:
    """Finalize only the registered identical-gene-axis compatibility failure."""

    started_at = _utc_now()
    split_path = run_dir / "protocol/split_manifest.json"
    mapping_path = run_dir / "methods/mapping_manifest.json"
    compatibility_path = run_dir / "compatibility/state_output_axis_audit.json"
    asset_manifest_path = run_dir / "assets/asset_manifest.json"
    environment_path = run_dir / "environment.lock"
    leakage_path = run_dir / "protocol/leakage_audit.json"
    metric_mapping_path = run_dir / "protocol/official_metric_mapping.json"
    evidence_acquisition_path = run_dir / "evidence_acquisition_audit.json"
    commands_path = run_dir / "commands.jsonl"
    split = _load_json(split_path)
    mapping = _load_json(mapping_path)
    compatibility = _load_json(compatibility_path)
    environment = _load_json(environment_path)
    phase_durations = _phase_durations(commands_path)
    evidence_acquisition = _load_json(evidence_acquisition_path)
    try:
        evidence_download_seconds = (
            datetime.fromisoformat(str(evidence_acquisition["completed_at"]))
            - datetime.fromisoformat(str(evidence_acquisition["started_at"]))
        ).total_seconds()
    except (KeyError, ValueError) as error:
        raise FinalizeError("evidence acquisition timestamps are invalid") from error
    if mapping.get("protected_response_access") is not False:
        raise FinalizeError("mapping protected-response boundary is not verified")
    if compatibility.get("protected_response_values_accessed") is not False:
        raise FinalizeError("compatibility protected-response boundary is not verified")
    blockers = compatibility.get("blockers")
    if compatibility.get("status") != "engineering_blocked" or blockers != [
        "state_output_gene_axis_not_identical_to_vcc"
    ]:
        raise FinalizeError("unsupported or missing compatibility blocker")

    methods_dir = run_dir / "methods"
    method_manifest_path = methods_dir / "frozen_method_manifest.json"
    official_axis = compatibility.get("official_axis")
    if not isinstance(official_axis, dict):
        raise FinalizeError("compatibility official axis is absent")
    compatibility_contract = {
        "state_image": compatibility.get("state_image"),
        "model_axis": compatibility.get("model_axis"),
        "official_axis": {
            "count": official_axis.get("count"),
            "ordered_identifiers_sha256": official_axis.get("ordered_identifiers_sha256"),
        },
        "comparison": compatibility.get("comparison"),
        "blockers": blockers,
    }
    method_manifest = {
        "schema_version": 1,
        "experiment_id": "vcc2025-frozen-vc-analog",
        "status": "candidate_protocol_frozen_method_not_locked",
        "selection_status": "not_started_due_to_model_compatibility_failure",
        "test_evaluation_authorized": False,
        "test_evaluation_count": 0,
        "protected_response_policy": "validation/test response matrices are evaluator-only",
        "mapping_manifest_sha256": _sha256(mapping_path),
        "analog_map_sha256": mapping.get("analog_map_sha256"),
        "candidate_protocol": mapping.get("protocol"),
        "selected_k": None,
        "selected_tau": None,
        "selected_calibration": None,
        "state_image": compatibility.get("state_image"),
        "compatibility_contract_sha256": _canonical_digest(compatibility_contract),
        "blocking_reason": "state_output_gene_axis_not_identical_to_vcc",
    }
    _write_json_atomic(method_manifest_path, method_manifest)
    method_digest = _sha256(method_manifest_path)
    digest_path = methods_dir / "frozen_method_manifest.sha256"
    digest_path.write_text(f"{method_digest}  frozen_method_manifest.json\n", encoding="utf-8")

    ledger_path = run_dir / "evaluation/test_once_ledger.jsonl"
    _record_blocked_ledger(
        ledger_path,
        {
            "schema_version": 1,
            "experiment_id": "vcc2025-frozen-vc-analog",
            "event": "blocked_before_lock",
            "recorded_at": _utc_now(),
            "method_manifest_sha256": method_digest,
            "test_evaluation_count": 0,
            "protected_test_response_accessed": False,
            "reason": "state_output_gene_axis_not_identical_to_vcc",
        },
    )

    comparison = compatibility.get("comparison")
    if not isinstance(comparison, dict):
        raise FinalizeError("compatibility axis comparison is absent")
    split_summaries = split.get("splits")
    coverage = mapping.get("coverage")
    candidate_protocol = mapping.get("protocol")
    state_environment = environment.get("state")
    cell_eval_environment = environment.get("cell_eval")
    if not all(
        isinstance(item, dict)
        for item in (
            split_summaries,
            coverage,
            candidate_protocol,
            state_environment,
            cell_eval_environment,
        )
    ):
        raise FinalizeError("frozen split, mapping, or environment schema is invalid")
    evaluation = {
        "schema_version": 1,
        "experiment_id": "vcc2025-frozen-vc-analog",
        "status": "not_run_engineering_blocked",
        "result_classification": "engineering_blocked",
        "biological_conclusion": None,
        "method_manifest_sha256": method_digest,
        "test_evaluation_count": 0,
        "state_inference_calls": 0,
        "predictions_generated": False,
        "cell_eval_invoked": False,
        "metrics": {"PDS": None, "DES": None, "MAE": None},
        "confidence_intervals": None,
        "blockers": blockers,
    }
    _write_json_atomic(run_dir / "evaluation/comparison.json", evaluation)
    not_generated = {
        "status": "not_generated_engineering_blocked",
        "reason": blockers[0],
    }
    _write_json_atomic(run_dir / "predictions/NOT_GENERATED.json", not_generated)
    _write_json_atomic(run_dir / "metrics/NOT_GENERATED.json", not_generated)
    _write_json_atomic(
        run_dir / "evaluation/bootstrap_samples.NOT_GENERATED.json",
        {
            "status": "not_generated_engineering_blocked",
            "reason": blockers[0],
            "samples": 0,
        },
    )

    completed_at = _utc_now()
    reproducibility_path = run_dir / "evaluation/reproducibility.json"
    reproducibility = _load_json(reproducibility_path) if reproducibility_path.is_file() else None
    top_audit = {
        "schema_version": 1,
        "experiment_id": "vcc2025-frozen-vc-analog",
        "status": "engineering_blocked",
        "result_classification": "engineering_blocked",
        "started_at": started_at,
        "completed_at": completed_at,
        "biological_conclusion": None,
        "blockers": blockers,
        "protected_response_values_accessed_outside_evaluator": False,
        "full_test_evaluation_count": 0,
        "runtime": {
            "phase_seconds": phase_durations,
            "evidence_download_seconds": evidence_download_seconds,
            "state_inference_calls": 0,
            "gpu_inference_seconds": 0,
            "cell_eval_seconds": 0,
        },
        "artifacts": {
            "asset_manifest_sha256": _sha256(asset_manifest_path),
            "environment_lock_sha256": _sha256(environment_path),
            "evidence_acquisition_audit_sha256": _sha256(evidence_acquisition_path),
            "split_manifest_sha256": _sha256(split_path),
            "leakage_audit_sha256": _sha256(leakage_path),
            "official_metric_mapping_sha256": _sha256(metric_mapping_path),
            "mapping_manifest_sha256": _sha256(mapping_path),
            "compatibility_audit_sha256": _sha256(compatibility_path),
            "method_manifest_sha256": method_digest,
            "test_once_ledger_sha256": _sha256(ledger_path),
            "prediction_marker_sha256": _sha256(run_dir / "predictions/NOT_GENERATED.json"),
            "metric_marker_sha256": _sha256(run_dir / "metrics/NOT_GENERATED.json"),
        },
    }
    if reproducibility is not None:
        top_audit["reproducibility"] = reproducibility
        top_audit["artifacts"]["reproducibility_sha256"] = _sha256(reproducibility_path)
    _write_json_atomic(run_dir / "audit.json", top_audit)

    validation_targets = split_summaries["validation"]["target_count"]
    test_targets = split_summaries["test"]["target_count"]
    validation_coverage = coverage["validation"]["targets_with_top5"]
    test_coverage = coverage["test"]["targets_with_top5"]
    reproduction_section = ""
    if reproducibility is not None:
        reproduction_section = f"""

## Reproducibility

- Independent frozen-asset rerun: `{reproducibility["status"]}`.
- Deterministic artifacts compared: {len(reproducibility["artifacts"])}; all byte-identical:
  {str(reproducibility["status"] == "passed").lower()}.
- Predictions and aggregate metrics were not compared because neither blocked run generated
  them; the result classification was unchanged.
"""
    report = f"""# VCC 2025 frozen-STATE analog retrospective experiment

## Outcome

Result classification: `engineering_blocked`. The fixed STATE checkpoint emits
{comparison["actual_count"]:,} genes, while the official VCC contract requires an
identical ordered axis of {comparison["expected_count"]:,} genes. The first axis
mismatch is at index {comparison["first_mismatch_index"]} (`{comparison["first_actual_gene"]}`
versus `{comparison["first_expected_gene"]}`). Per the preregistered rule, no axis
imputation, pseudobulk approximation, STATE inference, validation scoring, method
selection, or test evaluation was performed.

No biological conclusion is reported.

## Frozen scope and mapping

- Official splits: {validation_targets} validation targets and {test_targets} test targets.
- Evidence versions: GO bundle `{candidate_protocol["go_bundle_release"]}` (ontology
  `{candidate_protocol["go_ontology_release"]}`) and
  STRING `{candidate_protocol["string_release"]}`.
- GO/STRING top-5 analog coverage: {validation_coverage}/{validation_targets} validation and
  {test_coverage}/{test_targets} test targets.
- Candidate methods: similarity-weighted analog ensembles over K={candidate_protocol["k_values"]}
  and tau={candidate_protocol["tau_values"]}, plus 20 matched random analog ensembles. They
  were mapped but not evaluated.
- Protected validation/test response values accessed outside evaluator: no.

## Metrics and confidence intervals

- PDS: unavailable (evaluation not run).
- DES: unavailable (evaluation not run).
- MAE: unavailable (evaluation not run).
- Confidence intervals: unavailable (zero evaluated targets and zero bootstrap samples).

These missing values are not benchmark performance. Arc `cell-eval` was not invoked,
and no raw prediction or evaluator artifacts exist because compatibility failed first.

## Method lock and test-once state

- Candidate protocol manifest SHA-256: `{method_digest}`.
- Manifest status: `candidate_protocol_frozen_method_not_locked`.
- Full test evaluations: 0.
- Ledger event: `blocked_before_lock`; test authorization remains false.

## Runtime, failures, and limitations

- STATE inference calls: 0; GPU inference cost: none.
- Preflight runtime: {phase_durations.get("preflight", 0.0):.3f} seconds; mapping runtime:
  {phase_durations.get("build_mapping", 0.0):.3f} seconds; compatibility check runtime:
  {phase_durations.get("state_compatibility", 0.0):.3f} seconds.
- Direct GO/STRING evidence download elapsed time: {evidence_download_seconds:.3f} seconds.
- Arc `cell-eval` runtime and evaluator cost: 0 (not invoked).
- Blocking check: `state_output_gene_axis_not_identical_to_vcc`.
- STATE image: `{state_environment["image_reference"]}`; checkpoint SHA-256:
  `{state_environment["checkpoint_sha256"]}`.
- Pinned evaluator candidate: Arc `cell-eval` `{cell_eval_environment["planned_version"]}` at
  `{cell_eval_environment["planned_git_commit"]}`; it was source-verified but not invoked.
- Frozen STATE axis SHA-256: `{comparison["actual_ordered_identifiers_sha256"]}`.
- Official VCC axis SHA-256: `{comparison["expected_ordered_identifiers_sha256"]}`.
- The checkpoint is a K562 few-shot model and no recovered training-membership manifest
  proves strict model-unseen status. This does not alter the earlier axis failure.
- This run cannot answer whether analog evidence outperforms matched random ensembles.
{reproduction_section}"""
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    with (run_dir / "commands.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "phase": "finalize_engineering_blocked",
                    "started_at": started_at,
                    "completed_at": completed_at,
                    "argv": sys.argv,
                    "exit_code": 2,
                },
                sort_keys=True,
            )
            + "\n"
        )
    return 2
