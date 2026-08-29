"""Project a real Tahoe GPU smoke result into the BIO Workbench manifest."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.bio import (
    ChemistryCatalog,
    CompoundRecord,
    create_chemistry_sandbox_suite,
)
from alphaapollo.data_preprocess.bio import prepare_drug_perturbation_task

CONTROL = "[('DMSO_TF', 0.0, 'uM')]"


def _baseline_summary(
    labels: tuple[bool, ...], scores: tuple[float, ...], budget: float
) -> dict[str, object]:
    budget_count = math.ceil(len(labels) * budget)
    ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    failure_count = sum(labels)
    hits = sum(labels[index] for index in ranked[:budget_count])
    return {
        "name": "released STATE-signal ranking",
        "metric": "recall_at_5pct",
        "budget_count": budget_count,
        "failure_count": failure_count,
        "hits_at_budget": hits,
        "recall_at_5pct": hits / failure_count if failure_count else 0.0,
    }


def _matrix_projection(values: np.ndarray, control_mean: np.ndarray) -> dict[str, object]:
    delta = values - control_mean
    feature_order = np.argsort(-np.abs(delta.mean(axis=0)), kind="stable")[:12]
    projected = delta[:8, feature_order]
    scale = max(float(np.abs(projected).max(initial=0.0)), 1e-8)
    return {
        "values": np.round(projected, 6).tolist(),
        "feature_ids": [f"HVG {int(index):04d}" for index in feature_order],
        "scale": scale,
        "source_cell_count": int(values.shape[0]),
        "source_feature_count": int(values.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-results", type=Path, required=True)
    parser.add_argument("--drug-metadata", type=Path, required=True)
    parser.add_argument("--model-artifact", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--gpu-receipt", type=Path, required=True)
    parser.add_argument("--chemistry-image", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", default="C32")
    args = parser.parse_args()

    import anndata as ad

    task, labels = prepare_drug_perturbation_task(
        state_results=args.state_results,
        drug_metadata=args.drug_metadata,
        model_artifact=args.model_artifact,
        context=args.context,
    )
    receipt = json.loads(args.gpu_receipt.read_text(encoding="utf-8"))
    if (
        receipt.get("kind") != "state_tahoe_gpu_smoke"
        or receipt.get("gpu", {}).get("host_index") != "4"
    ):
        raise ValueError("GPU receipt is not a verified Tahoe smoke on host GPU 4")

    requested = pd.read_csv(args.candidates, sep="\t")
    if list(requested.columns) != ["perturbation", "num_cells"]:
        raise ValueError("candidate TSV does not match the Tahoe smoke contract")
    by_label = {row.perturbation_label: index for index, row in enumerate(task.candidates)}
    selected_indices = []
    for label in requested["perturbation"].astype(str):
        if label not in by_label:
            raise ValueError(f"GPU candidate is outside the frozen task: {label!r}")
        selected_indices.append(by_label[label])

    predicted = ad.read_h5ad(args.prediction)
    perturbations = predicted.obs["drugname_drugconc"].astype(str)
    control_values = np.asarray(predicted.X[perturbations.eq(CONTROL)])
    if control_values.shape != (256, 2000):
        raise ValueError("GPU output has an unexpected C32 control block")
    control_mean = control_values.mean(axis=0)

    catalog = ChemistryCatalog(
        revision=f"Tahoe-100M:{task.metadata_sha256}",
        records=tuple(
            CompoundRecord(row.candidate_id, row.canonical_smiles) for row in task.candidates
        ),
    )
    selected_ids = [task.candidates[index].candidate_id for index in selected_indices]
    with tempfile.TemporaryDirectory(prefix="apollo-bio-drug-ui-") as directory:
        store = ArtifactStore(Path(directory) / "artifacts")
        suite = create_chemistry_sandbox_suite(
            image=args.chemistry_image,
            artifact_store=store,
            catalog=catalog,
            captured=True,
        )
        response = suite.execute(
            tool_id="compound_profile",
            request=ToolRequest(
                call_id="drug-ui-profile",
                tool_id="compound_profile",
                source="drug-gpu-ui",
                arguments={"candidate_ids": selected_ids},
            ),
            context=ExecutionContext(session_id="drug-gpu-ui"),
        )
        if response.exit_code != 0:
            raise RuntimeError(f"sandboxed chemistry projection failed: {response.stderr}")
        chemistry_body = json.loads(response.stdout)
    profiles = {row["candidate_id"]: row for row in chemistry_body["result"]["rows"]}

    rows = []
    for index in selected_indices:
        candidate = task.candidates[index]
        evidence = task.state_evidence[index]
        mask = perturbations.eq(candidate.perturbation_label)
        values = np.asarray(predicted.X[mask])
        expected_cells = int(
            requested.loc[
                requested["perturbation"].astype(str).eq(candidate.perturbation_label),
                "num_cells",
            ].iloc[0]
        )
        if values.shape != (expected_cells, 2000):
            raise ValueError(f"GPU output is incomplete for {candidate.candidate_id}")
        delta = values.mean(axis=0) - control_mean
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "compound": candidate.compound,
                "dose_um": candidate.dose_um,
                "canonical_smiles": candidate.canonical_smiles,
                "pubchem_cid": candidate.pubchem_cid,
                "chemistry": profiles[candidate.candidate_id],
                "released_state": {
                    "predicted_de_count": evidence.predicted_de_count,
                    "predicted_effect_rms": evidence.predicted_effect_rms,
                    "state_mse_delta": labels.state_mse_delta[index],
                    "no_change_mse_delta": labels.no_change_mse_delta[index],
                    "model_failure": labels.model_failure[index],
                },
                "gpu_forward": {
                    "cell_count": int(values.shape[0]),
                    "feature_count": int(values.shape[1]),
                    "effect_rms": float(np.sqrt(np.mean(np.square(delta)))),
                    "effect_abs_mean": float(np.mean(np.abs(delta))),
                    "response_matrix": _matrix_projection(values, control_mean),
                },
            }
        )

    baseline_scores = tuple(row.predicted_effect_rms for row in task.state_evidence)
    manifest = {
        "schema_version": 2,
        "kind": "state_drug_perturbation_gpu_smoke",
        "run_id": args.output.parent.name,
        "generated_at": datetime.fromtimestamp(
            args.prediction.stat().st_mtime, tz=timezone.utc
        ).isoformat(),
        "task": {
            "name": "Tahoe drug-perturbation reliability triage",
            "dataset": "Tahoe-100M / ST-HVG-Tahoe",
            "context": task.context,
            "candidate_count": len(task.candidates),
            "compound_count": len({row.compound for row in task.candidates}),
            "verification_budget_fraction": task.verification_budget_fraction,
            "hidden_model_failure_count": sum(labels.model_failure),
            "scope_note": (
                "Rank compound-dose conditions for secondary-model or wet-lab verification; "
                "this GPU panel is an acceptance smoke, not an independent hit benchmark."
            ),
            "gpu_panel_note": (
                "Six preselected conditions exercise success and failure display paths; "
                "they are not a representative sample of the task."
            ),
        },
        "baseline": _baseline_summary(
            labels.model_failure, baseline_scores, task.verification_budget_fraction
        ),
        "inference": {
            "gpu": {
                field: receipt["gpu"][field]
                for field in ("host_index", "name", "memory_total_mib", "visible_device")
            },
            "duration_s": receipt["duration_s"],
            "seed": receipt["seed"],
            "max_set_len": receipt["max_set_len"],
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "basal_sha256": receipt["basal_sha256"],
            "candidate_tsv_sha256": receipt["candidate_tsv_sha256"],
            "output_sha256": receipt["output_sha256"],
            "input_kind": "official C32 control-reference pseudobulk",
            "cuda_confirmation": receipt["cuda_confirmation"],
        },
        "chemistry": {
            "rdkit_revision": chemistry_body["result"]["rdkit_revision"],
            "fingerprint": chemistry_body["result"]["fingerprint"],
            "sandbox_receipt": chemistry_body["sandbox_receipt"],
        },
        "candidates": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f"{args.output.suffix}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
