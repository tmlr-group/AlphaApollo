"""Run a captured basal/candidate bundle through canonical sandboxed STATE."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.bio.state import STATE_CHECKPOINT_SHA256
from alphaapollo.common.execution.tools.bio.vc import SandboxedVCPredictor


def _candidate_ids(path: Path) -> tuple[str, ...]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        candidates = tuple(row["perturbation"] for row in rows)
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("candidate TSV must contain unique perturbations")
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--basal", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--pert-col", default="gene")
    parser.add_argument("--celltype-col", default="cell_line")
    parser.add_argument("--batch-col", default="gem_group")
    parser.add_argument("--control", default="non-targeting")
    args = parser.parse_args()

    candidates = _candidate_ids(args.candidates)
    predictor = SandboxedVCPredictor(
        artifact_store=ArtifactStore(args.artifacts),
        basal_path=args.basal,
        candidate_tsv=args.candidates,
        pert_col=args.pert_col,
        celltype_col=args.celltype_col,
        batch_col=args.batch_col,
        control_perturbation=args.control,
        gpus=(args.gpu,),
        state_revision=STATE_CHECKPOINT_SHA256,
        image=args.image,
    )
    prediction = predictor(
        basal_artifact=predictor.basal_artifact,
        candidate_ids=candidates,
        request=ToolRequest(call_id="state-smoke", tool_id="state_predict"),
        context=ExecutionContext(session_id="state-sandbox-smoke", branch_id="smoke"),
    )
    print(
        json.dumps(
            {
                "candidate_count": len(prediction.data["effects"]),
                "predicted_cells_artifact_id": prediction.predicted_cells.id,
                "predicted_cells_sha256": prediction.predicted_cells.hash,
                "sandbox_receipt": prediction.sandbox_receipt,
                "evidence_artifact_id": prediction.sandbox_evidence_artifact.id,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
