"""Run a captured basal/candidate bundle through canonical sandboxed STATE."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.bio.state_binding import load_state_model_binding
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE
from alphaapollo.common.execution.tools.bio.vc import SandboxedVCPredictor


def _candidate_ids(path: Path) -> tuple[str, ...]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        candidates = tuple(row["perturbation"] for row in rows)
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("candidate TSV must contain unique perturbations")
    return candidates


def _retain_prediction(
    store: ArtifactStore,
    ref: ArtifactRef,
    output: Path,
) -> None:
    """Publish one verified content-addressed matrix at the run's stable path."""

    store.verify(ref)
    source = (store.root / ref.location).resolve()
    if not source.is_relative_to(store.root.resolve()) or not source.is_file():
        raise ValueError("predicted-cell artifact resolved outside its store")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError("retained STATE output must not be a symlink")
    digest = hashlib.sha256()
    temporary: Path | None = None
    try:
        with (
            source.open("rb") as input_handle,
            tempfile.NamedTemporaryFile(
                dir=output.parent,
                prefix=f".{output.name}.",
                delete=False,
            ) as output_handle,
        ):
            temporary = Path(output_handle.name)
            while chunk := input_handle.read(1024 * 1024):
                output_handle.write(chunk)
                digest.update(chunk)
            output_handle.flush()
            os.fsync(output_handle.fileno())
        if digest.hexdigest() != ref.hash:
            raise ValueError("retained STATE output digest does not match its artifact")
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--basal", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--pert-col", default="gene")
    parser.add_argument("--celltype-col", default="cell_line")
    parser.add_argument("--batch-col", default="gem_group")
    parser.add_argument("--control", default="non-targeting")
    args = parser.parse_args()

    candidates = _candidate_ids(args.candidates)
    binding = load_state_model_binding(args.binding)
    profile = VC_SANDBOX_PROFILE.with_overrides(image=binding.image_reference)
    args.out.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.out / "artifacts")
    predictor = SandboxedVCPredictor(
        artifact_store=store,
        basal_path=args.basal,
        candidate_tsv=args.candidates,
        pert_col=args.pert_col,
        celltype_col=args.celltype_col,
        batch_col=args.batch_col,
        control_perturbation=args.control,
        gpus=(args.gpu,),
        expected_checkpoint_sha256=binding.checkpoint_sha256,
        expected_model_spec_digest=binding.model_spec_digest,
        tool_contract_version=binding.runtime_binding.tool_contract_version,
        gpu_count=binding.gpu_count,
        seed=binding.seed,
        profile=profile,
    )
    prediction = predictor(
        basal_artifact=predictor.basal_artifact,
        candidate_ids=candidates,
        request=ToolRequest(call_id="state-smoke", tool_id="state_predict"),
        context=ExecutionContext(session_id="state-sandbox-smoke", branch_id="smoke"),
    )
    state_output = args.out / "private-preparation" / "state-predicted.h5ad"
    _retain_prediction(store, prediction.predicted_cells, state_output)
    run_receipt = {
        "schema_version": 1,
        "candidate_count": len(prediction.data["effects"]),
        "predicted_cells_artifact_id": prediction.predicted_cells.id,
        "predicted_cells_sha256": prediction.predicted_cells.hash,
        "state_output": str(state_output),
        "sandbox_receipt": prediction.sandbox_receipt,
        "evidence_artifact_id": prediction.sandbox_evidence_artifact.id,
    }
    _write_json_atomic(args.out / "state_sandbox_run.json", run_receipt)
    print(json.dumps(run_receipt, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
