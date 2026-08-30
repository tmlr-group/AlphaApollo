"""Run the fixed Bio analysis pipeline over a granted response H5AD."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.bio import (
    PREDICTED_CELLS_ARTIFACT_TYPE,
    STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
    BioScientificToolExecutor,
    PathwayEnrichmentProfile,
    create_analysis_sandbox_suite,
)


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--image", required=True)
    candidates_group = parser.add_mutually_exclusive_group(required=True)
    candidates_group.add_argument("--candidate", action="append")
    candidates_group.add_argument("--candidate-tsv", type=Path)
    parser.add_argument("--candidate-column", default="gene")
    parser.add_argument("--cell-context-column", default="cell_line")
    parser.add_argument("--control", default="non-targeting")
    args = parser.parse_args()

    profile_payload = json.loads(args.profile.read_text())
    profile = PathwayEnrichmentProfile(**profile_payload)
    if args.candidate_tsv is not None:
        with args.candidate_tsv.open(newline="", encoding="utf-8") as handle:
            candidates = tuple(
                row["perturbation"] for row in csv.DictReader(handle, delimiter="\t")
            )
    else:
        candidates = tuple(args.candidate)
    store = ArtifactStore(args.artifacts)
    matrix_ref = store.ref(
        store.put_file(
            args.matrix,
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="apollo-bio-analysis-smoke",
        )
    )
    manifest_ref = store.ref(
        store.put(
            _json_bytes(
                {
                    "schema_version": 1,
                    "kind": "state_response",
                    "revision": "captured-state-response-v1",
                    "data": {
                        "candidate_ids": list(candidates),
                        "candidate_count": len(candidates),
                        "predicted_cells_artifact_id": matrix_ref.id,
                        "predicted_cells_media_type": PREDICTED_CELLS_ARTIFACT_TYPE,
                    },
                }
            ),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="apollo-bio-analysis-smoke",
        )
    )
    suite = create_analysis_sandbox_suite(
        image=args.image,
        artifact_store=store,
        pathway_profile=profile,
        candidate_column=args.candidate_column,
        cell_context_column=args.cell_context_column,
        control_label=args.control,
        captured=True,
    )

    def blocked(**_):
        raise RuntimeError("analysis smoke grants no STATE or evaluator capability")

    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=blocked,
        benchmark_validator=blocked,
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=candidates,
        granted_artifacts=(manifest_ref, matrix_ref),
        allowed_tool_ids=(
            "feature_lookup",
            "anndata_qc",
            "differential_expression",
            "pathway_enrich",
        ),
        analysis_sandbox_suite=suite,
    )
    context = ExecutionContext(session_id="bio-analysis-sandbox-smoke", branch_id="smoke")

    def call(tool_id: str, arguments: dict) -> dict:
        response = executor.execute(
            ToolRequest(
                call_id=f"{tool_id}-smoke",
                tool_id=tool_id,
                arguments=arguments,
            ),
            context,
        )
        if response.exit_code != 0:
            raise RuntimeError(response.stderr)
        return json.loads(response.stdout)

    feature_ids = tuple(profile_payload["universe_gene_ids"][:2])
    feature = call(
        "feature_lookup",
        {
            "response_manifest_artifact_id": manifest_ref.id,
            "feature_ids": list(feature_ids),
        },
    )
    qc = call("anndata_qc", {"response_manifest_artifact_id": manifest_ref.id})
    differential = call(
        "differential_expression",
        {"response_manifest_artifact_id": manifest_ref.id, "top_n": 20},
    )
    pathway = call(
        "pathway_enrich",
        {
            "differential_expression_artifact_id": differential["artifact"]["id"],
            "top_n": 10,
        },
    )

    def summary(payload: dict) -> dict:
        result = payload["result"]
        rows = result.get("rows", result.get("dispositions", ()))
        return {
            "artifact_id": payload["artifact"]["id"],
            "row_count": len(rows),
            "sandbox_receipt": result["sandbox_receipt"],
        }

    print(
        json.dumps(
            {
                "matrix_sha256": matrix_ref.hash,
                "feature_lookup": summary(feature),
                "anndata_qc": summary(qc),
                "differential_expression": summary(differential),
                "pathway_enrich": summary(pathway),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
