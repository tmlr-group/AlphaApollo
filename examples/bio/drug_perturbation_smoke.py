"""Real Tahoe/STATE task preparation plus sandboxed RDKit smoke test."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.bio import (
    ChemistryCatalog,
    CompoundRecord,
    create_chemistry_sandbox_suite,
)
from alphaapollo.data_preprocess.bio import prepare_drug_perturbation_task


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-results", type=Path, required=True)
    parser.add_argument("--drug-metadata", type=Path, required=True)
    parser.add_argument("--model-artifact", type=Path, required=True)
    parser.add_argument("--image", required=True, help="digest-pinned chemistry image")
    parser.add_argument("--context", default="C32")
    return parser


def _recall_at_budget(labels: tuple[bool, ...], scores: tuple[float, ...], budget: float) -> float:
    take = math.ceil(len(labels) * budget)
    ranked_indices = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    positives = sum(labels)
    return sum(labels[index] for index in ranked_indices[:take]) / positives if positives else 0.0


def main() -> None:
    args = _parser().parse_args()
    task, labels = prepare_drug_perturbation_task(
        state_results=args.state_results,
        drug_metadata=args.drug_metadata,
        model_artifact=args.model_artifact,
        context=args.context,
    )
    catalog = ChemistryCatalog(
        revision=f"Tahoe-100M:{task.metadata_sha256}",
        records=tuple(
            CompoundRecord(row.candidate_id, row.canonical_smiles) for row in task.candidates
        ),
    )
    by_compound = {}
    for row in task.candidates:
        by_compound.setdefault(row.compound, row.candidate_id)
    selected = tuple(by_compound.values())[:3]

    with tempfile.TemporaryDirectory(prefix="apollo-bio-drug-smoke-") as directory:
        store = ArtifactStore(Path(directory) / "artifacts")
        suite = create_chemistry_sandbox_suite(
            image=args.image,
            artifact_store=store,
            catalog=catalog,
            captured=True,
        )
        context = ExecutionContext(session_id="real-tahoe-rdkit-smoke")
        profile = suite.execute(
            tool_id="compound_profile",
            request=ToolRequest(
                call_id="profile-real-tahoe",
                tool_id="compound_profile",
                source="smoke",
                arguments={"candidate_ids": list(selected)},
            ),
            context=context,
        )
        similarity = suite.execute(
            tool_id="compound_similarity",
            request=ToolRequest(
                call_id="similarity-real-tahoe",
                tool_id="compound_similarity",
                source="smoke",
                arguments={
                    "query_candidate_id": selected[0],
                    "reference_candidate_ids": list(selected),
                },
            ),
            context=context,
        )
        if profile.exit_code != 0 or similarity.exit_code != 0:
            raise RuntimeError(
                f"chemistry sandbox failed: profile={profile.stderr} similarity={similarity.stderr}"
            )
        profile_body = json.loads(profile.stdout)
        similarity_body = json.loads(similarity.stdout)

    scores = tuple(row.predicted_effect_rms for row in task.state_evidence)
    print(
        json.dumps(
            {
                "task_id": task.task_id,
                "context": task.context,
                "model_revision": task.model_revision,
                "metadata_source": task.metadata_source,
                "model_artifact_sha256": task.model_artifact_sha256,
                "state_results_sha256": task.source_frame_sha256,
                "metadata_sha256": task.metadata_sha256,
                "candidate_count": len(task.candidates),
                "compound_count": len({row.compound for row in task.candidates}),
                "hidden_model_failure_count": sum(labels.model_failure),
                "state_signal_baseline_recall_at_5pct": _recall_at_budget(
                    labels.model_failure, scores, 0.05
                ),
                "rdkit_profile": profile_body["result"],
                "rdkit_similarity": similarity_body["result"],
                "profile_sandbox_receipt": profile_body["sandbox_receipt"],
                "similarity_sandbox_receipt": similarity_body["sandbox_receipt"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
