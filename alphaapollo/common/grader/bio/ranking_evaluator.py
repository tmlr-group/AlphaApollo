"""Build and call the protected evaluator for a frozen gene ranking."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.bio.evolution import RankingStrategy, RevisionEvaluation
from alphaapollo.common.grader.bio import (
    AggregateRunner,
    BioGradingConfig,
    EvaluationKey,
    PodmanEvaluationSandbox,
    RankingRow,
    RankingSubmission,
    ValidationBudget,
    evaluate_validation,
)


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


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


def build_ranking_evaluator(
    *,
    labels: Mapping[str, bool],
    phenotype: str,
    split_column: str,
    grading: BioGradingConfig,
) -> PodmanEvaluationSandbox:
    """Seal hidden labels into a local image and return its digest-pinned runner."""

    protected = {
        "phenotype": phenotype,
        "split_column": split_column,
        "budget": grading.metrics.budget_fraction,
        "fdr": grading.metrics.fdr_target,
        "labels": dict(labels),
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
        if built.returncode != 0:
            detail = built.stderr.strip() or built.stdout.strip() or "podman returned no output"
            raise RuntimeError(f"could not build protected evaluator image: {detail}")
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
    return grading.sandbox.build(image=f"{tag}@{image_digest}")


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
