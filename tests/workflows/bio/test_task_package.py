from __future__ import annotations

import pytest

from alphaapollo.workflows.bio.task_package import (
    CandidateKey,
    TaskPackage,
    check_state_compatibility,
)


def _package(*rows: CandidateKey) -> TaskPackage:
    return TaskPackage(
        task_id="perturb-hd-g1",
        upstream_revision="upstream-commit",
        split="seed-1",
        evaluation_index=rows,
        evaluator_digest="sha256:evaluator",
        state_checkpoint_revision="state-revision",
        datasets=("k562",),
    )


def test_manifest_is_label_free_and_digest_is_deterministic() -> None:
    package = _package(CandidateKey("STAT1", "IFN_GAMMA_RESPONSE"))

    manifest = package.manifest()

    assert package.digest == package.digest
    assert manifest["evaluation_index"] == [{"pert": "STAT1", "pheno": "IFN_GAMMA_RESPONSE"}]
    assert "label" not in str(manifest).lower()
    assert "hit" not in str(manifest).lower()


def test_duplicate_evaluation_rows_fail_closed() -> None:
    row = CandidateKey("STAT1", "IFN_GAMMA_RESPONSE")
    with pytest.raises(ValueError, match="duplicate"):
        _package(row, row)


def test_compatibility_reports_missing_without_shrinking_index() -> None:
    package = _package(
        CandidateKey("STAT1", "IFN_GAMMA_RESPONSE"),
        CandidateKey("IRF1", "IFN_GAMMA_RESPONSE"),
    )

    report = check_state_compatibility(
        package,
        {"STAT1", "UNUSED"},
        checkpoint_revision="state-revision",
    )

    assert report.missing_perturbations == ("IRF1",)
    assert report.unused_checkpoint_perturbations == ("UNUSED",)
    assert len(package.evaluation_index) == 2
    with pytest.raises(ValueError, match="frozen evaluation index"):
        report.require_compatible()


def test_compatible_report_passes() -> None:
    package = _package(CandidateKey("STAT1", "IFN_GAMMA_RESPONSE"))
    report = check_state_compatibility(package, {"STAT1"}, checkpoint_revision="state-revision")

    assert report.compatible
    report.require_compatible()
