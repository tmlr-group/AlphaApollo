from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from alphaapollo.data_preprocess.bio.perturbhd import (
    ANALYSIS_ARCHIVE_DIGEST,
    DATASET_IDS,
    PerturbHDReconstructionComparison,
    PerturbHDReconstructionReport,
    PerturbHDSourceVerificationReport,
    PerturbHDSplitBuildReport,
    PerturbHDSplitManifest,
    SourceVerificationEntry,
    SplitManifestEvidence,
    SplitMember,
    canonical_digest,
    load_source_registry,
    unit_id,
)
from alphaapollo.data_preprocess.bio.perturbhd.reconstruct import write_json_atomic
from alphaapollo.data_preprocess.bio.perturbhd.reconstruction import (
    EFFECT_TOLERANCE,
    REPRESENTATIVE_UNIT,
    _candidate_index,
    _effects_are_finite,
    _insert_hits,
    run_all_unit_reconstruction,
    run_representative_reconstruction,
)


def test_missing_raw_evidence_publishes_inconclusive_report_and_no_unit(tmp_path: Path) -> None:
    split_build = _provisional_split_build(tmp_path)
    output_root = tmp_path / "output"
    stale = output_root / "reconstruction" / "units" / "stale"
    stale.mkdir(parents=True)
    (stale / "old").write_text("old", encoding="utf-8")
    gate_a = SimpleNamespace(
        status="passed",
        analysis_archive_digest=ANALYSIS_ARCHIVE_DIGEST,
        digest=f"sha256:{'c' * 64}",
    )

    with patch(
        "alphaapollo.data_preprocess.bio.perturbhd.reconstruction.load_conformance_report",
        return_value=gate_a,
    ):
        report = run_representative_reconstruction(
            cache_root=tmp_path / "cache",
            split_build=split_build,
            conformance_report=tmp_path / "conformance.json",
            archive=tmp_path / "analysis.zip",
            output_root=output_root,
        )

    assert report.status == "inconclusive"
    assert report.classification == "insufficient-evidence"
    assert report.missing_evidence
    generation = output_root / "reconstruction"
    assert not (generation / "units").exists()
    disk_report = PerturbHDReconstructionReport.model_validate_json(
        (generation / "reports" / "reconstruction-gate-b.json").read_bytes()
    )
    assert disk_report.digest == report.digest
    source = json.loads((generation / "reports" / "source-verification.json").read_text())
    assert source["status"] == "inconclusive"
    assert source["scope"] == "representative"


def test_invalid_gate_a_publishes_failed_report(tmp_path: Path) -> None:
    split_build = _provisional_split_build(tmp_path)

    with patch(
        "alphaapollo.data_preprocess.bio.perturbhd.reconstruction.load_conformance_report",
        side_effect=ValueError("malformed protected path that must not be copied"),
    ):
        report = run_representative_reconstruction(
            cache_root=tmp_path / "cache",
            split_build=split_build,
            conformance_report=tmp_path / "conformance.json",
            archive=tmp_path / "analysis.zip",
            output_root=tmp_path / "output",
        )

    assert report.status == "failed"
    assert report.classification == "reconstruction-error"
    assert report.errors == ("Gate A report is invalid: ValueError",)


def test_raw_failure_redacts_protected_exception_message(tmp_path: Path) -> None:
    registry = load_source_registry()
    source_report = PerturbHDSourceVerificationReport(
        scope="representative",
        status="passed",
        source_registry_digest=registry.digest,
        entries=(
            SourceVerificationEntry(
                source_id="perturb-hd-repository",
                status="verified",
                observed_revision="a" * 40,
                license_id="test",
            ),
            SourceVerificationEntry(
                source_id="nadig-hepg2",
                status="verified",
                observed_size=1,
                observed_sha256=f"sha256:{'a' * 64}",
                license_id="test",
            ),
            SourceVerificationEntry(
                source_id="msigdb-h-all-2026-1-hs",
                status="verified",
                observed_size=1,
                observed_sha256=f"sha256:{'b' * 64}",
                license_id="test",
            ),
        ),
    )
    split_report = SimpleNamespace(
        status="passed",
        missing_evidence=(),
        digest=f"sha256:{'d' * 64}",
    )
    gate_a = SimpleNamespace(
        status="passed",
        analysis_archive_digest=ANALYSIS_ARCHIVE_DIGEST,
        digest=f"sha256:{'c' * 64}",
    )
    protected = "SECRET_EFFECT_VALUE/private/input.h5ad"

    with (
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruction.verify_sources",
            return_value=source_report,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruction.load_contract",
            return_value=split_report,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruction.load_conformance_report",
            return_value=gate_a,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruction._run_raw_gate",
            side_effect=RuntimeError(protected),
        ),
    ):
        report = run_representative_reconstruction(
            cache_root=tmp_path / "cache",
            split_build=tmp_path / "split-build",
            conformance_report=tmp_path / "conformance.json",
            archive=tmp_path / "analysis.zip",
            output_root=tmp_path / "output",
        )
    assert report.status == "failed"
    assert report.errors == ("raw reconstruction failed: RuntimeError",)
    assert protected not in json.dumps(report.model_dump(mode="json"))
    for path in (tmp_path / "output" / "reconstruction").rglob("*"):
        if path.is_file():
            assert protected not in path.read_text(encoding="utf-8")


def test_source_verification_failure_publishes_redacted_failed_report(tmp_path: Path) -> None:
    protected = "SECRET_PATH/private/source.h5ad"

    with patch(
        "alphaapollo.data_preprocess.bio.perturbhd.reconstruction.verify_sources",
        side_effect=PermissionError(protected),
    ):
        report = run_representative_reconstruction(
            cache_root=tmp_path / "cache",
            split_build=tmp_path / "missing-splits",
            conformance_report=tmp_path / "missing-gate-a.json",
            archive=tmp_path / "analysis.zip",
            output_root=tmp_path / "output",
        )

    assert report.status == "failed"
    assert "Gate B source verification failed" in report.errors
    generation = tmp_path / "output" / "reconstruction"
    for path in generation.rglob("*"):
        if path.is_file():
            assert protected not in path.read_text(encoding="utf-8")


def test_all_unit_build_with_missing_raw_evidence_is_report_only(tmp_path: Path) -> None:
    split_build = _provisional_split_build(tmp_path)
    gate_a = SimpleNamespace(
        status="passed",
        analysis_archive_digest=ANALYSIS_ARCHIVE_DIGEST,
        digest=f"sha256:{'c' * 64}",
    )

    with patch(
        "alphaapollo.data_preprocess.bio.perturbhd.reconstruction.load_conformance_report",
        return_value=gate_a,
    ):
        report = run_all_unit_reconstruction(
            cache_root=tmp_path / "cache",
            split_build=split_build,
            conformance_report=tmp_path / "conformance.json",
            archive=tmp_path / "analysis.zip",
            output_root=tmp_path / "output",
        )

    assert report.status == "inconclusive"
    assert not report.units
    generation = tmp_path / "output" / "scale"
    assert (generation / "reports" / "scale-report.json").is_file()
    assert not (generation / "units").exists()


def test_candidate_index_is_test_perturbations_cross_lexical_phenotypes() -> None:
    split = PerturbHDSplitManifest(
        unit_id=REPRESENTATIVE_UNIT,
        dataset_id="nadig_hepg2_essential_full",
        seed=1,
        evidence_source="official",
        generator_revision="cell-gears-0.1.2",
        environment_digest=f"sha256:{'a' * 64}",
        members=(
            SplitMember(perturbation="A", split="train"),
            SplitMember(perturbation="B", split="test"),
            SplitMember(perturbation="C", split="val"),
            SplitMember(perturbation="D", split="test"),
        ),
    )

    index = _candidate_index(split, ("H1", "H2"))

    assert [(row.position, row.pert, row.pheno) for row in index.rows] == [
        (0, "B", "H1"),
        (1, "B", "H2"),
        (2, "D", "H1"),
        (3, "D", "H2"),
    ]


def test_hit_construction_preserves_boundary_ties() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "pert": [f"P{index}" for index in range(10)],
            "pheno": ["H1"] * 10,
            "mean_diff": [9.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )

    labels = _insert_hits(frame)

    assert labels["hit_threshold"].unique().tolist() == [9.0]
    assert int(labels["hit"].sum()) == 2


def test_non_finite_pathway_effects_are_rejected() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "mean": [0.0, 1.0],
            "mean_diff": [0.0, float("nan")],
        }
    )

    assert not _effects_are_finite(frame)


def test_reconstruction_comparison_derives_all_match_fields() -> None:
    comparison = PerturbHDReconstructionComparison(
        split_members=3,
        pathway_count=50,
        expected_pathway_rows=100,
        observed_pathway_rows=100,
        expected_pathway_keys_digest=f"sha256:{'a' * 64}",
        observed_pathway_keys_digest=f"sha256:{'a' * 64}",
        formal_candidate_rows=100,
        official_replay_rows=95,
        expected_hit_count=4,
        observed_hit_count=4,
        max_abs_effect_error=EFFECT_TOLERANCE,
        effect_tolerance=EFFECT_TOLERANCE,
        split_membership_match=True,
        pathway_rows_match=True,
        effects_match=True,
        hit_counts_match=True,
        hit_assignments_match=True,
        candidate_index_match=True,
    )

    assert comparison.passed
    with pytest.raises(ValueError, match="effect match"):
        comparison.model_copy(update={"effects_match": False}).model_validate(
            comparison.model_copy(update={"effects_match": False}).model_dump()
        )


def _provisional_split_build(tmp_path: Path) -> Path:
    registry = load_source_registry()
    evidence = tuple(
        SplitManifestEvidence(
            unit_id=unit_id(dataset, seed),
            manifest_digest=canonical_digest({"dataset": dataset, "seed": seed}),
            member_count=3,
            train_count=1,
            val_count=1,
            test_count=1,
            evidence_source="artifact-derived",
        )
        for dataset in DATASET_IDS
        for seed in (1, 2, 3)
    )
    report = PerturbHDSplitBuildReport(
        status="inconclusive",
        source_registry_digest=registry.digest,
        analysis_archive_digest=ANALYSIS_ARCHIVE_DIGEST,
        manifests=evidence,
        missing_evidence=("raw cell-gears parity",),
    )
    root = tmp_path / "split-build"
    write_json_atomic(root / "reports" / "split-build.json", report)
    return root
