from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from alphaapollo.data_preprocess.bio.perturbhd import (
    ANALYSIS_ARCHIVE_DIGEST,
    DATASET_IDS,
    GATE_B_SOURCE_IDS,
    PerturbHDSourceVerificationReport,
    PerturbHDSplitManifest,
    SourceVerificationEntry,
    acquire_source,
    build_artifact_split_manifests,
    build_official_split_manifests,
    load_source_registry,
    verify_sources,
)
from alphaapollo.data_preprocess.bio.perturbhd.reconstruct import (
    _observe_revision,
    _read_official_split_pickle,
    _split_manifest,
    gate_b_verification_failure,
    write_json_atomic,
)


def test_source_registry_separates_verified_identity_from_license_status() -> None:
    registry = load_source_registry()
    entries = {entry.source_id: entry for entry in registry.entries}

    assert len(entries) == 9
    assert entries["analysis-data"].expected_size == 130_762_332
    assert entries["analysis-data"].identity_status == "verified"
    assert entries["analysis-data"].license_status == "unknown"
    assert entries["replogle-k562-gw"].expected_size == 65_830_941_948
    assert entries["replogle-k562-gw"].identity_status == "unverified"
    assert entries["replogle-k562-gw"].source_id not in DATASET_IDS


def test_acquisition_refuses_sources_without_reviewed_content_pins(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no reviewed content pin"):
        acquire_source("replogle-k562-essential", tmp_path)


def test_source_verification_is_inconclusive_when_required_files_or_licenses_are_missing(
    tmp_path: Path,
) -> None:
    report = verify_sources(tmp_path, scope="gate-b")

    assert report.status == "inconclusive"
    assert {entry.status for entry in report.entries} == {"missing"}
    code = next(entry for entry in report.entries if entry.source_id == "perturb-hd-repository")
    assert code.status == "missing"
    assert code.observed_revision is None
    assert code.reason_code == "checkout_missing"


def test_gate_b_source_validator_rejects_wrong_scope(tmp_path: Path) -> None:
    registry = load_source_registry()
    report = verify_sources(tmp_path, scope="gate-a")

    assert gate_b_verification_failure(registry, report) == (
        "source verification scope does not cover Gate B"
    )


def test_source_verification_rejects_symlinked_cache_parent(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "downloads").symlink_to(outside, target_is_directory=True)

    report = verify_sources(tmp_path, scope="gate-a")

    assert report.status == "failed"
    analysis = next(entry for entry in report.entries if entry.source_id == "analysis-data")
    assert analysis.status == "mismatch"
    assert analysis.reason_code == "unsafe_cache_path"


@pytest.mark.parametrize("leaf_kind", ["symlink", "fifo"])
def test_source_verification_rejects_unsafe_cache_leaf(
    tmp_path: Path,
    leaf_kind: str,
) -> None:
    source = tmp_path / "downloads" / "analysis-data"
    source.mkdir(parents=True)
    leaf = source / "analysis_data.zip"
    if leaf_kind == "symlink":
        target = tmp_path / "target"
        target.write_bytes(b"not the archive")
        leaf.symlink_to(target)
    else:
        os.mkfifo(leaf)

    report = verify_sources(tmp_path, scope="gate-a")

    assert report.status == "failed"
    analysis = next(entry for entry in report.entries if entry.source_id == "analysis-data")
    assert analysis.status == "mismatch"
    assert analysis.reason_code == "unsafe_cache_path"


def test_revision_source_requires_exact_clean_checkout_root(tmp_path: Path) -> None:
    registry = load_source_registry()
    entry = next(item for item in registry.entries if item.source_id == "perturb-hd-repository")
    checkout = tmp_path / "checkouts" / entry.checkout_path
    revision = _initialize_git_repository(checkout)

    assert _observe_revision(entry, tmp_path) == revision

    (checkout / "untracked.py").write_text("pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tracked modifications"):
        _observe_revision(entry, tmp_path)


def test_revision_source_rejects_directory_in_parent_worktree(tmp_path: Path) -> None:
    _initialize_git_repository(tmp_path)
    registry = load_source_registry()
    entry = next(item for item in registry.entries if item.source_id == "perturb-hd-repository")
    checkout = tmp_path / "checkouts" / entry.checkout_path
    checkout.mkdir(parents=True)

    with pytest.raises(ValueError, match="worktree root"):
        _observe_revision(entry, tmp_path)


def test_split_manifest_collapses_phenotypes_without_changing_membership() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        [
            {"pert": pert, "split-1": split}
            for pheno in ("H1", "H2")
            for pert, split in (("A", "train"), ("B", "val"), ("C", "test"))
        ]
    )

    manifest = _split_manifest(
        frame,
        dataset_id="nadig_hepg2_essential_full",
        seed=1,
        environment_digest=f"sha256:{'a' * 64}",
    )

    assert [(member.perturbation, member.split) for member in manifest.members] == [
        ("A", "train"),
        ("B", "val"),
        ("C", "test"),
    ]
    assert manifest.evidence_source == "artifact-derived"


def test_split_manifest_omits_fully_unmapped_perturbations() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        [
            {"pert": pert, "split-1": split}
            for pheno in ("H1", "H2")
            for pert, split in (
                ("A", "train"),
                ("B", "val"),
                ("C", "test"),
                ("unmapped", None),
            )
        ]
    )

    manifest = _split_manifest(
        frame,
        dataset_id="nadig_hepg2_essential_full",
        seed=1,
        environment_digest=f"sha256:{'a' * 64}",
    )

    assert {member.perturbation for member in manifest.members} == {"A", "B", "C"}


@pytest.mark.parametrize("invalid", ["holdout", 7])
def test_split_manifest_rejects_unknown_assignments(invalid: object) -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        [
            {"pert": "A", "split-1": "train"},
            {"pert": "B", "split-1": "val"},
            {"pert": "C", "split-1": "test"},
            {"pert": "D", "split-1": invalid},
        ]
    )

    with pytest.raises(ValueError, match="unsupported"):
        _split_manifest(
            frame,
            dataset_id="nadig_hepg2_essential_full",
            seed=1,
            environment_digest=f"sha256:{'a' * 64}",
        )


def test_split_manifest_rejects_conflicting_assignments() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        [
            {"pert": "A", "split-1": "train"},
            {"pert": "A", "split-1": "test"},
            {"pert": "B", "split-1": "val"},
        ]
    )

    with pytest.raises(ValueError, match="conflicting"):
        _split_manifest(
            frame,
            dataset_id="nadig_hepg2_essential_full",
            seed=1,
            environment_digest=f"sha256:{'a' * 64}",
        )


def test_artifact_split_build_publishes_one_inconclusive_bundle(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        [
            {"pert": pert, "split-1": split, "split-2": split, "split-3": split}
            for pheno in ("H1", "H2")
            for pert, split in (("A", "train"), ("B", "val"), ("C", "test"))
        ]
    )

    @contextmanager
    def verified(_archive: Path):
        yield tmp_path, ANALYSIS_ARCHIVE_DIGEST

    stale = tmp_path / "output" / "split-build"
    stale.mkdir(parents=True)
    (stale / "stale").write_text("old", encoding="utf-8")
    with (
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruct.verified_analysis_directory",
            verified,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruct._read_split_frame",
            return_value=frame,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruct._package_version",
            return_value="test",
        ),
    ):
        report = build_artifact_split_manifests(
            tmp_path / "analysis.zip",
            tmp_path / "output",
        )

    assert report.status == "inconclusive"
    bundle = tmp_path / "output" / "split-build"
    assert not (bundle / "stale").exists()
    assert len(tuple((bundle / "splits").glob("*.json"))) == 12
    disk_report = json.loads((bundle / "reports" / "split-build.json").read_text())
    assert disk_report["status"] == "inconclusive"


def test_official_split_build_normalizes_twelve_primitive_pickles(tmp_path: Path) -> None:
    registry = _reviewed_test_registry()
    verification = PerturbHDSourceVerificationReport(
        scope="gate-b",
        status="passed",
        source_registry_digest=registry.digest,
        entries=tuple(
            _verified_source_evidence(registry, source_id) for source_id in GATE_B_SOURCE_IDS
        ),
    )
    verification_path = write_json_atomic(tmp_path / "source-report.json", verification)
    split_root = tmp_path / "generated"
    for dataset_id in DATASET_IDS:
        for seed in (1, 2, 3):
            path = split_root / dataset_id / "splits" / f"{dataset_id}_simulation_{seed}_0.75.pkl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(
                pickle.dumps(
                    {
                        "train": ["A+ctrl", "ctrl"],
                        "val": ["ctrl+B"],
                        "test": ["C+ctrl"],
                    }
                )
            )

    with patch(
        "alphaapollo.data_preprocess.bio.perturbhd.reconstruct.load_source_registry",
        return_value=registry,
    ):
        reference_build = _build_reference_split_bundle(tmp_path)
        report = build_official_split_manifests(
            split_root,
            verification_path,
            reference_build,
            tmp_path / "output",
            environment_digest=f"sha256:{'b' * 64}",
        )

    assert report.status == "passed"
    assert len(report.manifests) == 12
    bundled_source = PerturbHDSourceVerificationReport.model_validate_json(
        (tmp_path / "output" / "split-build" / "reports" / "source-verification.json").read_bytes()
    )
    assert bundled_source.digest == verification.digest
    paths = sorted((tmp_path / "output" / "split-build" / "splits").glob("*.json"))
    assert len(paths) == 12
    manifest = PerturbHDSplitManifest.model_validate_json(paths[0].read_bytes())
    assert [(item.perturbation, item.split) for item in manifest.members] == [
        ("A", "train"),
        ("B", "val"),
        ("C", "test"),
    ]


def test_official_split_build_is_inconclusive_without_passed_sources(tmp_path: Path) -> None:
    verification = verify_sources(tmp_path / "cache", scope="gate-b")
    verification_path = write_json_atomic(tmp_path / "source-report.json", verification)
    reference_build = _build_reference_split_bundle(tmp_path)

    report = build_official_split_manifests(
        tmp_path / "missing",
        verification_path,
        reference_build,
        tmp_path / "output",
        environment_digest=f"sha256:{'b' * 64}",
    )

    assert report.status == "inconclusive"
    assert not report.manifests
    assert report.missing_evidence
    assert not (tmp_path / "output" / "split-build" / "splits").exists()


def test_official_split_pickle_cannot_load_globals(tmp_path: Path) -> None:
    path = tmp_path / "malicious.pkl"
    path.write_bytes(pickle.dumps(os.system))

    with pytest.raises(pickle.UnpicklingError, match="global objects"):
        _read_official_split_pickle(path)


def _build_reference_split_bundle(tmp_path: Path) -> Path:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        [
            {"pert": pert, "split-1": split, "split-2": split, "split-3": split}
            for pheno in ("H1", "H2")
            for pert, split in (("A", "train"), ("B", "val"), ("C", "test"))
        ]
    )

    @contextmanager
    def verified(_archive: Path):
        yield tmp_path, ANALYSIS_ARCHIVE_DIGEST

    output = tmp_path / "reference"
    with (
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruct.verified_analysis_directory",
            verified,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruct._read_split_frame",
            return_value=frame,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.reconstruct._package_version",
            return_value="test",
        ),
    ):
        report = build_artifact_split_manifests(tmp_path / "analysis.zip", output)
    assert report.status == "inconclusive"
    return output / "split-build"


def _reviewed_test_registry():
    registry = load_source_registry()
    payload = registry.model_dump(mode="json")
    for entry in payload["entries"]:
        if entry["source_id"] not in GATE_B_SOURCE_IDS:
            continue
        entry["identity_status"] = "verified"
        entry["license_status"] = "known"
        entry["license_id"] = entry["license_id"] or "test-license"
        if entry["filename"] is not None:
            entry["expected_size"] = entry["expected_size"] or 1
            digest = hashlib.sha256(entry["source_id"].encode()).hexdigest()
            entry["sha256"] = f"sha256:{digest}"
            payload["entries"] = tuple(payload["entries"])
    return type(registry).model_validate(payload)


def _verified_source_evidence(registry, source_id: str) -> SourceVerificationEntry:
    entry = next(item for item in registry.entries if item.source_id == source_id)
    return SourceVerificationEntry(
        source_id=source_id,
        status="verified",
        observed_size=entry.expected_size,
        observed_sha256=entry.sha256,
        observed_revision=entry.revision,
        license_id=entry.license_id,
    )


def _initialize_git_repository(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / "tracked.txt").write_text("evidence\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "tracked.txt"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=AlphaApollo Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-q",
            "-m",
            "fixture",
        ],
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.mark.skipif(
    not os.environ.get("PERTURBHD_ANALYSIS_ARCHIVE"),
    reason="set PERTURBHD_ANALYSIS_ARCHIVE to the pinned official analysis_data.zip",
)
def test_builds_twelve_provisional_artifact_derived_split_manifests(tmp_path: Path) -> None:
    report = build_artifact_split_manifests(
        Path(os.environ["PERTURBHD_ANALYSIS_ARCHIVE"]),
        tmp_path,
    )

    assert report.status == "inconclusive", report.errors
    assert len(report.manifests) == 12
    assert {item.evidence_source for item in report.manifests} == {"artifact-derived"}
    paths = sorted((tmp_path / "split-build" / "splits").glob("*.json"))
    assert len(paths) == 12
    for path in paths:
        manifest = PerturbHDSplitManifest.model_validate_json(path.read_bytes())
        assert manifest.unit_id == path.stem
        assert manifest.test_perturbations
    disk_report = json.loads(
        (tmp_path / "split-build" / "reports" / "split-build.json").read_text()
    )
    assert disk_report["status"] == "inconclusive"
