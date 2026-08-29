from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from alphaapollo.data_preprocess.bio.perturbhd import (
    PerturbHDCandidateIndex,
    PerturbHDEvaluatorBuildManifest,
    PerturbHDTaskContract,
    build_evaluator_image,
    file_digest,
    load_contract,
)
from alphaapollo.data_preprocess.bio.perturbhd.reconstruct import write_json_atomic

FIXTURES = Path(__file__).with_name("fixtures")


def test_unavailable_container_runtime_emits_inconclusive_image_report(tmp_path: Path) -> None:
    unit_root = _unit_root(tmp_path)

    report = build_evaluator_image(
        unit_root,
        base_image=f"localhost/alphaapollo-base@sha256:{'a' * 64}",
        base_image_license_id="PSF-2.0",
        image_name="localhost/perturbhd-evaluator:test",
        output_root=tmp_path / "output",
        podman=str(tmp_path / "missing-podman"),
    )

    assert report.status == "inconclusive"
    assert report.reason_code == "runtime_unavailable"
    generation = tmp_path / "output" / "evaluator-image"
    assert not (generation / "evaluator_binding.json").exists()
    assert (generation / "evaluator_image_report.json").is_file()
    assert not tuple((tmp_path / "output").glob(".perturbhd-image-*"))

    payload = report.model_dump(mode="json")
    payload["base_image_digest"] = f"sha256:{'b' * 64}"
    with pytest.raises(ValueError, match="base evaluator image digest"):
        type(report).model_validate(payload)


def test_protected_context_cleanup_failure_blocks_report_publication(tmp_path: Path) -> None:
    unit_root = _unit_root(tmp_path)

    with (
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.evaluator_image._remove_protected_context",
            side_effect=RuntimeError("cleanup failed"),
        ),
        pytest.raises(RuntimeError, match="cleanup failed"),
    ):
        build_evaluator_image(
            unit_root,
            base_image=f"localhost/alphaapollo-base@sha256:{'a' * 64}",
            base_image_license_id="PSF-2.0",
            image_name="localhost/perturbhd-evaluator:test",
            output_root=tmp_path / "output",
            podman=str(tmp_path / "missing-podman"),
        )

    assert not (tmp_path / "output" / "evaluator-image").exists()
    for path in (tmp_path / "output").glob(".perturbhd-image-*"):
        shutil.rmtree(path)


def test_evaluator_image_requires_digest_pinned_base(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="base evaluator image"):
        build_evaluator_image(
            tmp_path,
            base_image="localhost/mutable:latest",
            base_image_license_id="PSF-2.0",
            image_name="localhost/perturbhd-evaluator:test",
            output_root=tmp_path / "output",
        )


def _unit_root(tmp_path: Path) -> Path:
    pd = pytest.importorskip("pandas")
    root = tmp_path / "unit"
    public = root / "public"
    private = root / "private"
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    shutil.copy(FIXTURES / "task_contract_v1.json", public / "task_contract.json")
    shutil.copy(FIXTURES / "candidate_index_v1.json", public / "candidate_index.json")
    contract = load_contract(public / "task_contract.json", PerturbHDTaskContract)
    index = load_contract(public / "candidate_index.json", PerturbHDCandidateIndex)
    labels = pd.DataFrame(
        [{"pert": row.pert, "pheno": row.pheno, "hit": row.position % 2 == 0} for row in index.rows]
    )
    labels.to_parquet(private / "labels.parquet", index=False)
    pd.DataFrame(
        [
            {"pert": row.pert, "pheno": row.pheno, "mean": 0.0, "mean_diff": 0.0}
            for row in index.rows
        ]
    ).to_parquet(private / "effects.parquet", index=False)
    manifest = PerturbHDEvaluatorBuildManifest(
        unit_id=contract.unit_id,
        task_contract_digest=contract.digest,
        candidate_index_digest=index.digest,
        split_manifest_digest=contract.split_manifest_digest,
        source_registry_digest=contract.source_registry_digest,
        evaluator_contract_digest=contract.evaluator_contract_digest,
        effects_digest=file_digest(private / "effects.parquet"),
        labels_digest=file_digest(private / "labels.parquet"),
        row_count=len(index.rows),
    )
    write_json_atomic(private / "evaluator_build_manifest.json", manifest)
    return root
