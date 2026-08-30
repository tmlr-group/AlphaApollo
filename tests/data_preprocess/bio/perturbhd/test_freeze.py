from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from alphaapollo.data_preprocess.bio.perturbhd import (
    DATASET_IDS,
    FREEZE_SOURCE_IDS,
    GATE_B_SOURCE_IDS,
    PerturbHDFreezeDecision,
    PerturbHDFreezeManifest,
    PerturbHDFreezeUnit,
    PerturbHDScaleUnit,
    PerturbHDSourceVerificationReport,
    SourceVerificationEntry,
    freeze_perturbhd,
    load_ready_freeze,
    load_source_registry,
    unit_id,
)
from alphaapollo.data_preprocess.bio.perturbhd.evaluator_image import canonical_metrics_digest


def test_missing_external_evidence_emits_inconclusive_decision_only(tmp_path: Path) -> None:
    stale = tmp_path / "output" / "freeze" / "reports"
    stale.mkdir(parents=True)
    (stale / "freeze-manifest.json").write_text("stale", encoding="utf-8")

    decision = freeze_perturbhd(
        conformance_report=tmp_path / "missing-gate-a.json",
        split_build=tmp_path / "missing-splits",
        reconstruction_report=tmp_path / "missing-gate-b.json",
        scale_report=tmp_path / "missing-scale.json",
        units_root=tmp_path / "missing-units",
        output_root=tmp_path / "output",
    )

    assert decision.status == "Inconclusive"
    assert decision.freeze_manifest_digest is None
    reports = tmp_path / "output" / "freeze" / "reports"
    assert (reports / "freeze-decision.json").is_file()
    assert not (reports / "freeze-manifest.json").exists()
    with pytest.raises(ValueError, match="not Ready"):
        load_ready_freeze(
            reports / "freeze-decision.json",
            reports / "freeze-manifest.json",
        )


def test_malformed_gate_evidence_emits_not_ready_decision(tmp_path: Path) -> None:
    malformed = tmp_path / "gate-a.json"
    malformed.write_text("{}\n", encoding="utf-8")

    decision = freeze_perturbhd(
        conformance_report=malformed,
        split_build=tmp_path / "missing-splits",
        reconstruction_report=tmp_path / "missing-gate-b.json",
        scale_report=tmp_path / "missing-scale.json",
        units_root=tmp_path / "missing-units",
        output_root=tmp_path / "output",
    )

    assert decision.status == "Not ready"
    assert "gate_a_invalid" in decision.reason_codes
    assert decision.freeze_manifest_digest is None


def test_inconclusive_scale_source_evidence_does_not_become_not_ready(
    tmp_path: Path,
) -> None:
    registry = load_source_registry()
    source = SimpleNamespace(
        status="inconclusive",
        digest=_digest("source"),
        source_registry_digest=registry.digest,
    )
    reports = {
        "gate_a": SimpleNamespace(
            status="passed",
            digest=_digest("gate-a"),
            metric_implementation_digest=canonical_metrics_digest(),
        ),
        "split_build": SimpleNamespace(
            status="inconclusive",
            digest=_digest("splits"),
            source_registry_digest=registry.digest,
            source_verification_report_digest=None,
        ),
        "gate_b": SimpleNamespace(
            status="inconclusive",
            digest=_digest("gate-b"),
            source_registry_digest=registry.digest,
            source_verification_report_digest=source.digest,
            conformance_report_digest=_digest("gate-a"),
            split_build_report_digest=_digest("splits"),
        ),
        "scale": SimpleNamespace(
            status="inconclusive",
            digest=_digest("scale"),
            source_registry_digest=registry.digest,
            source_verification_report_digest=source.digest,
            conformance_report_digest=_digest("gate-a"),
            split_build_report_digest=_digest("splits"),
        ),
        "scale_source_verification": source,
        "gate_b_source_verification": source,
    }

    def load_evidence(_path, _model, name, _failures, missing):
        if name == "split_source_verification":
            missing.add("split_source_verification_missing")
            return None
        return reports[name]

    with (
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.freeze.load_source_registry",
            return_value=registry,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.freeze._load_evidence",
            side_effect=load_evidence,
        ),
    ):
        decision = freeze_perturbhd(
            conformance_report=tmp_path / "gate-a.json",
            split_build=tmp_path / "splits",
            reconstruction_report=tmp_path / "gate-b.json",
            scale_report=tmp_path / "scale.json",
            units_root=tmp_path / "units",
            output_root=tmp_path / "output",
        )

    assert decision.status == "Inconclusive"
    assert decision.freeze_manifest_digest is None


def test_ready_path_publishes_exact_twelve_unit_handoff(tmp_path: Path) -> None:
    registry = _reviewed_registry()
    phenotypes = tuple(f"HALLMARK_{index:02d}" for index in range(50))
    units = [
        PerturbHDFreezeUnit(
            unit_id=unit_id(dataset, seed),
            phenotype_ids=phenotypes,
            task_contract_digest=_digest(f"task-{dataset}-{seed}"),
            candidate_index_digest=_digest(f"index-{dataset}-{seed}"),
            split_manifest_digest=_digest(f"split-{dataset}-{seed}"),
            evaluator_build_manifest_digest=_digest(f"build-{dataset}-{seed}"),
            evaluator_binding_digest=_digest(f"binding-{dataset}-{seed}"),
            evaluator_image_report_digest=_digest(f"image-{dataset}-{seed}"),
        )
        for dataset in DATASET_IDS
        for seed in (1, 2, 3)
    ]
    representative = next(
        unit for unit in units if unit.unit_id == "nadig_hepg2_essential_full-seed1"
    )
    scale_digest = _digest("scale")
    scale_source = PerturbHDSourceVerificationReport(
        scope="gate-b",
        status="passed",
        source_registry_digest=registry.digest,
        entries=tuple(_source_evidence(registry, source_id) for source_id in GATE_B_SOURCE_IDS),
    )
    scale_source_digest = scale_source.digest
    split_source_digest = scale_source_digest
    gate_b_source = PerturbHDSourceVerificationReport(
        scope="representative",
        status="passed",
        source_registry_digest=registry.digest,
        entries=tuple(
            _source_evidence(registry, source_id)
            for source_id in ("perturb-hd-repository", "nadig-hepg2", "msigdb-h-all-2026-1-hs")
        ),
    )
    gate_b_source_digest = gate_b_source.digest
    scale_units = [
        PerturbHDScaleUnit(
            unit_id=unit.unit_id,
            reconstruction_report_digest=_digest(f"reconstruction-{unit.unit_id}"),
            task_contract_digest=unit.task_contract_digest,
            candidate_index_digest=unit.candidate_index_digest,
            evaluator_build_manifest_digest=unit.evaluator_build_manifest_digest,
        )
        for unit in units
    ]
    reports = (
        SimpleNamespace(
            status="passed",
            digest=f"sha256:{'a' * 64}",
            metric_implementation_digest=canonical_metrics_digest(),
        ),
        SimpleNamespace(
            status="passed",
            digest=f"sha256:{'b' * 64}",
            source_registry_digest=registry.digest,
            source_verification_report_digest=split_source_digest,
        ),
        SimpleNamespace(
            status="passed",
            digest=scale_digest,
            source_registry_digest=registry.digest,
            conformance_report_digest=f"sha256:{'a' * 64}",
            split_build_report_digest=f"sha256:{'b' * 64}",
            source_verification_report_digest=scale_source_digest,
            units=scale_units,
        ),
        SimpleNamespace(
            status="passed",
            digest=f"sha256:{'c' * 64}",
            source_registry_digest=registry.digest,
            source_verification_report_digest=gate_b_source_digest,
            conformance_report_digest=f"sha256:{'a' * 64}",
            split_build_report_digest=f"sha256:{'b' * 64}",
            task_contract_digest=representative.task_contract_digest,
            candidate_index_digest=representative.candidate_index_digest,
            evaluator_build_manifest_digest=representative.evaluator_build_manifest_digest,
        ),
    )

    def load_evidence(_path, _model, name, _failures, _missing):
        if name == "gate_a":
            return reports[0]
        if name == "split_build":
            return reports[1]
        if name == "gate_b":
            return reports[3]
        if name == "scale":
            return reports[2]
        if name == "scale_source_verification":
            return scale_source
        if name == "split_source_verification":
            return scale_source
        if name == "gate_b_source_verification":
            return gate_b_source
        raise AssertionError(name)

    with (
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.freeze.load_source_registry",
            return_value=registry,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.freeze._load_evidence",
            side_effect=load_evidence,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.freeze._load_freeze_unit",
            side_effect=units,
        ),
        patch(
            "alphaapollo.data_preprocess.bio.perturbhd.freeze.load_contract",
            side_effect=[
                SimpleNamespace(
                    status="passed",
                    digest=scaled.reconstruction_report_digest,
                    unit_id=scaled.unit_id,
                    source_registry_digest=registry.digest,
                    source_verification_report_digest=scale_source_digest,
                    conformance_report_digest=f"sha256:{'a' * 64}",
                    split_build_report_digest=f"sha256:{'b' * 64}",
                    task_contract_digest=scaled.task_contract_digest,
                    candidate_index_digest=scaled.candidate_index_digest,
                    evaluator_build_manifest_digest=scaled.evaluator_build_manifest_digest,
                )
                for scaled in scale_units
            ],
        ),
    ):
        decision = freeze_perturbhd(
            conformance_report=tmp_path / "gate-a.json",
            split_build=tmp_path / "splits",
            reconstruction_report=tmp_path / "gate-b.json",
            scale_report=tmp_path / "scale.json",
            units_root=tmp_path / "units",
            output_root=tmp_path / "output",
        )

    assert decision.status == "Ready"
    reports_root = tmp_path / "output" / "freeze" / "reports"
    manifest = load_ready_freeze(
        reports_root / "freeze-decision.json",
        reports_root / "freeze-manifest.json",
    )
    assert isinstance(manifest, PerturbHDFreezeManifest)
    assert len(manifest.units) == 12
    assert tuple(unit.unit_id for unit in manifest.units) == tuple(
        unit_id(dataset, seed) for dataset in DATASET_IDS for seed in (1, 2, 3)
    )
    assert tuple(source.source_id for source in manifest.sources) == tuple(
        source.source_id for source in registry.entries
    )

    decision_path = reports_root / "freeze-decision.json"
    decision_payload = json.loads(decision_path.read_text())
    decision_payload["source_registry_digest"] = f"sha256:{'f' * 64}"
    decision_path.write_text(json.dumps(decision_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="evidence disagree"):
        load_ready_freeze(decision_path, reports_root / "freeze-manifest.json")


def test_decision_contract_forbids_manifest_on_non_ready_status() -> None:
    with pytest.raises(ValueError, match="non-Ready"):
        PerturbHDFreezeDecision(
            status="Inconclusive",
            source_registry_digest=f"sha256:{'a' * 64}",
            accepted_unit_count=0,
            freeze_manifest_digest=f"sha256:{'b' * 64}",
            reason_codes=("missing",),
            next_owner="@owner",
        )


def _reviewed_registry():
    registry = load_source_registry()
    payload = registry.model_dump(mode="json")
    for entry in payload["entries"]:
        if entry["source_id"] not in FREEZE_SOURCE_IDS:
            continue
        entry["identity_status"] = "verified"
        entry["license_status"] = "known"
        entry["license_id"] = entry["license_id"] or "test-license"
        if entry["filename"] is not None:
            entry["expected_size"] = entry["expected_size"] or 1
            entry["sha256"] = _digest(entry["source_id"])
    payload["entries"] = tuple(payload["entries"])
    return type(registry).model_validate(payload)


def _digest(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode()).hexdigest()}"


def _source_evidence(registry, source_id: str) -> SourceVerificationEntry:
    source = next(item for item in registry.entries if item.source_id == source_id)
    return SourceVerificationEntry(
        source_id=source_id,
        status="verified",
        observed_size=source.expected_size,
        observed_sha256=source.sha256,
        observed_revision=source.revision,
        license_id=source.license_id,
    )
