from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import pytest
from alphacore.environments.bio.state_model import (
    StateModelBinding,
    StateModelSpec,
    StateRuntimeBinding,
)
from alphadiana.data_preprocess.bio.perturbhd import PerturbHDFreezeUnit, PerturbHDTask
from alphadiana.data_preprocess.bio.state_mapping import (
    StatePublicMapping,
    StatePublicSource,
    StateSplitMembership,
)
from alphadiana.data_preprocess.bio.task_package import TaskPackage
from alphadiana.scorer.bio.models import CandidateKey
from pydantic import ValidationError

import alphaapollo.domains.bio.runtime.state_eligibility as eligibility_module
from alphaapollo.domains.bio.runtime.state_eligibility import (
    EXPECTED_MODEL_IDS,
    ResolvedStateModelSpec,
    StateEligibilityEvidence,
    StateEligibilityModelReview,
    StateEligibilityReport,
    StateEligibilityReviewInventory,
    StateLicenseReview,
    assess_state_eligibility,
    build_state_eligibility_report,
    load_reviewed_state_models,
    load_state_eligibility_report,
    write_state_eligibility_report,
)
from scripts import run_state_eligibility

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
SHA_A = f"sha256:{HEX_A}"
SHA_B = f"sha256:{HEX_B}"

_DATASET_BY_CONTEXT = {
    "k562": "replogle_k562_essential_full",
    "rpe1": "replogle_rpe1_essential_full",
    "hepg2": "nadig_hepg2_essential_full",
    "jurkat": "nadig_jurkat_essential_full",
}


def _axis_digest(values: tuple[str, ...]) -> str:
    payload = json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _resolved_model(
    model_id: str = "state-fewshot-k562",
    *,
    perturbation_axis: tuple[str, ...] = ("P1", "P2"),
    train: tuple[str, ...] = (),
    validation: tuple[str, ...] = (),
    test: tuple[str, ...] = ("P1", "P2"),
    license_disposition: str = "non-commercial-research-only",
    phenotype_projection_digest: str | None = SHA_A,
) -> ResolvedStateModelSpec:
    mode = "zero-shot" if "zeroshot" in model_id else "fewshot"
    context = model_id.rsplit("-", 1)[1]
    membership = StateSplitMembership(
        train=train,
        validation=validation,
        test=test,
    )
    mapping = StatePublicMapping(
        schema_version=1,
        model_id=model_id,
        mode=mode,
        cell_context=context,
        input_type="X_hvg",
        source=StatePublicSource(
            repository="example/state-data",
            revision="revision",
            immutable_url="https://example.invalid/state-data",
            files={"source.h5ad": HEX_A},
        ),
        perturbation_axis=perturbation_axis,
        gene_axis=("G1", "G2"),
        split_membership={
            "k562": membership,
            "rpe1": membership,
            "hepg2": membership,
            "jurkat": membership,
        },
    )
    spec = StateModelSpec(
        id=model_id,
        state_revision="d" * 40,
        arc_state_version="0.11.1",
        mode=mode,
        cell_context=context,
        checkpoint_sha256=HEX_A,
        configuration_digest=HEX_B,
        public_mapping_digest=mapping.digest,
        seed=42,
        perturbation_axis_digest=_axis_digest(perturbation_axis),
        gene_axis_digest=_axis_digest(("G1", "G2")),
        license_disposition=license_disposition,
    )
    binding = StateModelBinding(
        schema_version=1,
        model_spec=spec,
        runtime_binding=StateRuntimeBinding(
            model_spec_digest=spec.digest,
            image_reference=f"example/state@sha256:{HEX_C}",
            tool_contract_version="1",
            gpu_count=1,
        ),
    )
    license_review = None
    if license_disposition == "non-commercial-research-only":
        passed = StateEligibilityEvidence(
            status="passed",
            reason="reviewed for non-commercial research evaluation",
            evidence=("review:fixture",),
        )
        license_review = StateLicenseReview(
            code=passed,
            model_weights=passed,
            input_data=passed,
            output=passed,
        )
    return ResolvedStateModelSpec(
        binding=binding,
        public_mapping=mapping,
        phenotype_projection_digest=phenotype_projection_digest,
        license_review=license_review,
    )


def _task(
    context: str = "k562",
    *,
    seed: int = 1,
    perturbations: tuple[str, ...] = ("P1", "P2"),
    phenotypes: tuple[str, ...] = ("H1", "H2"),
    frozen_phenotypes: tuple[str, ...] | None = None,
    freeze_digest: str = SHA_A,
    source_digest: str = SHA_B,
) -> PerturbHDTask:
    dataset = _DATASET_BY_CONTEXT[context]
    unit_id = f"{dataset}-seed{seed}"
    index = tuple(
        CandidateKey(perturbation, phenotype)
        for perturbation in perturbations
        for phenotype in phenotypes
    )
    package = TaskPackage(
        task_id=unit_id,
        upstream_revision="e" * 40,
        split=f"simulation-seed-{seed}",
        evaluation_index=index,
        evaluator_contract_digest=SHA_A,
        datasets=(dataset,),
    )
    frozen = PerturbHDFreezeUnit.model_construct(
        unit_id=unit_id,
        phenotype_ids=phenotypes if frozen_phenotypes is None else frozen_phenotypes,
        candidate_index_rows=len(index),
        candidate_index_digest=SHA_B,
    )
    return PerturbHDTask(
        unit_id=unit_id,
        package=package,
        row_tokens=tuple(str(position) for position in range(len(index))),
        freeze_unit=frozen,
        freeze_manifest_digest=freeze_digest,
        source_registry_digest=source_digest,
    )


def _models() -> tuple[ResolvedStateModelSpec, ...]:
    return tuple(_resolved_model(model_id) for model_id in EXPECTED_MODEL_IDS)


def _tasks() -> tuple[PerturbHDTask, ...]:
    return tuple(
        _task(context, seed=seed)
        for context in ("k562", "rpe1", "hepg2", "jurkat")
        for seed in (1, 2, 3)
    )


def test_assessment_marks_complete_same_context_evidence_eligible() -> None:
    row = assess_state_eligibility(_resolved_model(), _task())

    assert row.status == "eligible"
    assert row.coverage.status == "passed"
    assert row.split_overlap.test_members == ("P1", "P2")
    assert row.context.status == "passed"
    assert row.licenses.status == "passed"


def test_missing_vocabulary_is_ineligible_without_filtering() -> None:
    row = assess_state_eligibility(
        _resolved_model(perturbation_axis=("P1",), test=("P1",)),
        _task(perturbations=("P1", "MISSING")),
    )

    assert row.status == "ineligible"
    assert row.coverage.missing_perturbations == ("MISSING",)
    assert row.coverage.required_perturbations == ("P1", "MISSING")


@pytest.mark.parametrize(
    ("train", "validation"),
    [(("P1",), ()), ((), ("P1",))],
)
def test_training_or_validation_overlap_is_ineligible(
    train: tuple[str, ...],
    validation: tuple[str, ...],
) -> None:
    remaining = ("P2",)
    row = assess_state_eligibility(
        _resolved_model(train=train, validation=validation, test=remaining),
        _task(),
    )

    assert row.status == "ineligible"
    assert row.split_overlap.status == "failed"


def test_unclassified_split_or_license_evidence_is_unresolved() -> None:
    split_row = assess_state_eligibility(
        _resolved_model(test=("P1",)),
        _task(),
    )
    license_row = assess_state_eligibility(
        _resolved_model(license_disposition="unknown"),
        _task(),
    )

    assert split_row.status == "unresolved"
    assert split_row.split_overlap.unclassified == ("P2",)
    assert license_row.status == "unresolved"
    assert license_row.licenses.status == "unresolved"
    assert license_row.licenses.code == "unresolved"


def test_license_components_keep_independent_status() -> None:
    passed = StateEligibilityEvidence(
        status="passed", reason="reviewed", evidence=("review:passed",)
    )
    unresolved = StateEligibilityEvidence(
        status="unresolved", reason="output terms missing", evidence=("review:output",)
    )
    model = _resolved_model()
    model = ResolvedStateModelSpec(
        binding=model.binding,
        public_mapping=model.public_mapping,
        phenotype_projection_digest=model.phenotype_projection_digest,
        license_review=StateLicenseReview(
            code=passed,
            model_weights=passed,
            input_data=passed,
            output=unresolved,
        ),
    )

    row = assess_state_eligibility(model, _task())

    assert row.licenses.code == "passed"
    assert row.licenses.output == "unresolved"
    assert row.licenses.status == "unresolved"


def test_missing_phenotype_projection_evidence_is_unresolved() -> None:
    row = assess_state_eligibility(
        _resolved_model(phenotype_projection_digest=None),
        _task(),
    )

    assert row.status == "unresolved"
    assert row.axes.status == "unresolved"
    assert "projection" in row.axes.reason


def test_invalid_phenotype_projection_digest_is_rejected() -> None:
    with pytest.raises(ValueError, match="phenotype projection digest"):
        _resolved_model(phenotype_projection_digest="sha256:not-a-digest")


def test_resolved_model_rejects_mapping_digest_drift() -> None:
    model = _resolved_model()
    changed_mapping = model.public_mapping.model_copy(update={"gene_axis": ("OTHER",)})

    with pytest.raises(ValueError, match="public mapping digest"):
        ResolvedStateModelSpec(
            binding=model.binding,
            public_mapping=changed_mapping,
            phenotype_projection_digest=SHA_A,
        )


def test_context_or_axis_mismatch_is_ineligible() -> None:
    context_row = assess_state_eligibility(_resolved_model(), _task("rpe1"))
    axis_row = assess_state_eligibility(
        _resolved_model(),
        _task(frozen_phenotypes=("H2", "H1")),
    )

    assert context_row.status == "ineligible"
    assert context_row.context.status == "failed"
    assert axis_row.status == "ineligible"
    assert axis_row.axes.status == "failed"


def test_candidate_order_is_preserved_and_input_is_not_mutated() -> None:
    task = _task(perturbations=("P2", "P1"))
    original_index = task.package.evaluation_index
    original_tokens = task.row_tokens

    row = assess_state_eligibility(_resolved_model(), task)

    assert row.coverage.required_perturbations == ("P2", "P1")
    assert task.package.evaluation_index == original_index
    assert task.row_tokens == original_tokens


def test_full_report_is_exact_deterministic_eight_by_twelve_matrix(tmp_path: Path) -> None:
    report = build_state_eligibility_report(_models(), _tasks())

    assert len(report.rows) == 96
    assert report.summary.eligible == 24
    assert report.summary.ineligible == 72
    assert report.summary.unresolved == 0
    assert tuple((row.model_id, row.unit_id) for row in report.rows) == tuple(
        (model_id, task.unit_id) for model_id in EXPECTED_MODEL_IDS for task in _tasks()
    )

    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    write_state_eligibility_report(report, first_path)
    write_state_eligibility_report(report, second_path)

    assert first_path.read_bytes() == second_path.read_bytes()
    assert load_state_eligibility_report(first_path) == report
    assert load_state_eligibility_report(first_path).digest == report.digest


def test_report_write_cleans_temporary_file_when_fsync_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = build_state_eligibility_report(_models(), _tasks())
    destination = tmp_path / "report.json"
    destination.write_text("previous report", encoding="utf-8")

    def fail_fsync(_descriptor: int) -> None:
        raise OSError("report sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(eligibility_module.os, "fsync", fail_fsync)
        with pytest.raises(OSError, match="report sync failed"):
            write_state_eligibility_report(report, destination)

    assert destination.read_text(encoding="utf-8") == "previous report"
    assert list(tmp_path.iterdir()) == [destination]

    write_state_eligibility_report(report, destination)
    assert load_state_eligibility_report(destination) == report


def test_partial_or_tampered_matrix_cannot_validate_as_formal() -> None:
    with pytest.raises(ValueError, match="twelve unique"):
        build_state_eligibility_report(_models(), _tasks()[:-1])

    report = build_state_eligibility_report(_models(), _tasks())
    payload = report.model_dump(mode="json")
    payload["rows"] = payload["rows"][:-1]
    with pytest.raises(ValidationError):
        StateEligibilityReport.model_validate_json(json.dumps(payload))

    payload = report.model_dump(mode="json")
    payload["summary"]["eligible"] += 1
    with pytest.raises(ValidationError, match="summary"):
        StateEligibilityReport.model_validate_json(json.dumps(payload))


def test_report_loader_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    report = build_state_eligibility_report(_models(), _tasks())
    payload = report.model_dump_json(indent=2)
    duplicated = payload.replace(
        '  "schema_version": 1,',
        '  "schema_version": 1,\n  "schema_version": 1,',
        1,
    )
    path = tmp_path / "duplicate.json"
    path.write_text(duplicated, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate key"):
        load_state_eligibility_report(path)


def test_report_loader_rejects_symlink(tmp_path: Path) -> None:
    report = build_state_eligibility_report(_models(), _tasks())
    target = tmp_path / "target.json"
    link = tmp_path / "report.json"
    write_state_eligibility_report(report, target)
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable on this platform")

    with pytest.raises(FileNotFoundError, match="symlink"):
        load_state_eligibility_report(link)


def test_tasks_must_share_one_ready_freeze_identity() -> None:
    tasks = list(_tasks())
    tasks[-1] = _task("jurkat", seed=3, freeze_digest=f"sha256:{'f' * 64}")

    with pytest.raises(ValueError, match="one verified freeze"):
        build_state_eligibility_report(_models(), tuple(tasks))


def test_tasks_must_keep_the_canonical_twelve_unit_order() -> None:
    tasks = list(_tasks())
    tasks[0], tasks[1] = tasks[1], tasks[0]

    with pytest.raises(ValueError, match="canonical twelve-unit order"):
        build_state_eligibility_report(_models(), tuple(tasks))


def test_real_reviewed_inventory_resolves_all_eight_models() -> None:
    repository_root = Path(__file__).resolve().parents[5]
    models = load_reviewed_state_models(
        repository_root / "alphaapollo/configs/domains/bio/state/models"
    )

    assert tuple(model.model_spec.id for model in models) == EXPECTED_MODEL_IDS
    assert all(model.public_mapping.perturbation_axis for model in models)
    assert all(model.public_mapping.gene_axis for model in models)
    assert all(model.phenotype_projection_digest is None for model in models)
    assert all(model.license_review is None for model in models)


def test_review_inventory_populates_projection_and_independent_licenses(
    tmp_path: Path,
) -> None:
    repository_root = Path(__file__).resolve().parents[5]
    bindings_root = repository_root / "alphaapollo/configs/domains/bio/state/models"
    models = load_reviewed_state_models(bindings_root)
    passed = StateEligibilityEvidence(
        status="passed", reason="reviewed", evidence=("review:fixture",)
    )
    inventory = StateEligibilityReviewInventory(
        schema_version=1,
        models=tuple(
            StateEligibilityModelReview(
                model_id=model.model_spec.id,
                model_spec_digest=model.binding.model_spec_digest,
                phenotype_projection_digest=SHA_A,
                licenses=StateLicenseReview(
                    code=passed,
                    model_weights=passed,
                    input_data=passed,
                    output=passed,
                ),
            )
            for model in models
        ),
    )
    path = tmp_path / "reviews.json"
    path.write_text(inventory.model_dump_json(), encoding="utf-8")

    reviewed = load_reviewed_state_models(bindings_root, review_inventory_path=path)

    assert all(model.phenotype_projection_digest == SHA_A for model in reviewed)
    assert all(model.license_review is not None for model in reviewed)


def test_incomplete_inventory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reviewed eight models"):
        load_reviewed_state_models(tmp_path)


def test_state_consumer_does_not_import_protected_or_low_level_freeze_apis() -> None:
    source = inspect.getsource(eligibility_module)
    for forbidden in (
        "load_ready_freeze",
        "resolve_ready_task_handoff",
        "load_contract",
        "protected_field",
        "mean_effect",
        "hit_threshold",
    ):
        assert forbidden not in source


def test_cli_refuses_non_ready_or_missing_freeze_without_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "perturbhd.yaml"
    config.write_text("type: perturbhd\nfreeze_root: missing-freeze\n", encoding="utf-8")
    output = tmp_path / "output"

    exit_code = run_state_eligibility.main(
        ["--dataset-config", str(config), "--output-dir", str(output)]
    )

    assert exit_code == 2
    assert "generation refused" in capsys.readouterr().err
    assert not (output / "state-eligibility-report.json").exists()


def test_cli_writes_complete_report_after_high_level_loaders_succeed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        run_state_eligibility,
        "load_perturbhd_dataset_config",
        lambda _path: object(),
    )
    monkeypatch.setattr(run_state_eligibility, "load_perturbhd_tasks", lambda _config: _tasks())
    monkeypatch.setattr(
        run_state_eligibility,
        "load_reviewed_state_models",
        lambda _root, mapping_root=None: _models(),
    )
    output = tmp_path / "output"

    exit_code = run_state_eligibility.main(
        ["--dataset-config", str(tmp_path / "dataset.yaml"), "--output-dir", str(output)]
    )

    assert exit_code == 0
    report_path = output / "state-eligibility-report.json"
    report = load_state_eligibility_report(report_path)
    assert len(report.rows) == 96
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["report"] == str(report_path)
    assert emitted["report_digest"] == report.digest
