"""Decide whether reviewed STATE models may serve frozen PerturbHD tasks.

This trusted, offline coordinator consumes only public PerturbHD task objects
and the reviewed STATE bindings/public mappings. It never runs
inference, changes a candidate index, or opens protected PerturbHD outcomes.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from alphacore.environments.bio.state_model import (
    StateModelBinding,
    StateModelSpec,
    load_state_model_binding,
)
from alphadiana.data_preprocess.bio.perturbhd import CELL_LINES, DATASET_IDS, PerturbHDTask
from alphadiana.data_preprocess.bio.state_mapping import (
    StatePublicMapping,
    load_state_public_mapping,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1
ELIGIBILITY_USE_CASE = "non-commercial-research-evaluation"
EXPECTED_MODEL_IDS = (
    "state-fewshot-k562",
    "state-fewshot-rpe1",
    "state-fewshot-hepg2",
    "state-fewshot-jurkat",
    "state-zeroshot-k562",
    "state-zeroshot-rpe1",
    "state-zeroshot-hepg2",
    "state-zeroshot-jurkat",
)
EXPECTED_UNIT_IDS = tuple(
    f"{dataset_id}-seed{seed}" for dataset_id in DATASET_IDS for seed in (1, 2, 3)
)

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
_MAX_REPORT_BYTES = 64 * 1024 * 1024
_MAX_REVIEW_BYTES = 1024 * 1024

HexDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
PrefixedDigest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
NonEmpty = Annotated[str, Field(pattern=r"^\S(?:.*\S)?$")]
CheckStatus = Literal["passed", "failed", "unresolved"]
EligibilityStatus = Literal["eligible", "ineligible", "unresolved"]


def _canonical_digest(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _ordered_digest(values: tuple[str, ...]) -> str:
    payload = json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


class StateEligibilityEvidence(BaseModel):
    """One fail-closed eligibility check and its immutable evidence."""

    model_config = _STRICT

    status: CheckStatus
    reason: NonEmpty
    evidence: tuple[NonEmpty, ...] = Field(min_length=1)


class StateCoverageAssessment(BaseModel):
    model_config = _STRICT

    status: CheckStatus
    required_perturbations: tuple[NonEmpty, ...] = Field(min_length=1)
    missing_perturbations: tuple[NonEmpty, ...] = ()
    model_perturbation_axis_digest: HexDigest
    evidence: tuple[NonEmpty, ...] = Field(min_length=1)
    reason: NonEmpty

    @model_validator(mode="after")
    def status_matches_missing_values(self) -> StateCoverageAssessment:
        expected = "failed" if self.missing_perturbations else "passed"
        if self.status != expected:
            raise ValueError("coverage status does not match missing perturbations")
        if len(self.required_perturbations) != len(set(self.required_perturbations)):
            raise ValueError("required perturbations must be unique and ordered")
        if len(self.missing_perturbations) != len(set(self.missing_perturbations)):
            raise ValueError("missing perturbations must be unique")
        return self


class StateSplitAssessment(BaseModel):
    model_config = _STRICT

    status: CheckStatus
    train_overlap: tuple[NonEmpty, ...] = ()
    validation_overlap: tuple[NonEmpty, ...] = ()
    test_members: tuple[NonEmpty, ...] = ()
    unclassified: tuple[NonEmpty, ...] = ()
    evidence: tuple[NonEmpty, ...] = Field(min_length=1)
    reason: NonEmpty

    @model_validator(mode="after")
    def status_matches_membership(self) -> StateSplitAssessment:
        if self.train_overlap or self.validation_overlap:
            expected = "failed"
        elif self.unclassified:
            expected = "unresolved"
        else:
            expected = "passed"
        if self.status != expected:
            raise ValueError("split status does not match overlap evidence")
        return self


class StateAxisAssessment(BaseModel):
    model_config = _STRICT

    status: CheckStatus
    gene_axis_digest: HexDigest
    phenotype_axis_digest: PrefixedDigest
    phenotype_ids: tuple[NonEmpty, ...] = Field(min_length=1)
    evidence: tuple[NonEmpty, ...] = Field(min_length=1)
    reason: NonEmpty


class StateLicenseAssessment(BaseModel):
    model_config = _STRICT

    status: CheckStatus
    use_case: Literal["non-commercial-research-evaluation"] = ELIGIBILITY_USE_CASE
    code: CheckStatus
    model_weights: CheckStatus
    input_data: CheckStatus
    output: CheckStatus
    evidence: tuple[NonEmpty, ...] = Field(min_length=1)
    reason: NonEmpty

    @model_validator(mode="after")
    def aggregate_status_matches_components(self) -> StateLicenseAssessment:
        components = (self.code, self.model_weights, self.input_data, self.output)
        if "failed" in components:
            expected = "failed"
        elif "unresolved" in components:
            expected = "unresolved"
        else:
            expected = "passed"
        if self.status != expected:
            raise ValueError("license status does not match component dispositions")
        return self


class StateLicenseReview(BaseModel):
    """Independent legal review for each artifact class."""

    model_config = _STRICT

    code: StateEligibilityEvidence
    model_weights: StateEligibilityEvidence
    input_data: StateEligibilityEvidence
    output: StateEligibilityEvidence


class StateEligibilityModelReview(BaseModel):
    """Content-bound projection and license evidence for one model."""

    model_config = _STRICT

    model_id: NonEmpty
    model_spec_digest: HexDigest
    phenotype_projection_digest: PrefixedDigest | None = None
    licenses: StateLicenseReview


class StateEligibilityReviewInventory(BaseModel):
    model_config = _STRICT

    schema_version: Literal[1]
    models: tuple[StateEligibilityModelReview, ...] = Field(min_length=8, max_length=8)

    @model_validator(mode="after")
    def reviewed_models_are_complete(self) -> StateEligibilityReviewInventory:
        if tuple(review.model_id for review in self.models) != EXPECTED_MODEL_IDS:
            raise ValueError("eligibility review requires the canonical eight-model order")
        return self


class StateEligibilityRow(BaseModel):
    """One reviewed model x one frozen PerturbHD unit decision."""

    model_config = _STRICT

    model_id: NonEmpty
    model_spec_digest: HexDigest
    public_mapping_digest: HexDigest
    unit_id: NonEmpty
    task_package_digest: PrefixedDigest
    candidate_index_digest: PrefixedDigest
    status: EligibilityStatus
    coverage: StateCoverageAssessment
    split_overlap: StateSplitAssessment
    context: StateEligibilityEvidence
    input_contract: StateEligibilityEvidence
    axes: StateAxisAssessment
    licenses: StateLicenseAssessment
    reason: NonEmpty

    @model_validator(mode="after")
    def disposition_matches_checks(self) -> StateEligibilityRow:
        checks = (
            self.coverage.status,
            self.split_overlap.status,
            self.context.status,
            self.input_contract.status,
            self.axes.status,
            self.licenses.status,
        )
        if "failed" in checks:
            expected = "ineligible"
        elif "unresolved" in checks:
            expected = "unresolved"
        else:
            expected = "eligible"
        if self.status != expected:
            raise ValueError("eligibility status does not match component checks")
        return self


class StateEligibilityModelReference(BaseModel):
    model_config = _STRICT

    model_id: NonEmpty
    model_spec_digest: HexDigest
    public_mapping_digest: HexDigest
    phenotype_projection_digest: PrefixedDigest | None = None


class StateEligibilityUnitReference(BaseModel):
    model_config = _STRICT

    unit_id: NonEmpty
    task_package_digest: PrefixedDigest
    candidate_index_digest: PrefixedDigest


class StateEligibilitySummary(BaseModel):
    model_config = _STRICT

    eligible: int = Field(ge=0)
    ineligible: int = Field(ge=0)
    unresolved: int = Field(ge=0)


class StateEligibilityReport(BaseModel):
    """Complete formal eligibility matrix for one reviewed inventory/freeze."""

    model_config = _STRICT

    schema_version: Literal[1] = SCHEMA_VERSION
    use_case: Literal["non-commercial-research-evaluation"] = ELIGIBILITY_USE_CASE
    freeze_manifest_digest: PrefixedDigest
    source_registry_digest: PrefixedDigest
    model_inventory_digest: PrefixedDigest
    models: tuple[StateEligibilityModelReference, ...] = Field(min_length=8, max_length=8)
    units: tuple[StateEligibilityUnitReference, ...] = Field(min_length=12, max_length=12)
    rows: tuple[StateEligibilityRow, ...] = Field(min_length=96, max_length=96)
    summary: StateEligibilitySummary

    @model_validator(mode="after")
    def matrix_is_complete_and_consistent(self) -> StateEligibilityReport:
        model_ids = tuple(model.model_id for model in self.models)
        if model_ids != EXPECTED_MODEL_IDS:
            raise ValueError("eligibility report requires the reviewed eight-model order")
        unit_ids = tuple(unit.unit_id for unit in self.units)
        if unit_ids != EXPECTED_UNIT_IDS:
            raise ValueError("eligibility report requires the canonical twelve-unit order")
        expected_pairs = tuple(
            (model_id, unit_id) for model_id in model_ids for unit_id in unit_ids
        )
        actual_pairs = tuple((row.model_id, row.unit_id) for row in self.rows)
        if actual_pairs != expected_pairs:
            raise ValueError("eligibility rows must be the complete ordered model x unit product")
        model_refs = {model.model_id: model for model in self.models}
        unit_refs = {unit.unit_id: unit for unit in self.units}
        for row in self.rows:
            model = model_refs[row.model_id]
            unit = unit_refs[row.unit_id]
            if (
                row.model_spec_digest != model.model_spec_digest
                or row.public_mapping_digest != model.public_mapping_digest
            ):
                raise ValueError("eligibility row model identity disagrees with report scope")
            if (
                row.task_package_digest != unit.task_package_digest
                or row.candidate_index_digest != unit.candidate_index_digest
            ):
                raise ValueError("eligibility row task identity disagrees with report scope")
        expected_summary = StateEligibilitySummary(
            eligible=sum(row.status == "eligible" for row in self.rows),
            ineligible=sum(row.status == "ineligible" for row in self.rows),
            unresolved=sum(row.status == "unresolved" for row in self.rows),
        )
        if self.summary != expected_summary:
            raise ValueError("eligibility summary does not match report rows")
        inventory_payload = [model.model_dump(mode="json") for model in self.models]
        if self.model_inventory_digest != _canonical_digest(inventory_payload):
            raise ValueError("model inventory digest does not match report models")
        return self

    @property
    def digest(self) -> str:
        return _canonical_digest(self.model_dump(mode="json"))


@dataclass(frozen=True, slots=True)
class ResolvedStateModelSpec:
    """A reviewed STATE model spec paired with its digest-verified public values."""

    binding: StateModelBinding
    public_mapping: StatePublicMapping
    phenotype_projection_digest: str | None = None
    license_review: StateLicenseReview | None = None

    def __post_init__(self) -> None:
        spec = self.binding.model_spec
        mapping = self.public_mapping
        if (mapping.model_id, mapping.mode, mapping.cell_context) != (
            spec.id,
            spec.mode,
            spec.cell_context,
        ):
            raise ValueError("resolved STATE model identity is inconsistent")
        if mapping.digest != spec.public_mapping_digest:
            raise ValueError("resolved STATE public mapping digest is inconsistent")
        if (
            _ordered_digest(mapping.perturbation_axis).removeprefix("sha256:")
            != spec.perturbation_axis_digest
        ):
            raise ValueError("resolved STATE perturbation axis digest is inconsistent")
        if _ordered_digest(mapping.gene_axis).removeprefix("sha256:") != spec.gene_axis_digest:
            raise ValueError("resolved STATE gene axis digest is inconsistent")
        if self.phenotype_projection_digest is not None and (
            len(self.phenotype_projection_digest) != 71
            or not self.phenotype_projection_digest.startswith("sha256:")
            or any(
                character not in "0123456789abcdef"
                for character in self.phenotype_projection_digest.removeprefix("sha256:")
            )
        ):
            raise ValueError("phenotype projection digest must be sha256:<64 lowercase hex>")

    @property
    def model_spec(self) -> StateModelSpec:
        return self.binding.model_spec


def load_reviewed_state_models(
    bindings_root: str | Path,
    *,
    mapping_root: str | Path | None = None,
    review_inventory_path: str | Path | None = None,
) -> tuple[ResolvedStateModelSpec, ...]:
    """Load exactly the eight reviewed STATE bindings in canonical order."""

    root = Path(bindings_root)
    expected_files = {f"{model_id}.yaml" for model_id in EXPECTED_MODEL_IDS}
    actual_files = {path.name for path in root.glob("*.yaml") if path.is_file()}
    if actual_files != expected_files:
        raise ValueError(
            "STATE binding inventory does not match the reviewed eight models: "
            f"missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}"
        )
    reviews: dict[str, StateEligibilityModelReview] = {}
    if review_inventory_path is not None:
        inventory_path = Path(review_inventory_path)
        if not inventory_path.is_file() or inventory_path.is_symlink():
            raise FileNotFoundError(
                f"STATE eligibility review inventory is missing or a symlink: {inventory_path}"
            )
        if inventory_path.stat().st_size > _MAX_REVIEW_BYTES:
            raise ValueError("STATE eligibility review inventory exceeds the size limit")
        payload = inventory_path.read_text(encoding="utf-8")
        json.loads(payload, object_pairs_hook=_reject_duplicate_pairs)
        inventory = StateEligibilityReviewInventory.model_validate_json(payload)
        reviews = {review.model_id: review for review in inventory.models}
    resolved: list[ResolvedStateModelSpec] = []
    for model_id in EXPECTED_MODEL_IDS:
        binding = load_state_model_binding(root / f"{model_id}.yaml")
        mapping_kwargs = {} if mapping_root is None else {"mapping_root": mapping_root}
        mapping = load_state_public_mapping(binding.model_spec, **mapping_kwargs)
        review = reviews.get(model_id)
        if review is not None and review.model_spec_digest != binding.model_spec_digest:
            raise ValueError(f"eligibility review model_spec_digest mismatch for {model_id}")
        resolved.append(
            ResolvedStateModelSpec(
                binding=binding,
                public_mapping=mapping,
                phenotype_projection_digest=(
                    review.phenotype_projection_digest if review is not None else None
                ),
                license_review=review.licenses if review is not None else None,
            )
        )
    return tuple(resolved)


def _task_context(task: PerturbHDTask) -> str:
    datasets = task.package.datasets
    if len(datasets) != 1 or datasets[0] not in CELL_LINES:
        raise ValueError("PerturbHD task must identify exactly one canonical dataset")
    return CELL_LINES[datasets[0]].lower()


def _task_perturbations(task: PerturbHDTask) -> tuple[str, ...]:
    return tuple(dict.fromkeys(key.pert for key in task.package.evaluation_index))


def _task_phenotypes(task: PerturbHDTask) -> tuple[str, ...]:
    return tuple(dict.fromkeys(key.pheno for key in task.package.evaluation_index))


def _license_assessment(
    model: ResolvedStateModelSpec,
    task: PerturbHDTask,
) -> StateLicenseAssessment:
    review = model.license_review
    if review is None:
        components: tuple[CheckStatus, CheckStatus, CheckStatus, CheckStatus] = (
            "unresolved",
            "unresolved",
            "unresolved",
            "unresolved",
        )
        evidence = (
            f"model-spec:{model.model_spec.digest}",
            f"freeze-manifest:{task.freeze_manifest_digest}",
            "license-review:missing",
        )
        reason = "independent code, model weight, input data, and output reviews are missing"
    else:
        reviewed = (review.code, review.model_weights, review.input_data, review.output)
        components = tuple(item.status for item in reviewed)
        evidence = tuple(
            dict.fromkeys(evidence_item for item in reviewed for evidence_item in item.evidence)
        )
        failed = next((item.reason for item in reviewed if item.status == "failed"), None)
        unresolved = next((item.reason for item in reviewed if item.status == "unresolved"), None)
        reason = failed or unresolved or "all four artifact classes permit the declared use case"
    if "failed" in components:
        status: CheckStatus = "failed"
    elif "unresolved" in components:
        status = "unresolved"
    else:
        status = "passed"
    return StateLicenseAssessment(
        status=status,
        code=components[0],
        model_weights=components[1],
        input_data=components[2],
        output=components[3],
        evidence=evidence,
        reason=reason,
    )


def assess_state_eligibility(
    model_spec: ResolvedStateModelSpec,
    task: PerturbHDTask,
) -> StateEligibilityRow:
    """Purely assess one resolved model/task pair without filtering or I/O."""

    if not isinstance(model_spec, ResolvedStateModelSpec):
        raise TypeError("model_spec must be a ResolvedStateModelSpec")
    if not isinstance(task, PerturbHDTask):
        raise TypeError("task must be a PerturbHDTask")
    if not task.freeze_manifest_digest or not task.source_registry_digest:
        raise ValueError("PerturbHD task is missing its verified Ready-freeze identity")

    spec = model_spec.model_spec
    mapping = model_spec.public_mapping
    required = _task_perturbations(task)
    axis = frozenset(mapping.perturbation_axis)
    missing = tuple(item for item in required if item not in axis)
    coverage = StateCoverageAssessment(
        status="failed" if missing else "passed",
        required_perturbations=required,
        missing_perturbations=missing,
        model_perturbation_axis_digest=spec.perturbation_axis_digest,
        evidence=(
            f"public-mapping:{spec.public_mapping_digest}",
            f"task-package:{task.package.digest}",
            f"candidate-index:{task.freeze_unit.candidate_index_digest}",
        ),
        reason=(
            f"STATE is missing {len(missing)} frozen perturbations"
            if missing
            else "STATE covers every frozen task perturbation without filtering"
        ),
    )

    task_context = _task_context(task)
    membership = mapping.split_membership[task_context]
    train = frozenset(membership.train)
    validation = frozenset(membership.validation)
    test = frozenset(membership.test)
    train_overlap = tuple(item for item in required if item in train)
    validation_overlap = tuple(item for item in required if item in validation)
    test_members = tuple(item for item in required if item in test)
    classified = train | validation | test
    unclassified = tuple(item for item in required if item not in classified)
    if train_overlap or validation_overlap:
        split_status: CheckStatus = "failed"
        split_reason = "frozen task perturbations overlap STATE training or validation membership"
    elif unclassified:
        split_status = "unresolved"
        split_reason = "some frozen perturbations have no reviewed STATE split membership"
    else:
        split_status = "passed"
        split_reason = "all frozen perturbations are reviewed STATE test members"
    split_overlap = StateSplitAssessment(
        status=split_status,
        train_overlap=train_overlap,
        validation_overlap=validation_overlap,
        test_members=test_members,
        unclassified=unclassified,
        evidence=(f"public-mapping:{spec.public_mapping_digest}",),
        reason=split_reason,
    )

    context_matches = spec.cell_context == task_context
    context = StateEligibilityEvidence(
        status="passed" if context_matches else "failed",
        evidence=(f"model-spec:{spec.digest}", f"task-package:{task.package.digest}"),
        reason=(
            f"model and task both use {task_context}"
            if context_matches
            else f"model context {spec.cell_context} does not match task context {task_context}"
        ),
    )
    input_contract = StateEligibilityEvidence(
        status="passed" if mapping.input_type == "X_hvg" else "unresolved",
        evidence=(f"public-mapping:{spec.public_mapping_digest}",),
        reason=(
            "reviewed public mapping provides the fixed X_hvg input contract"
            if mapping.input_type == "X_hvg"
            else "STATE input contract is not reviewably mapped"
        ),
    )

    phenotypes = _task_phenotypes(task)
    axes_match = phenotypes == task.freeze_unit.phenotype_ids
    if not axes_match:
        axis_status: CheckStatus = "failed"
        axis_reason = "task phenotype order does not match the Ready freeze"
    elif model_spec.phenotype_projection_digest is None:
        axis_status = "unresolved"
        axis_reason = "no reviewed STATE gene-to-PerturbHD phenotype projection is available"
    else:
        axis_status = "passed"
        axis_reason = (
            "ordered STATE gene and frozen PerturbHD phenotype identities are linked "
            "by reviewed projection evidence"
        )
    axis_evidence = [
        f"public-mapping:{spec.public_mapping_digest}",
        f"freeze-manifest:{task.freeze_manifest_digest}",
        f"candidate-index:{task.freeze_unit.candidate_index_digest}",
    ]
    if model_spec.phenotype_projection_digest is not None:
        axis_evidence.append(f"phenotype-projection:{model_spec.phenotype_projection_digest}")
    axes = StateAxisAssessment(
        status=axis_status,
        gene_axis_digest=spec.gene_axis_digest,
        phenotype_axis_digest=_ordered_digest(phenotypes),
        phenotype_ids=phenotypes,
        evidence=tuple(axis_evidence),
        reason=axis_reason,
    )
    licenses = _license_assessment(model_spec, task)

    checks = (coverage, split_overlap, context, input_contract, axes, licenses)
    statuses = tuple(check.status for check in checks)
    if "failed" in statuses:
        status: EligibilityStatus = "ineligible"
        reason = next(check.reason for check in checks if check.status == "failed")
    elif "unresolved" in statuses:
        status = "unresolved"
        reason = next(check.reason for check in checks if check.status == "unresolved")
    else:
        status = "eligible"
        reason = "coverage, split, context, input, axis, and license gates all passed"

    return StateEligibilityRow(
        model_id=spec.id,
        model_spec_digest=spec.digest,
        public_mapping_digest=spec.public_mapping_digest,
        unit_id=task.unit_id,
        task_package_digest=task.package.digest,
        candidate_index_digest=task.freeze_unit.candidate_index_digest,
        status=status,
        coverage=coverage,
        split_overlap=split_overlap,
        context=context,
        input_contract=input_contract,
        axes=axes,
        licenses=licenses,
        reason=reason,
    )


def build_state_eligibility_report(
    models: tuple[ResolvedStateModelSpec, ...],
    tasks: tuple[PerturbHDTask, ...],
) -> StateEligibilityReport:
    """Build one complete, deterministic eight-model x twelve-unit report."""

    model_ids = tuple(model.model_spec.id for model in models)
    if model_ids != EXPECTED_MODEL_IDS:
        raise ValueError("formal eligibility requires the reviewed eight-model inventory")
    if len(tasks) != 12 or len({task.unit_id for task in tasks}) != 12:
        raise ValueError("formal eligibility requires twelve unique Ready PerturbHD units")
    if tuple(task.unit_id for task in tasks) != EXPECTED_UNIT_IDS:
        raise ValueError("formal eligibility requires the canonical twelve-unit order")
    freeze_digests = {task.freeze_manifest_digest for task in tasks}
    source_digests = {task.source_registry_digest for task in tasks}
    if "" in freeze_digests or len(freeze_digests) != 1:
        raise ValueError("PerturbHD tasks do not share one verified freeze manifest")
    if "" in source_digests or len(source_digests) != 1:
        raise ValueError("PerturbHD tasks do not share one verified source registry")

    model_refs = tuple(
        StateEligibilityModelReference(
            model_id=model.model_spec.id,
            model_spec_digest=model.model_spec.digest,
            public_mapping_digest=model.model_spec.public_mapping_digest,
            phenotype_projection_digest=model.phenotype_projection_digest,
        )
        for model in models
    )
    unit_refs = tuple(
        StateEligibilityUnitReference(
            unit_id=task.unit_id,
            task_package_digest=task.package.digest,
            candidate_index_digest=task.freeze_unit.candidate_index_digest,
        )
        for task in tasks
    )
    rows = tuple(assess_state_eligibility(model, task) for model in models for task in tasks)
    return StateEligibilityReport(
        freeze_manifest_digest=next(iter(freeze_digests)),
        source_registry_digest=next(iter(source_digests)),
        model_inventory_digest=_canonical_digest(
            [model.model_dump(mode="json") for model in model_refs]
        ),
        models=model_refs,
        units=unit_refs,
        rows=rows,
        summary=StateEligibilitySummary(
            eligible=sum(row.status == "eligible" for row in rows),
            ineligible=sum(row.status == "ineligible" for row in rows),
            unresolved=sum(row.status == "unresolved" for row in rows),
        ),
    )


def write_state_eligibility_report(report: StateEligibilityReport, path: str | Path) -> None:
    """Atomically retain one already-validated formal report."""

    if not isinstance(report, StateEligibilityReport):
        raise TypeError("report must be a StateEligibilityReport")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump_json(indent=2) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"eligibility report contains duplicate key {key!r}")
        result[key] = value
    return result


def load_state_eligibility_report(path: str | Path) -> StateEligibilityReport:
    """Load one bounded regular report and revalidate its complete matrix."""

    report_path = Path(path)
    if not report_path.is_file() or report_path.is_symlink():
        raise FileNotFoundError(f"STATE eligibility report is missing or a symlink: {report_path}")
    if report_path.stat().st_size > _MAX_REPORT_BYTES:
        raise ValueError("STATE eligibility report exceeds the maximum supported size")
    payload = report_path.read_text(encoding="utf-8")
    try:
        json.loads(payload, object_pairs_hook=_reject_duplicate_pairs)
        return StateEligibilityReport.model_validate_json(payload)
    except ValueError as exc:
        raise ValueError(f"invalid STATE eligibility report: {exc}") from exc


SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "state_eligibility_report": StateEligibilityReport,
}

__all__ = [
    "ELIGIBILITY_USE_CASE",
    "EXPECTED_MODEL_IDS",
    "EXPECTED_UNIT_IDS",
    "ResolvedStateModelSpec",
    "SCHEMA_MODELS",
    "StateAxisAssessment",
    "StateCoverageAssessment",
    "StateEligibilityEvidence",
    "StateEligibilityModelReference",
    "StateEligibilityReport",
    "StateEligibilityRow",
    "StateEligibilitySummary",
    "StateEligibilityUnitReference",
    "StateLicenseAssessment",
    "StateLicenseReview",
    "StateEligibilityModelReview",
    "StateEligibilityReviewInventory",
    "StateSplitAssessment",
    "assess_state_eligibility",
    "build_state_eligibility_report",
    "load_reviewed_state_models",
    "load_state_eligibility_report",
    "write_state_eligibility_report",
]
