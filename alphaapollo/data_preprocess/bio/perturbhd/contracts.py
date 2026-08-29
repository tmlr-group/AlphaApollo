"""Versioned public and trusted contracts for canonical PerturbHD units."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphaapollo.common.grader.bio.models import CandidateKey
from alphaapollo.data_preprocess.bio.task_package import TaskPackage

SCHEMA_VERSION = 1
DATASET_IDS = (
    "replogle_k562_essential_full",
    "replogle_rpe1_essential_full",
    "nadig_hepg2_essential_full",
    "nadig_jurkat_essential_full",
)
CELL_LINES = {
    "replogle_k562_essential_full": "K562",
    "replogle_rpe1_essential_full": "RPE1",
    "nadig_hepg2_essential_full": "HepG2",
    "nadig_jurkat_essential_full": "Jurkat",
}
DISPLAY_METHODS = (
    "Mean",
    "GEARS",
    "Linear",
    "PRESAGE",
    "Claude",
    "Replicate",
    "Replicate Direct",
)
INDEX_DEFINING_STREAMS = (
    "train_mean-tabpfn_100pcs",
    "gears-tabpfn_100pcs",
    "genept_linear-tabpfn_100pcs",
    "presage-tabpfn_100pcs",
    "replicate-tabpfn_100pcs",
    "train_mean-RidgeCV",
    "gears-RidgeCV",
    "genept_linear-RidgeCV",
    "presage-RidgeCV",
    "replicate-RidgeCV",
    "claude_opus_4_6-score-10000",
    "replicate-AUCell",
)
PUBLIC_FIELDS = ("row_id", "pert", "pheno")
PROTECTED_FIELDS = ("mean_effect", "hit", "hit_threshold")
_IMAGE_RE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}\Z")

StrictModel = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
NonEmpty = Annotated[str, Field(pattern=r"^\S(?:.*\S)?$")]
Identifier = Annotated[str, Field(pattern=r"^\S+$")]
ContractModel = TypeVar("ContractModel", bound=BaseModel)


def canonical_digest(value: object) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def file_digest(path: Path) -> str:
    return _bytes_digest(_read_regular_bytes(path))


def unit_id(dataset_id: str, seed: int) -> str:
    return f"{dataset_id}-seed{seed}"


class CandidateIndexRow(BaseModel):
    model_config = StrictModel

    position: int = Field(ge=0)
    pert: Identifier
    pheno: Identifier

    @property
    def key(self) -> CandidateKey:
        return CandidateKey(self.pert, self.pheno)


class PerturbHDCandidateIndex(BaseModel):
    model_config = StrictModel

    schema_version: Literal[1] = SCHEMA_VERSION
    unit_id: NonEmpty
    rows: tuple[CandidateIndexRow, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def rows_are_ordered_and_unique(self) -> PerturbHDCandidateIndex:
        if tuple(row.position for row in self.rows) != tuple(range(len(self.rows))):
            raise ValueError("candidate positions must be contiguous and start at zero")
        keys = tuple(row.key for row in self.rows)
        if len(keys) != len(set(keys)):
            raise ValueError("candidate index contains duplicate (pert, pheno) rows")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))


class SplitMember(BaseModel):
    model_config = StrictModel

    perturbation: Identifier
    split: Literal["train", "val", "test"]


class PerturbHDSplitManifest(BaseModel):
    model_config = StrictModel

    schema_version: Literal[1] = SCHEMA_VERSION
    unit_id: NonEmpty
    dataset_id: Literal[
        "replogle_k562_essential_full",
        "replogle_rpe1_essential_full",
        "nadig_hepg2_essential_full",
        "nadig_jurkat_essential_full",
    ]
    seed: int = Field(ge=1, le=3)
    split_type: Literal["simulation"] = "simulation"
    train_fraction: Literal[0.75] = 0.75
    evidence_source: Literal["official", "artifact-derived"]
    generator_revision: NonEmpty
    environment_digest: Digest
    members: tuple[SplitMember, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def identity_and_members_agree(self) -> PerturbHDSplitManifest:
        if self.unit_id != unit_id(self.dataset_id, self.seed):
            raise ValueError("split unit_id does not match dataset_id and seed")
        perturbations = tuple(member.perturbation for member in self.members)
        if len(perturbations) != len(set(perturbations)):
            raise ValueError("split manifest contains duplicate perturbations")
        observed = {member.split for member in self.members}
        if observed != {"train", "val", "test"}:
            raise ValueError("split manifest must contain train, val, and test members")
        if tuple(self.members) != tuple(
            sorted(self.members, key=lambda item: (item.perturbation, item.split))
        ):
            raise ValueError("split members must be sorted by perturbation")
        return self

    @property
    def digest(self) -> str:
        return canonical_digest(self.model_dump(mode="json"))

    @property
    def test_perturbations(self) -> tuple[str, ...]:
        return tuple(member.perturbation for member in self.members if member.split == "test")


class PerturbHDTaskContract(BaseModel):
    model_config = StrictModel

    schema_version: Literal[1] = SCHEMA_VERSION
    unit_id: NonEmpty
    dataset_id: Literal[
        "replogle_k562_essential_full",
        "replogle_rpe1_essential_full",
        "nadig_hepg2_essential_full",
        "nadig_jurkat_essential_full",
    ]
    cell_line: Literal["K562", "RPE1", "HepG2", "Jurkat"]
    split_seed: int = Field(ge=1, le=3)
    replicate_mode: Literal["biological", "technical"]
    upstream_revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    source_registry_digest: Digest
    phenotype_collection: Literal["MSigDB-2026.1.Hs-h.all"]
    split_manifest_digest: Digest
    candidate_index_digest: Digest
    candidate_index_rows: int = Field(gt=0)
    candidate_order: Literal["position"] = "position"
    perturbation_id_normalization: Literal["gene-symbol-exact"] = "gene-symbol-exact"
    index_defining_streams: tuple[NonEmpty, ...]
    display_methods: tuple[NonEmpty, ...]
    evaluator_contract_digest: Digest
    budget_fraction: Literal[0.05] = 0.05
    fdr_target: Literal[0.2] = 0.2
    task_package_digest: Digest
    public_field_allowlist: tuple[NonEmpty, ...]
    protected_field_list: tuple[NonEmpty, ...]
    test_perturbation_ids: tuple[Identifier, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def frozen_semantics_are_consistent(self) -> PerturbHDTaskContract:
        if self.unit_id != unit_id(self.dataset_id, self.split_seed):
            raise ValueError("task unit_id does not match dataset_id and split_seed")
        if self.cell_line != CELL_LINES[self.dataset_id]:
            raise ValueError("task cell_line does not match dataset_id")
        expected_mode = "biological" if self.cell_line == "K562" else "technical"
        if self.replicate_mode != expected_mode:
            raise ValueError("task replicate_mode does not match the cell line")
        if self.index_defining_streams != INDEX_DEFINING_STREAMS:
            raise ValueError("task index_defining_streams do not match the frozen set")
        if self.display_methods != DISPLAY_METHODS:
            raise ValueError("task display_methods do not match the frozen set")
        if self.public_field_allowlist != PUBLIC_FIELDS:
            raise ValueError("task public_field_allowlist does not match the frozen fields")
        if self.protected_field_list != PROTECTED_FIELDS:
            raise ValueError("task protected_field_list does not match the frozen fields")
        if len(self.test_perturbation_ids) != len(set(self.test_perturbation_ids)):
            raise ValueError("task test_perturbation_ids contain duplicates")
        if tuple(sorted(self.test_perturbation_ids)) != self.test_perturbation_ids:
            raise ValueError("task test_perturbation_ids must be sorted")
        return self

    def to_task_package(self, candidate_index: PerturbHDCandidateIndex) -> TaskPackage:
        if candidate_index.unit_id != self.unit_id:
            raise ValueError("candidate index unit does not match task contract")
        if candidate_index.digest != self.candidate_index_digest:
            raise ValueError("candidate index digest does not match task contract")
        if len(candidate_index.rows) != self.candidate_index_rows:
            raise ValueError("candidate index row count does not match task contract")
        package = TaskPackage(
            task_id=self.unit_id,
            upstream_revision=self.upstream_revision,
            split=f"simulation-seed-{self.split_seed}",
            evaluation_index=tuple(row.key for row in candidate_index.rows),
            evaluator_contract_digest=self.evaluator_contract_digest,
            datasets=(self.dataset_id,),
            budget_fraction=self.budget_fraction,
            fdr_target=self.fdr_target,
        )
        if f"sha256:{package.digest}" != self.task_package_digest:
            raise ValueError("TaskPackage digest does not match task contract")
        return package


class PerturbHDTaskBinding(BaseModel):
    model_config = StrictModel

    schema_version: Literal[1] = SCHEMA_VERSION
    unit_id: NonEmpty
    task_contract_path: Path = Field(repr=False)
    candidate_index_path: Path = Field(repr=False)
    split_manifest_path: Path = Field(repr=False)
    public_tasks_path: Path = Field(repr=False)
    public_tasks_digest: Digest

    @model_validator(mode="after")
    def paths_are_absolute(self) -> PerturbHDTaskBinding:
        paths = (
            self.task_contract_path,
            self.candidate_index_path,
            self.split_manifest_path,
            self.public_tasks_path,
        )
        if any(not path.is_absolute() for path in paths):
            raise ValueError("task binding paths must be absolute")
        return self


class PerturbHDEvaluatorBinding(BaseModel):
    model_config = StrictModel

    schema_version: Literal[1] = SCHEMA_VERSION
    evaluator_contract_digest: Digest
    image_reference: NonEmpty

    @model_validator(mode="after")
    def image_is_digest_pinned(self) -> PerturbHDEvaluatorBinding:
        if _IMAGE_RE.fullmatch(self.image_reference) is None:
            raise ValueError("evaluator image must be an OCI sha256 digest reference")
        return self


def load_contract(path: Path, model: type[ContractModel]) -> ContractModel:
    payload = _read_regular_bytes(path)
    try:
        json.loads(payload, object_pairs_hook=_reject_duplicate_pairs)
        return model.model_validate_json(payload)
    except ValueError as exc:
        raise ValueError(f"cannot read contract {path.name}: {exc}") from exc


def resolve_task(binding: PerturbHDTaskBinding) -> TaskPackage:
    contract = load_contract(binding.task_contract_path, PerturbHDTaskContract)
    index = load_contract(binding.candidate_index_path, PerturbHDCandidateIndex)
    split = load_contract(binding.split_manifest_path, PerturbHDSplitManifest)
    if binding.unit_id != contract.unit_id or binding.unit_id != split.unit_id:
        raise ValueError("task binding unit does not match its contracts")
    if split.digest != contract.split_manifest_digest:
        raise ValueError("split manifest digest does not match task contract")
    if split.test_perturbations != contract.test_perturbation_ids:
        raise ValueError("task test perturbations do not match the split manifest")
    if any(row.pert not in set(split.test_perturbations) for row in index.rows):
        raise ValueError("candidate index contains a non-test perturbation")
    public_bytes = _read_regular_bytes(binding.public_tasks_path)
    if _bytes_digest(public_bytes) != binding.public_tasks_digest:
        raise ValueError("public tasks digest does not match task binding")
    public_rows = _read_public_rows(public_bytes)
    expected_rows = tuple(
        {"row_id": str(row.position), "pert": row.pert, "pheno": row.pheno} for row in index.rows
    )
    if public_rows != expected_rows:
        raise ValueError("public tasks do not exactly match the frozen candidate index")
    return contract.to_task_package(index)


def _read_regular_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise FileNotFoundError(f"contract input is missing or a symlink: {path.name}") from exc
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise FileNotFoundError(f"contract input is not a regular file: {path.name}")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(descriptor)


def _bytes_digest(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _read_public_rows(payload: bytes) -> tuple[dict[str, str], ...]:
    try:
        lines = payload.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("public tasks are not valid UTF-8") from exc
    rows: list[dict[str, str]] = []
    for position, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_reject_duplicate_pairs)
        except json.JSONDecodeError as exc:
            raise ValueError(f"public task row {position} is not JSON") from exc
        except ValueError as exc:
            raise ValueError(f"public task row {position}: {exc}") from exc
        if not isinstance(row, dict) or set(row) != set(PUBLIC_FIELDS):
            raise ValueError(f"public task row {position} requires exactly {PUBLIC_FIELDS}")
        if any(not isinstance(value, str) for value in row.values()):
            raise TypeError(f"public task row {position} values must be strings")
        rows.append(row)
    if not rows:
        raise ValueError("public tasks must not be empty")
    return tuple(rows)


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON object contains duplicate key {key!r}")
        result[key] = value
    return result


SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "perturbhd_candidate_index": PerturbHDCandidateIndex,
    "perturbhd_evaluator_binding": PerturbHDEvaluatorBinding,
    "perturbhd_split_manifest": PerturbHDSplitManifest,
    "perturbhd_task_binding": PerturbHDTaskBinding,
    "perturbhd_task_contract": PerturbHDTaskContract,
}

__all__ = [
    "CELL_LINES",
    "DATASET_IDS",
    "DISPLAY_METHODS",
    "INDEX_DEFINING_STREAMS",
    "PROTECTED_FIELDS",
    "PUBLIC_FIELDS",
    "SCHEMA_MODELS",
    "CandidateIndexRow",
    "PerturbHDCandidateIndex",
    "PerturbHDEvaluatorBinding",
    "PerturbHDSplitManifest",
    "PerturbHDTaskBinding",
    "PerturbHDTaskContract",
    "SplitMember",
    "canonical_digest",
    "file_digest",
    "load_contract",
    "resolve_task",
    "unit_id",
]
