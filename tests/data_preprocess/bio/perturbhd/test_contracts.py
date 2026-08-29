from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from alphaapollo.data_preprocess.bio.perturbhd import (
    DISPLAY_METHODS,
    INDEX_DEFINING_STREAMS,
    PROTECTED_FIELDS,
    PUBLIC_FIELDS,
    CandidateIndexRow,
    PerturbHDCandidateIndex,
    PerturbHDEvaluatorBinding,
    PerturbHDSplitManifest,
    PerturbHDTaskBinding,
    PerturbHDTaskContract,
    SplitMember,
    canonical_digest,
    file_digest,
    resolve_task,
)
from alphaapollo.data_preprocess.bio.task_package import TaskPackage

ROOT = Path(__file__).resolve().parents[4]
FIXTURES = Path(__file__).with_name("fixtures")
SHA_A = f"sha256:{'a' * 64}"
SHA_B = f"sha256:{'b' * 64}"
SHA_C = f"sha256:{'c' * 64}"
UPSTREAM = "36620ca45f18fb088dd894cea5336744524dff0a"
UNIT = "nadig_hepg2_essential_full-seed1"


def _index() -> PerturbHDCandidateIndex:
    return PerturbHDCandidateIndex(
        unit_id=UNIT,
        rows=(
            CandidateIndexRow(position=0, pert="STAT1", pheno="HALLMARK_INTERFERON_GAMMA"),
            CandidateIndexRow(position=1, pert="IRF1", pheno="HALLMARK_INTERFERON_GAMMA"),
        ),
    )


def _split() -> PerturbHDSplitManifest:
    return PerturbHDSplitManifest(
        unit_id=UNIT,
        dataset_id="nadig_hepg2_essential_full",
        seed=1,
        evidence_source="artifact-derived",
        generator_revision="perturb-hd-artifact-split-v1",
        environment_digest=SHA_A,
        members=(
            SplitMember(perturbation="CTRL", split="train"),
            SplitMember(perturbation="IRF1", split="test"),
            SplitMember(perturbation="STAT1", split="test"),
            SplitMember(perturbation="TP53", split="val"),
        ),
    )


def _contract(index: PerturbHDCandidateIndex, split: PerturbHDSplitManifest):
    package = TaskPackage(
        task_id=UNIT,
        upstream_revision=UPSTREAM,
        split="simulation-seed-1",
        evaluation_index=tuple(row.key for row in index.rows),
        evaluator_contract_digest=SHA_C,
        datasets=("nadig_hepg2_essential_full",),
    )
    return PerturbHDTaskContract(
        unit_id=UNIT,
        dataset_id="nadig_hepg2_essential_full",
        cell_line="HepG2",
        split_seed=1,
        replicate_mode="technical",
        upstream_revision=UPSTREAM,
        source_registry_digest=SHA_B,
        phenotype_collection="MSigDB-2026.1.Hs-h.all",
        split_manifest_digest=split.digest,
        candidate_index_digest=index.digest,
        candidate_index_rows=len(index.rows),
        index_defining_streams=INDEX_DEFINING_STREAMS,
        display_methods=DISPLAY_METHODS,
        evaluator_contract_digest=SHA_C,
        task_package_digest=f"sha256:{package.digest}",
        public_field_allowlist=PUBLIC_FIELDS,
        protected_field_list=PROTECTED_FIELDS,
        test_perturbation_ids=split.test_perturbations,
    )


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_public_contract_is_model_independent_and_round_trips_to_task_package() -> None:
    index, split = _index(), _split()
    contract = _contract(index, split)

    package = contract.to_task_package(index)
    serialized = contract.model_dump_json()

    assert package.evaluation_index == tuple(row.key for row in index.rows)
    assert package.digest == contract.task_package_digest.removeprefix("sha256:")
    for forbidden in ("checkpoint", "model", "image", "path"):
        assert forbidden not in serialized.lower()
    assert contract.protected_field_list == PROTECTED_FIELDS


def test_frozen_streams_and_display_methods_are_distinct_contracts() -> None:
    assert len(INDEX_DEFINING_STREAMS) == 12
    assert len(DISPLAY_METHODS) == 7
    assert "gears-RidgeCV" in INDEX_DEFINING_STREAMS
    assert "GEARS" in DISPLAY_METHODS


def test_candidate_index_requires_contiguous_unique_order() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        PerturbHDCandidateIndex(
            unit_id=UNIT,
            rows=(CandidateIndexRow(position=1, pert="STAT1", pheno="H"),),
        )
    with pytest.raises(ValueError, match="duplicate"):
        PerturbHDCandidateIndex(
            unit_id=UNIT,
            rows=(
                CandidateIndexRow(position=0, pert="STAT1", pheno="H"),
                CandidateIndexRow(position=1, pert="STAT1", pheno="H"),
            ),
        )


def test_split_manifest_requires_complete_disjoint_sorted_membership() -> None:
    with pytest.raises(ValueError, match="train, val, and test"):
        PerturbHDSplitManifest(
            unit_id=UNIT,
            dataset_id="nadig_hepg2_essential_full",
            seed=1,
            evidence_source="artifact-derived",
            generator_revision="fixture",
            environment_digest=SHA_A,
            members=(SplitMember(perturbation="STAT1", split="test"),),
        )
    with pytest.raises(ValueError, match="sorted"):
        PerturbHDSplitManifest(
            unit_id=UNIT,
            dataset_id="nadig_hepg2_essential_full",
            seed=1,
            evidence_source="artifact-derived",
            generator_revision="fixture",
            environment_digest=SHA_A,
            members=(
                SplitMember(perturbation="STAT1", split="test"),
                SplitMember(perturbation="CTRL", split="train"),
                SplitMember(perturbation="TP53", split="val"),
            ),
        )


def test_evaluator_binding_rejects_mutable_image_tags() -> None:
    with pytest.raises(ValueError, match="OCI sha256 digest"):
        PerturbHDEvaluatorBinding(
            evaluator_contract_digest=SHA_A,
            image_reference="localhost/perturbhd:v1",
        )


def test_resolver_checks_all_digests_and_never_filters_candidates(tmp_path: Path) -> None:
    index, split = _index(), _split()
    contract = _contract(index, split)
    contract_path = tmp_path / "task-contract.json"
    index_path = tmp_path / "candidate-index.json"
    split_path = tmp_path / "split.json"
    public_path = tmp_path / "tasks.jsonl"
    _write_json(contract_path, contract.model_dump(mode="json"))
    _write_json(index_path, index.model_dump(mode="json"))
    _write_json(split_path, split.model_dump(mode="json"))
    public_path.write_text(
        '{"row_id":"0","pert":"STAT1","pheno":"HALLMARK_INTERFERON_GAMMA"}\n'
        '{"row_id":"1","pert":"IRF1","pheno":"HALLMARK_INTERFERON_GAMMA"}\n',
        encoding="utf-8",
    )
    binding = PerturbHDTaskBinding(
        unit_id=UNIT,
        task_contract_path=contract_path,
        candidate_index_path=index_path,
        split_manifest_path=split_path,
        public_tasks_path=public_path,
        public_tasks_digest=file_digest(public_path),
    )

    package = resolve_task(binding)

    assert len(package.evaluation_index) == 2
    public_path.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="public tasks digest"):
        resolve_task(binding)


@pytest.mark.parametrize(
    "rows",
    [
        ('{"row_id":"0","pert":"STAT1","pheno":"HALLMARK_INTERFERON_GAMMA"}\n',),
        (
            '{"row_id":"1","pert":"IRF1","pheno":"HALLMARK_INTERFERON_GAMMA"}\n',
            '{"row_id":"0","pert":"STAT1","pheno":"HALLMARK_INTERFERON_GAMMA"}\n',
        ),
        (
            '{"row_id":"0","pert":"STAT1","pheno":"HALLMARK_INTERFERON_GAMMA","hit":true}\n',
            '{"row_id":"1","pert":"IRF1","pheno":"HALLMARK_INTERFERON_GAMMA"}\n',
        ),
        (
            '{"row_id":"0","pert":"PROTECTED_VALUE","pert":"STAT1",'
            '"pheno":"HALLMARK_INTERFERON_GAMMA"}\n',
            '{"row_id":"1","pert":"IRF1","pheno":"HALLMARK_INTERFERON_GAMMA"}\n',
        ),
    ],
)
def test_resolver_rejects_public_rows_that_do_not_exactly_match_index(
    tmp_path: Path, rows: tuple[str, ...]
) -> None:
    index, split = _index(), _split()
    contract = _contract(index, split)
    contract_path = tmp_path / "task-contract.json"
    index_path = tmp_path / "candidate-index.json"
    split_path = tmp_path / "split.json"
    public_path = tmp_path / "tasks.jsonl"
    _write_json(contract_path, contract.model_dump(mode="json"))
    _write_json(index_path, index.model_dump(mode="json"))
    _write_json(split_path, split.model_dump(mode="json"))
    public_path.write_text("".join(rows), encoding="utf-8")
    binding = PerturbHDTaskBinding(
        unit_id=UNIT,
        task_contract_path=contract_path,
        candidate_index_path=index_path,
        split_manifest_path=split_path,
        public_tasks_path=public_path,
        public_tasks_digest=file_digest(public_path),
    )

    with pytest.raises(ValueError, match="public task"):
        resolve_task(binding)


def test_contract_loader_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    contract_path = tmp_path / "contract.json"
    payload = (FIXTURES / "task_contract_v1.json").read_text(encoding="utf-8")
    contract_path.write_text(
        payload.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'),
        encoding="utf-8",
    )

    binding = PerturbHDTaskBinding(
        unit_id=UNIT,
        task_contract_path=contract_path,
        candidate_index_path=FIXTURES / "candidate_index_v1.json",
        split_manifest_path=FIXTURES / "split_manifest_v1.json",
        public_tasks_path=FIXTURES / "public_tasks_v1.jsonl",
        public_tasks_digest=file_digest(FIXTURES / "public_tasks_v1.jsonl"),
    )

    with pytest.raises(ValueError, match="duplicate key 'schema_version'"):
        resolve_task(binding)


def test_resolver_rejects_symlinked_contracts(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    symlink = tmp_path / "link.json"
    symlink.symlink_to(target)
    binding = PerturbHDTaskBinding(
        unit_id=UNIT,
        task_contract_path=symlink,
        candidate_index_path=target,
        split_manifest_path=target,
        public_tasks_path=target,
        public_tasks_digest=SHA_A,
    )

    with pytest.raises(FileNotFoundError, match="symlink"):
        resolve_task(binding)


def test_dataset_preset_is_standalone_and_public_only() -> None:
    path = ROOT / "alphaapollo" / "configs" / "dataset" / "perturbhd.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert set(raw) == {"path", "format", "split", "input_key", "id_key", "metadata_keys"}
    assert raw["format"] == "jsonl"
    assert raw["metadata_keys"] == ["pheno"]
    assert not any(key.startswith("task_payload") for key in raw)


def test_committed_handoff_fixture_resolves_without_protected_outcomes() -> None:
    contract_path = FIXTURES / "task_contract_v1.json"
    index_path = FIXTURES / "candidate_index_v1.json"
    split_path = FIXTURES / "split_manifest_v1.json"
    public_path = FIXTURES / "public_tasks_v1.jsonl"
    binding = PerturbHDTaskBinding(
        unit_id=UNIT,
        task_contract_path=contract_path,
        candidate_index_path=index_path,
        split_manifest_path=split_path,
        public_tasks_path=public_path,
        public_tasks_digest=file_digest(public_path),
    )

    package = resolve_task(binding)

    assert package.task_id == UNIT
    assert len(package.evaluation_index) == 2
    public_bytes = public_path.read_text(encoding="utf-8").lower()
    assert not any(field in public_bytes for field in PROTECTED_FIELDS)


def test_checkpoint_consumer_computes_coverage_and_overlap_without_mutating_index() -> None:
    contract = PerturbHDTaskContract.model_validate_json(
        (FIXTURES / "task_contract_v1.json").read_bytes()
    )
    index = PerturbHDCandidateIndex.model_validate_json(
        (FIXTURES / "candidate_index_v1.json").read_bytes()
    )
    original = index.model_dump_json()
    checkpoint_supported = {"STAT1", "UNUSED"}
    checkpoint_training = {"CTRL", "IRF1"}

    required = {row.pert for row in index.rows}
    missing = tuple(sorted(required - checkpoint_supported))
    overlap = tuple(sorted(set(contract.test_perturbation_ids) & checkpoint_training))

    assert missing == ("IRF1",)
    assert overlap == ("IRF1",)
    assert index.model_dump_json() == original


@pytest.mark.parametrize("value", ["", " ", "STAT 1", " STAT1", "STAT1 "])
def test_candidate_identifiers_reject_empty_or_whitespace_values(value: str) -> None:
    with pytest.raises(ValueError):
        CandidateIndexRow(position=0, pert=value, pheno="HALLMARK_INTERFERON_GAMMA")


def test_contract_digests_are_canonical() -> None:
    left = canonical_digest({"b": 2, "a": 1})
    right = canonical_digest({"a": 1, "b": 2})

    assert left == right
    assert left.startswith("sha256:")
