"""Contract tests for the benchmark-specific LIBERO preparer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.data_preprocess import read_prepared, read_records
from alphaapollo.data_preprocess.robotics.prepare_libero import LIBERO_SUITES, main, prepare
from alphaapollo.workflows.config import DatasetConfig
from alphaapollo.workflows.data import load_prepared_inputs

_ENVIRONMENT_VERSION = "libero-fixture-revision"


def _row(*, suite: str = "libero_spatial", **updates: object) -> dict[str, object]:
    row: dict[str, object] = {
        "task_id": "open_drawer",
        "language": "open the top drawer",
        "suite": suite,
        "task_order_index": 0,
        "task_index": 3,
        "task_name": "open_drawer",
        "problem_folder": suite,
        "bddl_file": "open_drawer.bddl",
        "init_states_file": "open_drawer.pruned_init",
        "demonstration_id": "open_drawer_demo",
        "demonstration_path": f"{suite}/open_drawer_demo.hdf5",
        "initial_state_index": 0,
        "source_uri": "https://github.com/Lifelong-Robot-Learning/LIBERO",
        "source_revision": "metadata-fixture-revision",
        "scene_category": "kitchen",
    }
    row.update(updates)
    return row


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(f"{json.dumps(row, sort_keys=True)}\n" for row in rows),
        encoding="utf-8",
    )


@pytest.mark.parametrize("suite", LIBERO_SUITES)
def test_all_official_libero_suites_use_the_shared_prepared_layout(
    tmp_path: Path,
    suite: str,
) -> None:
    source = tmp_path / f"{suite}.jsonl"
    _write_jsonl(source, [_row(suite=suite)])

    prepared = prepare(
        data_source=str(source),
        suite=suite,
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    expected_split = "train" if suite == "libero_90" else "test"
    assert set(prepared.public_splits) == {expected_split}
    assert prepared.root == tmp_path / "prepared" / suite / "v1"
    example = read_prepared(suite, "v1", tmp_path / "prepared")[0]
    assert example.statement == "open the top drawer"
    assert example.domain == "robotics"
    assert example.group_id == suite
    assert example.answer == "environment"
    assert example.answer_type == "none"
    assert example.grader_id == "environment_success"
    assert example.builder_version == "3"
    assert example.env_payload == {
        "benchmark": "libero",
        "environment_version": _ENVIRONMENT_VERSION,
        "suite": suite,
        "task_order_index": 0,
        "task_index": 3,
        "task_name": "open_drawer",
        "problem_folder": suite,
        "bddl_file": "open_drawer.bddl",
        "init_states_file": "open_drawer.pruned_init",
        "demonstration_id": "open_drawer_demo",
        "demonstration_path": f"{suite}/open_drawer_demo.hdf5",
        "initial_state_index": 0,
    }
    assert example.extra["source_metadata"] == {
        "scene_category": "kitchen",
        "source_revision": "metadata-fixture-revision",
    }
    assert example.source_uri == "https://github.com/Lifelong-Robot-Learning/LIBERO"
    assert example.source_revision == "local"
    assert example.dataset_license == "unverified"
    assert example.original_content_owner == "unverified"
    assert example.original_content_license == "unverified"


def test_libero_environment_version_is_not_inferred_from_source_revision(
    tmp_path: Path,
) -> None:
    source = tmp_path / "libero.jsonl"
    row = _row()
    row.pop("source_revision")
    _write_jsonl(source, [row])

    prepare(
        data_source=str(source),
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    example = read_prepared("libero_spatial", "v1", tmp_path / "prepared")[0]
    assert example.source_revision == "local"
    assert example.env_payload["environment_version"] == _ENVIRONMENT_VERSION


def test_libero_identity_is_stable_and_can_be_derived_from_suite_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "libero.jsonl"
    row = _row()
    row.pop("task_id")
    _write_jsonl(source, [row])

    first = prepare(
        data_source=str(source),
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "first",
        output_format="jsonl",
    )
    second = prepare(
        data_source=str(source),
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "second",
        output_format="jsonl",
    )

    first_row = read_prepared("libero_spatial", "v1", tmp_path / "first")[0]
    second_row = read_prepared("libero_spatial", "v1", tmp_path / "second")[0]
    assert first.build_id == second.build_id
    assert first_row.source_record_id == "libero_spatial:0:3:open_drawer:open_drawer_demo:0"
    assert first_row.task_uid == second_row.task_uid
    assert first_row.raw_digest == second_row.raw_digest


@pytest.mark.parametrize(
    ("removed", "message"),
    [
        ("language", "task instruction"),
        ("task_name", "task name"),
        ("task_index", "task_index"),
        ("bddl_file", "BDDL file"),
        ("init_states_file", "initial-states file"),
        ("demonstration_path", "demonstration path"),
    ],
)
def test_libero_malformed_rows_fail_with_the_missing_field(
    tmp_path: Path,
    removed: str,
    message: str,
) -> None:
    source = tmp_path / f"missing-{removed}.jsonl"
    row = _row()
    row.pop(removed)
    _write_jsonl(source, [row])

    with pytest.raises(ValueError, match=message):
        prepare(
            data_source=str(source),
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            output_root=tmp_path / "prepared",
            output_format="jsonl",
        )

    assert not (tmp_path / "prepared" / "libero_spatial" / "v1").exists()


def test_libero_rejects_a_row_from_another_suite(tmp_path: Path) -> None:
    source = tmp_path / "libero.jsonl"
    _write_jsonl(source, [_row(suite="libero_object")])

    with pytest.raises(ValueError, match="does not match configured suite"):
        prepare(
            data_source=str(source),
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            output_root=tmp_path / "prepared",
            output_format="jsonl",
        )


def test_libero_public_output_is_a_generic_workflow_input(tmp_path: Path) -> None:
    source = tmp_path / "libero.jsonl"
    _write_jsonl(source, [_row()])
    prepared = prepare(
        data_source=str(source),
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )
    public_path = prepared.public_splits["test"]
    public = read_records(public_path)[0]
    assert "env_payload" not in public
    assert "answer" not in public

    config = SimpleNamespace(
        dataset=DatasetConfig(
            path=public_path,
            format="jsonl",
            input_key="statement",
            id_key="task_uid",
            metadata_keys=("source_record_id", "group_id", "domain"),
        )
    )
    workflow_input = load_prepared_inputs(config)[0]
    assert workflow_input.problem == "open the top drawer"
    assert workflow_input.metadata == {
        "source_record_id": "open_drawer",
        "group_id": "libero_spatial",
        "domain": "robotics",
    }


def test_libero_requires_a_nonempty_build_environment_version(tmp_path: Path) -> None:
    source = tmp_path / "libero.jsonl"
    _write_jsonl(source, [_row()])

    with pytest.raises(ValueError, match="environment_version"):
        prepare(
            data_source=str(source),
            suite="libero_spatial",
            environment_version="  ",
            output_root=tmp_path / "prepared",
            output_format="jsonl",
        )

    with pytest.raises(SystemExit):
        main(["--data-source", str(source), "--suite", "libero_spatial"])


def test_libero_rejects_a_conflicting_row_environment_version(tmp_path: Path) -> None:
    source = tmp_path / "libero.jsonl"
    _write_jsonl(source, [_row(environment_version="another-libero-checkout")])

    with pytest.raises(ValueError, match="does not match configured environment_version"):
        prepare(
            data_source=str(source),
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            output_root=tmp_path / "prepared",
            output_format="jsonl",
        )


def test_libero_accepts_a_matching_row_environment_version(tmp_path: Path) -> None:
    source = tmp_path / "libero.jsonl"
    _write_jsonl(source, [_row(environment_version=_ENVIRONMENT_VERSION)])

    prepare(
        data_source=str(source),
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    example = read_prepared("libero_spatial", "v1", tmp_path / "prepared")[0]
    assert example.env_payload["environment_version"] == _ENVIRONMENT_VERSION
    assert "environment_version" not in example.extra["source_metadata"]


def test_libero_preserves_row_provenance_without_overriding_build_claims(
    tmp_path: Path,
) -> None:
    source = tmp_path / "libero.jsonl"
    _write_jsonl(
        source,
        [
            _row(
                source_revision="deadbeef",
                dataset_license="row-license",
                original_content_owner="row-owner",
                original_content_license="row-content-license",
            )
        ],
    )

    prepare(
        data_source=str(source),
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        dataset_license="build-license",
        original_content_owner="build-owner",
        original_content_license="build-content-license",
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    example = read_prepared("libero_spatial", "v1", tmp_path / "prepared")[0]
    assert example.source_revision == "local"
    assert example.dataset_license == "build-license"
    assert example.original_content_owner == "build-owner"
    assert example.original_content_license == "build-content-license"
    assert example.extra["source_metadata"] == {
        "dataset_license": "row-license",
        "original_content_license": "row-content-license",
        "original_content_owner": "row-owner",
        "scene_category": "kitchen",
        "source_revision": "deadbeef",
    }


def test_libero_derived_identity_distinguishes_demonstrations_and_initial_states(
    tmp_path: Path,
) -> None:
    source = tmp_path / "libero.jsonl"
    first = _row()
    first.pop("task_id")
    second = _row(
        demonstration_id="open_drawer_demo_2",
        demonstration_path="libero_spatial/open_drawer_demo_2.hdf5",
        initial_state_index=1,
    )
    second.pop("task_id")
    _write_jsonl(source, [first, second])

    prepare(
        data_source=str(source),
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    examples = read_prepared("libero_spatial", "v1", tmp_path / "prepared")
    assert len({example.task_uid for example in examples}) == 2
    assert [example.source_record_id for example in examples] == [
        "libero_spatial:0:3:open_drawer:open_drawer_demo:0",
        "libero_spatial:0:3:open_drawer:open_drawer_demo_2:1",
    ]


def test_libero_build_options_prevent_stale_reuse(tmp_path: Path) -> None:
    source = tmp_path / "libero.jsonl"
    row = _row()
    row.pop("suite")
    _write_jsonl(source, [row])
    output_root = tmp_path / "prepared"

    prepare(
        data_source=str(source),
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        dataset_name="shared-name",
        output_root=output_root,
        output_format="jsonl",
    )

    with pytest.raises(ValueError, match="different spec"):
        prepare(
            data_source=str(source),
            suite="libero_spatial",
            environment_version="another-libero-checkout",
            dataset_name="shared-name",
            output_root=output_root,
            output_format="jsonl",
        )
    with pytest.raises(ValueError, match="different spec"):
        prepare(
            data_source=str(source),
            suite="libero_object",
            environment_version=_ENVIRONMENT_VERSION,
            dataset_name="shared-name",
            output_root=output_root,
            output_format="jsonl",
        )

    assert read_prepared("shared-name", "v1", output_root)[0].group_id == "libero_spatial"
