"""RoboCasa task-suite preparation: scenario privacy, env_payload, determinism."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.data_preprocess import OutputFormat, read_manifest, read_prepared, read_records
from alphaapollo.data_preprocess.robotics.prepare_robocasa import prepare

_ROBOCASA_SHA = "921c9a5736a8d0ea5589657898aadcfa55a6a195"
# A stand-in full sha for the pinned robosuite checkout; the real one is
# recorded by the regeneration sidecar when the full sweep lands.
_ROBOSUITE_SHA = "5ce6643" + "a" * 33
_ALT_ROBOSUITE_SHA = "f" * 40
_ENVIRONMENT_VERSION = f"robocasa-{_ROBOCASA_SHA}+robosuite-{_ROBOSUITE_SHA}"
_ALT_ENVIRONMENT_VERSION = f"robocasa-{_ROBOCASA_SHA}+robosuite-{_ALT_ROBOSUITE_SHA}"

_ROWS = [
    {
        "id": "CoffeeSetupMug-000",
        "suite": "atomic_seen",
        "task_name": "CoffeeSetupMug",
        "layout_id": 2,
        "style_id": 5,
        "obj_instance_split": "pretrain",
        "simulator_seed": 42,
        "instruction": "set up the coffee machine on the counter",
        "horizon": 120,
    },
    {
        "id": "CoffeeSetupMug-001",
        "suite": "atomic_seen",
        "task_name": "CoffeeSetupMug",
        "layout_id": 1,
        "style_id": 3,
        "obj_instance_split": "pretrain",
        "simulator_seed": 43,
        "instruction": "set up the coffee machine on the counter",
        "horizon": 120,
    },
    {
        "id": "ArrangeBreadBasket-000",
        "suite": "composite_unseen",
        "task_name": "ArrangeBreadBasket",
        "layout_id": 7,
        "style_id": 9,
        "obj_instance_split": "pretrain",
        "simulator_seed": 44,
        "instruction": "arrange the bread basket on the dining counter",
        "horizon": 2400,
    },
]


def _write_sidecar(
    path: Path,
    *,
    robocasa_commit: str = _ROBOCASA_SHA,
    robosuite_commit: str = _ROBOSUITE_SHA,
) -> Path:
    """Write the measured-pins sidecar the preparer binds the identity to."""

    path.write_text(
        json.dumps(
            {
                "protocol": {"version": 2, "generator_seed": 42},
                "upstream_pins": {
                    "robocasa": f"1.0.1+{robocasa_commit}",
                    "robosuite": robosuite_commit,
                },
                "row_count": len(_ROWS),
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_snapshot(
    path: Path,
    *,
    robocasa_commit: str = _ROBOCASA_SHA,
    robosuite_commit: str = _ROBOSUITE_SHA,
) -> Path:
    """Write the snapshot beside the measured-pins sidecar it must carry."""

    path.write_text("".join(f"{json.dumps(row)}\n" for row in _ROWS), encoding="utf-8")
    _write_sidecar(
        path.with_suffix(".meta.json"),
        robocasa_commit=robocasa_commit,
        robosuite_commit=robosuite_commit,
    )
    return path


def _prepare(tmp_path: Path, *, dataset_name: str = "robocasa_test", suite: str = "atomic_seen"):
    return prepare(
        environment_version=_ENVIRONMENT_VERSION,
        suite=suite,
        source_revision=_ROBOCASA_SHA,
        dataset_name=dataset_name,
        data_source=str(_write_snapshot(tmp_path / "snapshot.jsonl")),
        output_root=tmp_path / "prepared",
        output_format=OutputFormat.JSONL,
    )


def test_prepare_all_suites_preserves_category_and_scenario_indexes(tmp_path: Path) -> None:
    _prepare(tmp_path, suite="all")
    rows = read_prepared("robocasa_test", "v1", tmp_path / "prepared", split="train")
    assert [
        (
            row.env_payload["suite"],
            row.env_payload["task_index"],
            row.env_payload["scenario_index"],
        )
        for row in rows
    ] == [("atomic_seen", 0, 0), ("atomic_seen", 0, 1), ("composite_unseen", 0, 0)]


def test_prepare_separates_public_and_private_rows(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)

    public = read_records(prepared.public_splits["train"])
    private = read_records(prepared.private_splits["train"])
    assert len(public) == len(private) == 2
    assert public[0]["statement"] == "set up the coffee machine on the counter"
    assert public[0]["domain"] == "robotics"
    # The pinned scenario and the placeholder answer never reach the public face.
    for key in (
        "answer",
        "env_payload",
        "simulator_seed",
        "layout_id",
        "style_id",
        "obj_instance_split",
    ):
        assert key not in public[0]
    assert public[0]["task_uid"] == private[0]["task_uid"]


def test_env_payload_carries_envelope_scenario_and_budget(tmp_path: Path) -> None:
    _prepare(tmp_path)

    examples = read_prepared("robocasa_test", "v1", tmp_path / "prepared", split="train")
    example = examples[0]
    assert example.grader_id == "environment_success"
    assert example.env_payload == {
        "benchmark": "robocasa",
        "environment_version": _ENVIRONMENT_VERSION,
        "source_revision": _ROBOCASA_SHA,
        "suite": "atomic_seen",
        "task_name": "CoffeeSetupMug",
        "obj_instance_split": "pretrain",
        "task_order_index": 0,
        "task_index": 0,
        "scenario_index": 0,
        "scenario_generator_seed": 42,
        "layout_id": 2,
        "style_id": 5,
        "simulator_seed": 42,
        "max_episode_steps": 120,
    }
    # Mapped fields never duplicate into extra — env_payload is the single
    # owner of the scenario; extra only records how the source row looked.
    assert example.extra == {
        "source_suite_key": "suite",
        "source_fields": sorted(
            {
                "id",
                "suite",
                "instruction",
                "horizon",
                "task_name",
                "layout_id",
                "style_id",
                "obj_instance_split",
                "simulator_seed",
            }
        ),
    }
    assert example.group_id == "atomic_seen"
    # The verbatim transport must be pinned on a row whose values differ from
    # the first row's, or a validate-then-hardcode regression passes (#256
    # lesson): the composite row (another suite's build) carries seed 44 and
    # the 2400-step budget.
    _prepare(tmp_path, dataset_name="robocasa_composite", suite="composite_unseen")
    composite_rows = read_prepared("robocasa_composite", "v1", tmp_path / "prepared", split="train")
    assert len(composite_rows) == 1
    composite = composite_rows[0]
    assert composite.statement == "arrange the bread basket on the dining counter"
    assert composite.env_payload["simulator_seed"] == 44
    assert composite.env_payload["max_episode_steps"] == 2400


def test_suite_filter_selects_only_requested_rows(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path, dataset_name="robocasa_unseen", suite="composite_unseen")

    public = read_records(prepared.public_splits["train"])
    assert len(public) == 1
    assert public[0]["statement"] == "arrange the bread basket on the dining counter"


def test_unknown_suite_in_request_is_refused(tmp_path: Path) -> None:
    source = _write_snapshot(tmp_path / "snapshot.jsonl")
    with pytest.raises(ValueError, match="suite"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="pretrain300",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


def test_snapshot_without_requested_suite_is_rejected(tmp_path: Path) -> None:
    source = _write_snapshot(tmp_path / "snapshot.jsonl")
    with pytest.raises(ValueError, match="composite_seen"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="composite_seen",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


def test_build_is_deterministic(tmp_path: Path) -> None:
    snapshot = _write_snapshot(tmp_path / "snapshot.jsonl")
    first = prepare(
        environment_version=_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        dataset_name="robocasa_det",
        data_source=str(snapshot),
        output_root=tmp_path / "a",
        output_format=OutputFormat.JSONL,
    )
    second = prepare(
        environment_version=_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        dataset_name="robocasa_det",
        data_source=str(snapshot),
        output_root=tmp_path / "b",
        output_format=OutputFormat.JSONL,
    )
    for split in first.public_splits:
        assert first.public_splits[split].read_bytes() == second.public_splits[split].read_bytes()
        assert first.private_splits[split].read_bytes() == second.private_splits[split].read_bytes()


def test_malformed_rows_fail_with_actionable_errors(tmp_path: Path) -> None:
    complete = {
        "suite": "atomic_seen",
        "layout_id": 1,
        "style_id": 1,
        "obj_instance_split": "pretrain",
        "simulator_seed": 1,
        "horizon": 100,
    }
    bad_rows = [
        {"task_name": "T", **complete},  # no id, no instruction -> ValueError
        {"id": "x-000", "instruction": "do it", **complete},  # no task_name
        {"id": "x-001", "task_name": "T", **complete},  # no instruction
        # empty task_name slips past nothing else
        {"id": "x-002", "task_name": "  ", "instruction": "do it", **complete},
        # a row prepared for another suite must not leak into this build
        {
            "id": "x-suite",
            "task_name": "T",
            "instruction": "do it",
            "suite": "composite_seen",
            "layout_id": 1,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": 1,
            "horizon": 100,
        },
        # an object-pool tag outside the official splits silently changes the
        # evaluated distribution; refuse it here
        {
            "id": "x-split",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": 1,
            "style_id": 1,
            "obj_instance_split": "everything",
            "simulator_seed": 1,
            "horizon": 100,
        },
        # layout id 0 breaks robocasa's registry with a cryptic KeyError
        {
            "id": "T-003",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": 0,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": 1,
            "horizon": 100,
        },
        # fractional ids truncate silently if not refused
        {
            "id": "T-004",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": 1.5,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": 1,
            "horizon": 100,
        },
        # booleans pass int() as 1; refuse them like prepare_aime does
        {
            "id": "T-005",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": True,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": 1,
            "horizon": 100,
        },
        # a negative scenario seed is not a seed the runtime accepts
        {
            "id": "T-010",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": 1,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": -1,
            "horizon": 100,
        },
        # without the budget the termination contract falls back to the
        # env-wide default; a row that cannot set it fails the build
        {
            "id": "T-006",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": 1,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": 1,
        },
        # and a fake budget (zero, boolean, fractional) must not reach the
        # execution payload either
        {
            "id": "T-007",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": 1,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": 1,
            "horizon": 0,
        },
        {
            "id": "T-008",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": 1,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": 1,
            "horizon": True,
        },
        {
            "id": "T-009",
            "task_name": "T",
            "instruction": "do it",
            "suite": "atomic_seen",
            "layout_id": 1,
            "style_id": 1,
            "obj_instance_split": "pretrain",
            "simulator_seed": 1,
            "horizon": 1.5,
        },
    ]
    source = tmp_path / "bad.jsonl"
    # The sidecar stays valid across the rewritten rows; each row must fail
    # on its own content, not on missing provenance.
    _write_sidecar(source.with_suffix(".meta.json"))
    for row in bad_rows:
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            prepare(
                environment_version=_ENVIRONMENT_VERSION,
                suite="atomic_seen",
                source_revision=_ROBOCASA_SHA,
                dataset_name="robocasa_bad",
                data_source=str(source),
                output_root=tmp_path / "prepared",
                output_format=OutputFormat.JSONL,
            )


def test_empty_snapshot_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "empty.jsonl"
    source.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            dataset_name="robocasa_empty",
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


def test_missing_snapshot_names_the_regeneration_command(tmp_path: Path) -> None:
    """Without the committed sweep the failure teaches the operator the fix."""

    with pytest.raises(FileNotFoundError, match="generate_robocasa_snapshot"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            dataset_name="robocasa_missing",
            data_source=str(tmp_path / "absent.jsonl"),
            output_root=tmp_path / "prepared",
        )


def test_environment_version_and_suite_are_required() -> None:
    with pytest.raises(TypeError, match="environment_version"):
        prepare(output_root=Path("/tmp/never"))


def test_blank_environment_version_is_refused(tmp_path: Path) -> None:
    source = _write_snapshot(tmp_path / "snapshot.jsonl")
    with pytest.raises(ValueError, match="non-empty"):
        prepare(
            environment_version="   ",
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


def test_reuse_refuses_a_build_from_another_environment_version(tmp_path: Path) -> None:
    """Two checkouts must not silently share one build directory.

    ``environment_version`` rides in ``build_options`` (#256 follow-up), so
    the shared ``build_id`` separates the two datasets and core's own reuse
    check refuses the mismatch. A ``refresh`` rebuild under the new version
    gets its own id instead of overwriting the first dataset's identity —
    the residue the interim row-reading guard could not cover. The second
    identity comes from its own snapshot+sidecar pair, since a sidecar now
    binds the version a snapshot may be published under.
    """

    snapshot = str(_write_snapshot(tmp_path / "snapshot.jsonl"))
    other_checkout = str(
        _write_snapshot(tmp_path / "other-checkout.jsonl", robosuite_commit=_ALT_ROBOSUITE_SHA)
    )
    first = prepare(
        environment_version=_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        dataset_name="robocasa_reuse",
        data_source=snapshot,
        output_root=tmp_path / "prepared",
        output_format=OutputFormat.JSONL,
    )

    with pytest.raises(ValueError, match="different spec"):
        prepare(
            environment_version=_ALT_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            dataset_name="robocasa_reuse",
            data_source=other_checkout,
            output_root=tmp_path / "prepared",
            output_format=OutputFormat.JSONL,
        )

    # The stored rows are untouched, and the same version still reuses.
    again = prepare(
        environment_version=_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        dataset_name="robocasa_reuse",
        data_source=snapshot,
        output_root=tmp_path / "prepared",
        output_format=OutputFormat.JSONL,
    )
    assert again.build_id == first.build_id
    stored = read_prepared("robocasa_reuse", "v1", tmp_path / "prepared", split="train")
    assert {example.env_payload["environment_version"] for example in stored} == {
        _ENVIRONMENT_VERSION
    }

    # Refresh under the other version rebuilds under its own build id, so
    # downstream artifacts can tell the two datasets apart.
    refreshed = prepare(
        environment_version=_ALT_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        dataset_name="robocasa_reuse",
        data_source=other_checkout,
        output_root=tmp_path / "prepared",
        output_format=OutputFormat.JSONL,
        if_exists="refresh",
    )
    assert refreshed.build_id != first.build_id
    rebuilt = read_prepared("robocasa_reuse", "v1", tmp_path / "prepared", split="train")
    assert {example.env_payload["environment_version"] for example in rebuilt} == {
        _ALT_ENVIRONMENT_VERSION
    }


def test_reuse_refuses_a_build_from_another_source_revision(tmp_path: Path) -> None:
    """``source_revision`` changes every row, so it rides in build_options;
    without it a REUSE would silently return a dataset recorded under
    another revision (the prepare_libero contract). The other revision comes
    with its own sidecar-pinned snapshot: a claimed revision the rows were
    not generated on is refused even earlier, by the provenance cross-check.
    """

    snapshot = str(_write_snapshot(tmp_path / "snapshot.jsonl"))
    alt_robocasa = "e" * 40
    other_checkout = str(
        _write_snapshot(tmp_path / "other-checkout.jsonl", robocasa_commit=alt_robocasa)
    )
    first = prepare(
        environment_version=_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        dataset_name="robocasa_revision",
        data_source=snapshot,
        output_root=tmp_path / "prepared",
        output_format=OutputFormat.JSONL,
    )
    with pytest.raises(ValueError, match="different spec"):
        prepare(
            environment_version=f"robocasa-{alt_robocasa}+robosuite-{_ROBOSUITE_SHA}",
            suite="atomic_seen",
            source_revision=alt_robocasa,
            dataset_name="robocasa_revision",
            data_source=other_checkout,
            output_root=tmp_path / "prepared",
            output_format=OutputFormat.JSONL,
        )
    assert first.build_id is not None


def test_refresh_rewrites_the_rows_for_the_new_environment_version(tmp_path: Path) -> None:
    """``refresh`` is the caller stating the intent the guard refuses to guess."""

    snapshot = str(_write_snapshot(tmp_path / "snapshot.jsonl"))
    other_checkout = str(
        _write_snapshot(tmp_path / "other-checkout.jsonl", robosuite_commit=_ALT_ROBOSUITE_SHA)
    )
    prepare(
        environment_version=_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        dataset_name="robocasa_refresh",
        data_source=snapshot,
        output_root=tmp_path / "prepared",
        output_format=OutputFormat.JSONL,
    )
    prepare(
        environment_version=_ALT_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        dataset_name="robocasa_refresh",
        data_source=other_checkout,
        output_root=tmp_path / "prepared",
        output_format=OutputFormat.JSONL,
        if_exists="refresh",
    )

    stored = read_prepared("robocasa_refresh", "v1", tmp_path / "prepared", split="train")
    assert {example.env_payload["environment_version"] for example in stored} == {
        _ALT_ENVIRONMENT_VERSION
    }


def test_default_dataset_name_declares_the_suite(tmp_path: Path) -> None:
    prepared = prepare(
        environment_version=_ENVIRONMENT_VERSION,
        suite="atomic_seen",
        source_revision=_ROBOCASA_SHA,
        data_source=str(_write_snapshot(tmp_path / "snapshot.jsonl")),
        output_root=tmp_path / "prepared",
        output_format=OutputFormat.JSONL,
    )

    manifest = read_manifest(prepared.manifest_path)
    assert manifest.dataset_name == "robocasa365_atomic_seen"


# --- provenance binding (PR #434 review) ------------------------------------
#
# The preparer publishes the caller-claimed identity into every prepared row,
# and the evaluation planner later trusts that claim via benchmark_revision.
# These tests pin the other half of the contract: the claim must agree with
# the checkouts the snapshot's sidecar actually measured, or preparation
# refuses (data generated on an arbitrary runtime must not pass as the
# official one).


def test_prepare_requires_the_snapshot_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "snapshot.jsonl"
    source.write_text("".join(f"{json.dumps(row)}\n" for row in _ROWS), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="sidecar"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


def test_prepare_rejects_a_sidecar_pinned_to_another_robocasa_checkout(
    tmp_path: Path,
) -> None:
    """The reviewer's regression: rows generated on another robocasa
    checkout must not be publishable under the official profile revision.
    """

    source = _write_snapshot(tmp_path / "snapshot.jsonl", robocasa_commit="e" * 40)

    with pytest.raises(ValueError, match="measured robocasa commit"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


def test_prepare_rejects_a_sidecar_pinned_to_another_robosuite_checkout(
    tmp_path: Path,
) -> None:
    source = _write_snapshot(tmp_path / "snapshot.jsonl", robosuite_commit=_ALT_ROBOSUITE_SHA)

    with pytest.raises(ValueError, match="claims robosuite commit"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


@pytest.mark.parametrize("pin", ["unresolved", "1.0.1+921c9a5", "1.0.1", ""])
def test_prepare_rejects_a_sidecar_without_a_full_commit_sha(tmp_path: Path, pin: str) -> None:
    """Only a full 40-character sha identifies a checkout unambiguously;
    short, unresolved, and version-only pins cannot be cross-checked.
    """

    source = _write_snapshot(tmp_path / "snapshot.jsonl")
    sidecar = source.with_suffix(".meta.json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["upstream_pins"]["robocasa"] = pin
    sidecar.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="full 40-character commit SHA"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


@pytest.mark.parametrize(
    ("environment_version", "source_revision"),
    [
        ("robocasa-921c9a5+robosuite-5ce6643", _ROBOCASA_SHA),
        (_ENVIRONMENT_VERSION, "921c9a5"),
        ("robocasa-921c9a5+robosuite-5ce6643", "921c9a5"),
    ],
)
def test_prepare_rejects_short_shas_in_the_requested_identity(
    tmp_path: Path, environment_version: str, source_revision: str
) -> None:
    source = _write_snapshot(tmp_path / "snapshot.jsonl")

    with pytest.raises(ValueError, match="40-character"):
        prepare(
            environment_version=environment_version,
            suite="atomic_seen",
            source_revision=source_revision,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


@pytest.mark.parametrize("sidecar_body", ["{not json", '"a string"', '{"protocol": {}}'])
def test_prepare_rejects_a_malformed_sidecar(tmp_path: Path, sidecar_body: str) -> None:
    source = _write_snapshot(tmp_path / "snapshot.jsonl")
    source.with_suffix(".meta.json").write_text(sidecar_body, encoding="utf-8")

    with pytest.raises(ValueError, match="sidecar"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )


@pytest.mark.parametrize("version", [None, 1, 3, "2", 2.0, True])
def test_prepare_rejects_unsupported_snapshot_protocol_before_building(
    tmp_path: Path, version: object
) -> None:
    source = _write_snapshot(tmp_path / "snapshot.jsonl")
    sidecar = source.with_suffix(".meta.json")
    meta = json.loads(sidecar.read_text())
    if version is None:
        meta["protocol"].pop("version")
    else:
        meta["protocol"]["version"] = version
    sidecar.write_text(json.dumps(meta))

    with pytest.raises(ValueError, match=r"protocol.version.*regenerate"):
        prepare(
            environment_version=_ENVIRONMENT_VERSION,
            suite="atomic_seen",
            source_revision=_ROBOCASA_SHA,
            data_source=str(source),
            output_root=tmp_path / "prepared",
        )
    assert not (tmp_path / "prepared").exists()
