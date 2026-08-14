"""Prepared dataset store: determinism, the public/private split, and validation."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import pytest
from pydantic import ValidationError

from alphaapollo.data_preprocess import (
    GradingSpec,
    Lineage,
    PreparedTask,
    PrivateGroundTruth,
    PublicInput,
    TabularBenchmark,
    TaskIdentity,
    build_tasks,
    dataset_dir,
    default_root,
    has_errors,
    list_sources,
    open_dataset,
    read_manifest,
    read_prepared,
    read_private,
    read_public,
    validate_dataset_dir,
    validate_tasks,
    write_dataset,
)
from alphaapollo.data_preprocess.identity import canonical_json, sha256_hex, task_uid
from alphaapollo.data_preprocess.persist import store
from alphaapollo.data_preprocess.persist.store import MANIFEST_FILE, PRIVATE_FILE, PUBLIC_FILE
from alphaapollo.data_preprocess.records import PUBLIC_FIELDS, private_task_from_row, public_row

SOURCE_IDS = ("aime2024_30", "aime2025_30", "aime2026_30")
# Snapshots that still carry their own `id`/`url`/`year` columns.
LEGACY_SNAPSHOT_SOURCES = {
    "aime2024_30": "alphaapollo.data_preprocess.benchmarks.aime.snapshots",
    "aime2026_30": "alphaapollo.data_preprocess.benchmarks.aime.snapshots",
}
ARTIFACT_FILES = (PUBLIC_FILE, PRIVATE_FILE, MANIFEST_FILE)


@pytest.mark.parametrize("year", (2024, 2026))
def test_workflow_evaluation_snapshot_matches_canonical_copy(year: int) -> None:
    filename = f"aime{year}_30.jsonl"
    canonical = (
        resources.files("alphaapollo.data_preprocess.benchmarks.aime.snapshots")
        .joinpath(filename)
        .read_bytes()
    )
    compatibility = (
        resources.files("alphaapollo.workflows.evaluation.data").joinpath(filename).read_bytes()
    )

    assert compatibility == canonical


def _make_task(**overrides) -> PreparedTask:
    base = {
        "identity": TaskIdentity(
            task_uid=task_uid("demo", "1"),
            source_id="demo",
            source_record_id="1",
            source_order=0,
            split="test",
        ),
        "public": PublicInput(statement="What is 1 + 1?"),
        "private": PrivateGroundTruth(answer="2", answer_type="integer"),
        "grading": GradingSpec(grader_id="integer_answer", answer_space={"kind": "integer"}),
        "lineage": Lineage(
            source_uri="https://example.invalid/1",
            source_revision="rev",
            dataset_license="unverified",
            raw_digest="deadbeef",
            builder_version="v",
        ),
    }
    return PreparedTask(**{**base, **overrides})


@pytest.mark.parametrize("source_id", SOURCE_IDS)
def test_readers_agree_whether_or_not_the_dataset_was_written(
    source_id: str, tmp_path: Path
) -> None:
    """Build outputs are not committed, so the in-memory path must match the written one."""

    write_dataset(source_id, tmp_path)
    assert read_public(source_id) == read_public(source_id, root=tmp_path)
    assert read_private(source_id) == read_private(source_id, root=tmp_path)
    assert read_prepared(source_id) == read_prepared(source_id, root=tmp_path)


def test_reading_an_explicit_root_never_falls_back_to_an_in_memory_build(tmp_path: Path) -> None:
    """A caller naming a root wants that root, not a silent rebuild of something else."""

    with pytest.raises(FileNotFoundError):
        read_public("aime2026_30", root=tmp_path)


@pytest.mark.parametrize("source_id", SOURCE_IDS)
def test_build_is_byte_deterministic(source_id: str, tmp_path: Path) -> None:
    first = write_dataset(source_id, tmp_path / "a")
    second = write_dataset(source_id, tmp_path / "b")
    for name in ARTIFACT_FILES:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


@pytest.mark.parametrize("source_id", SOURCE_IDS)
def test_public_face_carries_no_gold_and_no_extra_keys(source_id: str) -> None:
    public = {task.identity.task_uid: task for task in read_public(source_id)}
    private = read_private(source_id)
    assert set(public) == set(private)
    for uid, task in public.items():
        # The guarantee is about the persisted row, so assert on the row projection.
        row = public_row(read_prepared(source_id)[task.identity.source_order])
        assert set(row) <= PUBLIC_FIELDS
        gold = private[uid].private.answer
        assert all(str(value).strip() != gold for value in row.values())
        assert task.public.statement.strip() != gold


@pytest.mark.parametrize("source_id", SOURCE_IDS)
def test_provenance_url_is_not_model_visible(source_id: str) -> None:
    """AoPS and MathArena pages publish the answer, so a URL in a prompt is a leak."""

    for task in read_prepared(source_id):
        assert not any("http" in str(value) for value in public_row(task).values())
    private = read_private(source_id).values()
    assert all(record.lineage.source_uri.startswith("http") for record in private)


@pytest.mark.parametrize("source_id", SOURCE_IDS)
def test_uid_is_stable_and_not_content_derived(source_id: str) -> None:
    for task in read_prepared(source_id):
        assert task.identity.task_uid == task_uid(source_id, task.identity.source_record_id)
        assert task.private.answer not in task.identity.task_uid


@pytest.mark.parametrize("source_id", SOURCE_IDS)
def test_records_keep_source_order(source_id: str) -> None:
    """`evaluation.limit` takes a prefix, so hash ordering would change the subset."""

    orders = [task.identity.source_order for task in read_public(source_id)]
    assert orders == list(range(len(orders)))


@pytest.mark.parametrize("source_id", SOURCE_IDS)
def test_written_dataset_validates(source_id: str, tmp_path: Path) -> None:
    # Warnings are allowed: a 3-digit answer can legitimately occur in problem text.
    assert not has_errors(validate_tasks(build_tasks(source_id)))
    write_dataset(source_id, tmp_path)
    assert validate_dataset_dir(source_id, root=tmp_path) == []
    manifest = read_manifest(source_id, root=tmp_path)
    assert manifest["counts"]["total"] == len(read_public(source_id)) == 30
    assert MANIFEST_FILE not in manifest["files"]


def test_validate_rejects_answer_outside_declared_space() -> None:
    task = _make_task(
        private=PrivateGroundTruth(answer="1000", answer_type="integer"),
        grading=GradingSpec(
            grader_id="integer_answer", answer_space={"kind": "integer", "min": 0, "max": 999}
        ),
    )
    issues = validate_tasks([task])
    assert any(i.kind == "malformed" and "above declared max" in i.message for i in issues)


def test_validate_rejects_duplicate_uid() -> None:
    issues = validate_tasks([_make_task(), _make_task()])
    assert any(i.kind == "duplicate" and i.level == "error" for i in issues)


def test_validate_rejects_a_public_field_equal_to_the_answer() -> None:
    issues = validate_tasks([_make_task(public=PublicInput(statement="2"))])
    assert any(i.kind == "leaking" and i.level == "error" for i in issues)


def test_validate_sees_every_model_visible_field_not_just_the_statement() -> None:
    """`prompt` and `constraints` reach a prompt as directly as `statement` does."""

    for public in (
        PublicInput(statement="What is 1 + 1?", prompt="Hint: the answer is 2."),
        PublicInput(statement="What is 1 + 1?", constraints=("recall that 2 is prime",)),
    ):
        issues = [i for i in validate_tasks([_make_task(public=public)]) if i.kind == "leaking"]
        assert issues, public
        assert any("prompt" in i.message or "constraints" in i.message for i in issues)


def test_validate_rejects_a_solution_leaked_into_the_public_face() -> None:
    task = _make_task(
        private=PrivateGroundTruth(
            answer="2", answer_type="integer", reference_solution="add one to one"
        ),
        public=PublicInput(statement="Show your work: add one to one"),
    )
    issues = validate_tasks([task])
    assert any(i.level == "error" and "solution" in i.message for i in issues)


def test_validate_warns_when_the_answer_appears_in_the_statement() -> None:
    issues = validate_tasks([_make_task(public=PublicInput(statement="Show that 2 is prime."))])
    leaks = [i for i in issues if i.kind == "leaking"]
    assert leaks and all(i.level == "warning" for i in leaks)


def test_validate_rejects_non_serializable_payload() -> None:
    task = _make_task(
        private=PrivateGroundTruth(
            answer="2", answer_type="integer", env_payload={"score": float("nan")}
        )
    )
    assert any(i.kind == "non_serializable" for i in validate_tasks([task]))


def test_validate_detects_a_desynchronised_private_file(tmp_path: Path) -> None:
    target = write_dataset("aime2026_30", tmp_path)
    lines = (target / PRIVATE_FILE).read_text("utf-8").splitlines()
    (target / PRIVATE_FILE).write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    issues = validate_dataset_dir("aime2026_30", root=tmp_path)
    assert any("digest does not match" in i.message for i in issues)
    assert any("uid sets differ" in i.message for i in issues)


def test_registry_lists_every_prepared_source() -> None:
    assert set(list_sources()) == set(SOURCE_IDS)


@pytest.mark.parametrize("source_id", sorted(LEGACY_SNAPSHOT_SOURCES))
def test_prepared_records_reproduce_the_raw_snapshot(source_id: str) -> None:
    """Conversion is lossless and order-preserving against the file it reads."""

    raw_text = (
        resources.files(LEGACY_SNAPSHOT_SOURCES[source_id])
        .joinpath(f"{source_id}.jsonl")
        .read_text(encoding="utf-8")
    )
    raw = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    tasks = read_prepared(source_id)
    assert len(tasks) == len(raw)
    for task, record in zip(tasks, raw, strict=True):
        assert task.identity.source_record_id == record["id"]
        assert task.public.statement == record["problem"]
        assert task.private.answer == record["answer"]
        assert task.private.extra["year"] == record["year"]
        assert task.lineage.source_uri == record["url"]


def test_aime2025_maps_an_upstream_schema_without_new_code() -> None:
    """MathArena ships `problem_idx`/`problem_type` and no url or year column."""

    raw_text = (
        resources.files("alphaapollo.data_preprocess.benchmarks.aime.snapshots")
        .joinpath("aime2025_30.jsonl")
        .read_text(encoding="utf-8")
    )
    raw = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    tasks = read_prepared("aime2025_30")

    assert len(tasks) == len(raw) == 30
    for task, record in zip(tasks, raw, strict=True):
        assert task.identity.source_record_id == str(record["problem_idx"])
        assert task.public.statement == record["problem"]
        assert task.private.answer == str(record["answer"])
        # Unmapped upstream column survives; the missing year is supplied as a constant.
        assert task.private.extra == {"problem_type": record["problem_type"], "year": "2025"}
        assert task.lineage.source_uri == "https://huggingface.co/datasets/MathArena/aime_2025"
        assert 0 <= int(task.private.answer) <= 999


def test_dataset_dir_fails_loudly_on_an_empty_root(tmp_path: Path) -> None:
    """Build outputs are not committed, so an empty root is an error, not a fallback."""

    with pytest.raises(FileNotFoundError):
        dataset_dir("aime2026_30", root=tmp_path)
    written = write_dataset("aime2026_30", tmp_path)
    assert dataset_dir("aime2026_30", root=tmp_path) == written


def test_latest_version_is_numeric_not_lexical(tmp_path: Path) -> None:
    """Lexical order picks v2 over v10 and silently serves an older dataset."""

    for version in ("v1", "v2", "v10"):
        write_dataset("aime2026_30", tmp_path, version=version)
    assert dataset_dir("aime2026_30", root=tmp_path).name == "v10"


@pytest.mark.parametrize("bad", ["..", "a/b", ""])
def test_path_segments_cannot_escape_the_root(bad: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="single path segment"):
        write_dataset("aime2026_30", tmp_path, version=bad)


def test_write_dataset_refuses_tasks_from_another_source(tmp_path: Path) -> None:
    """The manifest labels the directory, so a foreign task would be mislabelled."""

    tasks = list(read_prepared("aime2026_30"))
    with pytest.raises(ValueError, match="cannot be written as source"):
        write_dataset("aime2024_30", tmp_path, tasks=tasks)


def test_records_reject_unknown_fields() -> None:
    """The persisted schema is a contract, so schema drift must not ride along."""

    with pytest.raises(ValidationError, match="extra_forbidden"):
        PublicInput(statement="q", hint="the answer is 2")


def test_editing_a_written_file_fails_the_reader_not_just_the_checker(tmp_path: Path) -> None:
    """Validation that only runs when asked is validation nobody runs."""

    target = write_dataset("aime2026_30", tmp_path)
    rows = [json.loads(line) for line in (target / PRIVATE_FILE).read_text("utf-8").splitlines()]
    rows[0]["answer"] = "999999"
    (target / PRIVATE_FILE).write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match its manifest digest"):
        open_dataset("aime2026_30", root=tmp_path).prepared()


def test_reading_reruns_the_writers_contract_not_just_the_digest(tmp_path: Path) -> None:
    """A digest proves a file was not edited afterwards, not that it was ever valid.

    Updating a record and its manifest together defeats integrity checking, so the
    reader has to re-apply the same semantic validation the writer ran.
    """

    target = write_dataset("aime2026_30", tmp_path)
    rows = [json.loads(line) for line in (target / PRIVATE_FILE).read_text("utf-8").splitlines()]
    rows[0]["answer"] = "1000"  # outside the declared [0, 999] answer space
    _rewrite_payload(target, PRIVATE_FILE, [canonical_json(row) for row in rows])

    with pytest.raises(ValueError, match="fails validation"):
        open_dataset("aime2026_30", root=tmp_path).prepared()


def test_write_refuses_a_record_validation_rejects(tmp_path: Path) -> None:
    """Writing and reading enforce one contract, so bad data never reaches disk."""

    task = read_prepared("aime2026_30")[0]
    outside = task.model_copy(
        update={"private": PrivateGroundTruth(answer="100000", answer_type="integer")}
    )
    with pytest.raises(ValueError, match="refusing to write"):
        write_dataset("aime2026_30", tmp_path, tasks=[outside])


def test_persisted_rows_reject_unknown_and_missing_fields(tmp_path: Path) -> None:
    """Silently dropping an unknown key would bypass the models' `extra=\"forbid\"`."""

    target = write_dataset("aime2026_30", tmp_path)
    row = json.loads((target / PRIVATE_FILE).read_text("utf-8").splitlines()[0])

    with pytest.raises(ValueError, match="unknown fields"):
        private_task_from_row({**row, "injected_field": "drift"})
    with pytest.raises(ValueError, match="missing fields"):
        private_task_from_row({k: v for k, v in row.items() if k != "answer_type"})


def _rewrite_payload(target: Path, filename: str, lines: list[str]) -> None:
    """Replace a payload file and re-stamp its digest.

    Without this the manifest check fires first, and the test would never reach the
    invariant it is actually about.
    """

    text = "\n".join(lines) + "\n"
    (target / filename).write_text(text, encoding="utf-8")
    manifest = json.loads((target / MANIFEST_FILE).read_text("utf-8"))
    manifest["files"][filename] = sha256_hex(text)
    (target / MANIFEST_FILE).write_text(canonical_json(manifest) + "\n", encoding="utf-8")


def test_join_fails_closed_when_a_public_record_has_no_ground_truth(tmp_path: Path) -> None:
    """Joining by row position would pair a statement with someone else's answer."""

    target = write_dataset("aime2026_30", tmp_path)
    rows = (target / PRIVATE_FILE).read_text("utf-8").splitlines()
    _rewrite_payload(target, PRIVATE_FILE, rows[:-1])

    with pytest.raises(ValueError, match="public and private disagree"):
        open_dataset("aime2026_30", root=tmp_path).prepared()


def test_a_repeated_task_uid_is_rejected_rather_than_silently_deduplicated(
    tmp_path: Path,
) -> None:
    target = write_dataset("aime2026_30", tmp_path)
    rows = (target / PUBLIC_FILE).read_text("utf-8").splitlines()
    _rewrite_payload(target, PUBLIC_FILE, [*rows, rows[0]])

    with pytest.raises(ValueError, match="duplicate task_uid"):
        open_dataset("aime2026_30", root=tmp_path).public()


def test_answer_type_must_be_gradable_in_the_declared_space() -> None:
    """`answer_type` describes the reference; `answer_space` describes what grading
    accepts. They are separate concepts but cannot contradict each other."""

    task = _make_task(
        private=PrivateGroundTruth(answer="2", answer_type="text"),
        grading=GradingSpec(grader_id="integer_answer", answer_space={"kind": "integer"}),
    )
    issues = validate_tasks([task])
    assert any("cannot be graded in" in i.message for i in issues)


def test_lineage_separates_dataset_terms_from_content_ownership() -> None:
    """MathArena's dataset licence is not the MAA's licence for the problems."""

    for record in read_private("aime2025_30").values():
        assert record.lineage.dataset_license == "CC-BY-NC-SA-4.0"
        assert record.lineage.original_content_owner == "MAA AMC"
        assert record.lineage.original_content_license == "unverified"


def test_handle_caches_and_keeps_gold_behind_a_separate_call() -> None:
    dataset = open_dataset("aime2026_30")
    assert dataset.public() is dataset.public()
    assert dataset.private() is not None
    # The public half exposes no attribute that could carry an answer.
    assert not hasattr(dataset.public()[0], "private")
    assert set(dataset.private()) == {task.identity.task_uid for task in dataset.public()}


def test_handle_rejoins_the_two_halves_into_prepared_tasks() -> None:
    dataset = open_dataset("aime2025_30")
    joined = dataset.prepared()
    assert [task.identity for task in joined] == [task.identity for task in dataset.public()]
    assert [task.private for task in joined] == [
        dataset.private()[task.identity.task_uid].private for task in joined
    ]


def test_in_memory_handle_has_no_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A manifest describes written files, so an unbuilt dataset must not fake one."""

    monkeypatch.setattr(store, "default_root", lambda: tmp_path)
    with pytest.raises(FileNotFoundError, match="no written dataset"):
        open_dataset("aime2026_30").manifest()


def test_handle_reports_whether_it_is_backed_by_a_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(store, "default_root", lambda: tmp_path / "empty")
    assert open_dataset("aime2026_30").written_dir() is None
    written = write_dataset("aime2026_30", tmp_path)
    assert open_dataset("aime2026_30", root=tmp_path).written_dir() == written


def test_a_new_benchmark_needs_only_a_source_entry(tmp_path: Path) -> None:
    """The generality claim, exercised: different field names, no new loader code."""

    raw = tmp_path / "toy.jsonl"
    records = [
        {"qid": "a", "question": "2+2?", "label": "4", "topic": "arith", "note": "keep me"},
        {"qid": "b", "question": "3+3?", "label": "6", "topic": "arith", "note": "keep me too"},
    ]
    raw.write_text("".join(f"{json.dumps(r)}\n" for r in records), encoding="utf-8")

    source = TabularBenchmark(
        source_id="toy",
        raw_path=str(raw),
        source_uri="https://example.invalid/toy",
        source_revision="rev-1",
        dataset_license="CC0-1.0",
        answer_space={"kind": "integer", "min": 0, "max": 10},
        statement_field="question",
        answer_field="label",
        record_id_field="qid",
        group_field="topic",
    )
    tasks = list(source.iter_tasks())

    assert validate_tasks(tasks) == []
    assert [t.public.statement for t in tasks] == ["2+2?", "3+3?"]
    assert [t.private.answer for t in tasks] == ["4", "6"]
    assert [t.identity.group_id for t in tasks] == ["arith", "arith"]
    # Unmapped raw fields survive on the private side, so the conversion is lossless.
    assert [t.private.extra for t in tasks] == [{"note": "keep me"}, {"note": "keep me too"}]

    out = tmp_path / "out"
    write_dataset("toy", out, tasks=tasks)
    assert validate_dataset_dir("toy", root=out) == []
    assert all(set(public_row(task)) <= PUBLIC_FIELDS for task in tasks)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"raw_path": "a.jsonl", "raw_package": "pkg", "raw_filename": "a.jsonl"},
    ],
)
def test_source_requires_exactly_one_raw_location(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        TabularBenchmark(
            source_id="toy",
            source_uri="https://example.invalid/toy",
            source_revision="rev",
            dataset_license="CC0-1.0",
            answer_space={"kind": "integer"},
            **kwargs,
        )


@pytest.mark.parametrize("field", ["id", "problem", "answer"])
def test_null_required_source_values_fail_closed(field: str, tmp_path: Path) -> None:
    raw = tmp_path / "null-required.jsonl"
    record = {"id": "1", "problem": "What is 1 + 1?", "answer": 2}
    record[field] = None
    raw.write_text(f"{json.dumps(record)}\n", encoding="utf-8")
    source = TabularBenchmark(
        source_id="null_required",
        raw_path=str(raw),
        source_uri="local:test",
        source_revision="test",
        dataset_license="test-only",
        answer_space={"kind": "integer", "min": 0, "max": 999},
    )

    with pytest.raises(ValueError, match=rf"required field {field!r}"):
        list(source.iter_tasks())


def test_default_root_is_writable_user_data_and_can_be_redirected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("ALPHAAPOLLO_DATA_DIR", raising=False)
    assert default_root() == (Path.home() / ".alphaapollo" / "data_preprocess").resolve()

    configured = tmp_path / "prepared-data"
    monkeypatch.setenv("ALPHAAPOLLO_DATA_DIR", str(configured))

    assert default_root() == configured.resolve()
