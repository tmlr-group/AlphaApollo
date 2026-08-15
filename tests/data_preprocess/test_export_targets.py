"""Export registry: one driver, several targets, no target-specific branches."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, ClassVar

import pytest

from alphaapollo.data_preprocess import read_prepared
from alphaapollo.data_preprocess.export import (
    AIME_ALPHAAPOLLO_COLUMNS,
    TARGETS,
    AimeAlphaApolloTarget,
    ExportTarget,
    SftTarget,
    VerlTarget,
    build_target,
    list_targets,
    target_options,
    write_jsonl,
)
from alphaapollo.data_preprocess.records import (
    GradingSpec,
    Lineage,
    PreparedTask,
    PrivateGroundTruth,
    PublicInput,
    TaskIdentity,
)

SYSTEM_PROMPT = "Solve the problem."


def _task(record_id: str, *, answer: str, solution: str) -> PreparedTask:
    return PreparedTask(
        identity=TaskIdentity(
            task_uid=f"uid-{record_id}",
            source_id="demo",
            source_record_id=record_id,
            source_order=int(record_id),
            split="test",
        ),
        public=PublicInput(statement=f"statement {record_id}"),
        private=PrivateGroundTruth(
            answer=answer, answer_type="integer", reference_solution=solution
        ),
        grading=GradingSpec(grader_id="integer_answer", answer_space={"kind": "integer"}),
        lineage=Lineage(
            source_uri="https://example.invalid/1",
            source_revision="rev",
            dataset_license="unverified",
            raw_digest="deadbeef",
            builder_version="v",
        ),
    )


def test_registry_lists_every_target() -> None:
    assert set(list_targets()) == {"verl", "sft", "aime_alphaapollo"}


def test_a_preset_target_takes_no_options() -> None:
    """The tag names one fixed schema; assembling it field by field is the coupling
    this package removes."""

    assert target_options("aime_alphaapollo") == ()
    with pytest.raises(ValueError, match="does not accept"):
        build_target("aime_alphaapollo", statement_field="problem")


def test_aime_alphaapollo_emits_its_declared_columns_in_order() -> None:
    rows = AimeAlphaApolloTarget().rows(read_prepared("aime2026_30"))
    assert len(rows) == 30
    for row in rows:
        assert tuple(row) == AIME_ALPHAAPOLLO_COLUMNS


def test_aime_alphaapollo_reproduces_the_shipped_snapshot(tmp_path: Path) -> None:
    """Byte equality is what proves the conversion through prepared records is lossless."""

    for source_id in ("aime2024_30", "aime2026_30"):
        target = AimeAlphaApolloTarget()
        written = target.write(
            target.rows(read_prepared(source_id)), tmp_path / f"{source_id}.jsonl"
        )
        original = (
            resources.files("alphaapollo.data_preprocess.benchmarks.aime.snapshots")
            .joinpath(f"{source_id}.jsonl")
            .read_bytes()
        )
        assert written.read_bytes() == original, source_id


def test_build_target_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown export target"):
        build_target("tensorflow", system_prompt=SYSTEM_PROMPT)


def test_each_target_declares_its_own_options() -> None:
    """A prompt is verl's and sft's business, not a property of exporting."""

    verl = {spec.name: spec.required for spec in target_options("verl")}
    assert set(verl) >= {"system_prompt", "user_template", "ability"}
    # Nothing is required: preprocessing records what a source ships and renders the
    # rest from a template, so an export never demands an instruction from the caller.
    assert not any(verl.values())


def test_a_target_without_options_still_works(tmp_path: Path) -> None:
    """Adding a target that needs no prompt must not require touching the driver."""

    @dataclass(frozen=True, slots=True)
    class CountTarget:
        target_id: ClassVar[str] = "count"
        file_suffix: ClassVar[str] = ".jsonl"
        emits_private: ClassVar[bool] = False

        def rows(self, tasks: Iterable[PreparedTask]) -> list[dict[str, Any]]:
            return [{"count": len(list(tasks))}]

        def write(self, rows, destination: Path) -> Path:
            return write_jsonl(rows, destination)

    TARGETS["count"] = CountTarget
    try:
        assert target_options("count") == ()
        target = build_target("count")
        assert isinstance(target, ExportTarget)
        rows = target.rows([_task("0", answer="1", solution="s")])
        assert target.write(rows, tmp_path / "count.jsonl").exists()

        with pytest.raises(ValueError, match="does not accept"):
            build_target("count", system_prompt=SYSTEM_PROMPT)
    finally:
        del TARGETS["count"]


@pytest.mark.parametrize("target_id", sorted(list_targets()))
def test_every_target_satisfies_the_protocol(target_id: str, tmp_path: Path) -> None:
    """One driver has to work for all targets, or the abstraction earns nothing."""

    # Built from what the target declares, so a preset with no options works unchanged.
    declared = {spec.name for spec in target_options(target_id)}
    options = {"system_prompt": SYSTEM_PROMPT} if "system_prompt" in declared else {}
    target = build_target(target_id, **options)
    assert isinstance(target, ExportTarget)

    tasks = [_task("0", answer="1", solution="because."), _task("1", answer="2", solution="so.")]
    rows = target.rows(tasks)
    assert rows

    destination = tmp_path / f"out{target.file_suffix}"
    if target.file_suffix == ".parquet":
        pytest.importorskip("pyarrow")
    written = target.write(rows, destination)
    assert written.exists() and written == destination


def test_targets_disagree_about_shape_which_is_why_they_are_separate() -> None:
    tasks = [_task("0", answer="1", solution="because.")]
    verl = VerlTarget(system_prompt=SYSTEM_PROMPT).rows(tasks)[0]
    sft = SftTarget(system_prompt=SYSTEM_PROMPT).rows(tasks)[0]
    assert set(verl) != set(sft)
    assert "reward_model" in verl and "messages" in sft


def test_sft_drops_tasks_without_a_reference_solution() -> None:
    """Training on a bare answer teaches guessing, so an unsolved task is skipped."""

    tasks = [_task("0", answer="1", solution=""), _task("1", answer="2", solution="derivation")]
    rows = SftTarget(system_prompt=SYSTEM_PROMPT).rows(tasks)
    assert [row["task_uid"] for row in rows] == ["uid-1"]
    assert rows[0]["messages"][-1] == {"role": "assistant", "content": "derivation"}


def test_sft_writes_one_json_object_per_line(tmp_path: Path) -> None:
    rows = SftTarget(system_prompt=SYSTEM_PROMPT).rows(
        [_task("0", answer="1", solution="derivation")]
    )
    written = SftTarget(system_prompt=SYSTEM_PROMPT).write(rows, tmp_path / "sft.jsonl")
    lines = written.read_text("utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["messages"][0]["content"] == SYSTEM_PROMPT


def test_no_target_puts_the_answer_in_a_prompt() -> None:
    """The property the whole public/private split exists to keep."""

    tasks = read_prepared("aime2026_30")
    for target in (VerlTarget(system_prompt=SYSTEM_PROMPT), SftTarget(system_prompt=SYSTEM_PROMPT)):
        for row, task in zip(target.rows(tasks), tasks, strict=False):
            messages = row.get("prompt") or row["messages"]
            visible = " ".join(m["content"] for m in messages if m["role"] != "assistant")
            assert task.private.answer not in visible.split()


def test_a_source_supplied_prompt_is_emitted_verbatim() -> None:
    """Preprocessing records what upstream ships; it does not re-render it."""

    task = _task("0", answer="1", solution="derivation")
    carried = task.model_copy(
        update={"public": task.public.model_copy(update={"prompt": "UPSTREAM PROMPT"})}
    )

    verl = VerlTarget(user_template="ignored {statement}").rows([carried])[0]
    assert [m["content"] for m in verl["prompt"]] == ["UPSTREAM PROMPT"]

    sft = SftTarget(user_template="ignored {statement}").rows([carried])[0]
    assert sft["messages"][0] == {"role": "user", "content": "UPSTREAM PROMPT"}


def test_without_a_source_prompt_the_template_renders_one() -> None:
    task = _task("0", answer="1", solution="derivation")
    row = VerlTarget(user_template="Q: {statement}").rows([task])[0]
    assert row["prompt"] == [{"role": "user", "content": "Q: statement 0"}]


def test_an_unset_system_prompt_adds_no_system_message() -> None:
    """An instruction the data never had must not be invented at export time."""

    task = _task("0", answer="1", solution="derivation")
    for row in (VerlTarget().rows([task])[0], SftTarget().rows([task])[0]):
        messages = row.get("prompt") or row["messages"]
        assert all(message["role"] != "system" for message in messages)


def test_shared_prompt_ref_is_reused_and_recorded_by_training_exports() -> None:
    task = _task("0", answer="1", solution="derivation")

    verl = VerlTarget(prompt_ref="roles.model_default").rows([task])[0]
    assert verl["prompt"] == [{"role": "user", "content": "statement 0"}]
    assert verl["extra_info"]["prompt_ref"] == "roles.model_default"
    assert verl["extra_info"]["prompt_version"] == 1

    sft = SftTarget(prompt_ref="roles.problem_analyst").rows([task])[0]
    assert sft["prompt_ref"] == "roles.problem_analyst"
    assert sft["prompt_version"] == 1
    assert [message["role"] for message in sft["messages"]] == [
        "system",
        "user",
        "assistant",
    ]


def test_source_prompt_is_input_to_a_shared_resource_instead_of_overriding_it() -> None:
    task = _task("0", answer="1", solution="derivation")
    task = task.model_copy(
        update={"public": task.public.model_copy(update={"prompt": "source-owned prompt"})}
    )

    row = SftTarget(prompt_ref="roles.problem_analyst").rows([task])[0]

    assert row["messages"][1]["content"] == "Public problem:\nsource-owned prompt"
    assert row["prompt_ref"] == "roles.problem_analyst"


def test_source_prompt_does_not_bypass_unavailable_resource_variables() -> None:
    task = _task("0", answer="1", solution="derivation")
    task = task.model_copy(
        update={"public": task.public.model_copy(update={"prompt": "source-owned prompt"})}
    )

    with pytest.raises(ValueError, match="variables unavailable.*candidate"):
        VerlTarget(prompt_ref="roles.proposer").rows([task])


def test_prompt_ref_preserves_the_verl_target_positional_constructor() -> None:
    target = VerlTarget("system", "Q: {statement}", "math", "rule")

    assert target.ability == "math"
    assert target.reward_style == "rule"
    assert target.prompt_ref is None


def test_export_rejects_ambiguous_inline_and_referenced_prompts() -> None:
    task = _task("0", answer="1", solution="derivation")

    with pytest.raises(ValueError, match="cannot be combined"):
        VerlTarget(
            prompt_ref="roles.model_default",
            system_prompt="inline",
        ).rows([task])
