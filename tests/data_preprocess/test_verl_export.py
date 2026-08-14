"""verl export: column contract, prompt ownership, and gold isolation."""

from __future__ import annotations

import json

import pytest

from alphaapollo.data_preprocess import read_prepared
from alphaapollo.data_preprocess.export import VERL_COLUMNS, to_verl_row, to_verl_rows

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def _rows(source_id: str = "aime2026_30") -> list[dict]:
    return to_verl_rows(read_prepared(source_id), system_prompt=SYSTEM_PROMPT)


def test_rows_carry_exactly_the_verl_columns() -> None:
    for row in _rows():
        assert tuple(row) == VERL_COLUMNS


def test_a_source_supplied_prompt_changes_the_recorded_digest() -> None:
    """A digest that ignores the effective prompt identifies the wrong thing."""

    task = read_prepared("aime2026_30")[0]
    variants = [
        task.model_copy(update={"public": task.public.model_copy(update={"prompt": text})})
        for text in ("PROMPT A", "PROMPT B")
    ]
    rendered = [to_verl_row(v)["prompt"][0]["content"] for v in variants]
    digests = [to_verl_row(v)["extra_info"]["prompt_digest"] for v in variants]
    assert rendered[0] != rendered[1]
    assert digests[0] != digests[1]


def test_an_unused_template_does_not_move_the_digest() -> None:
    """A source prompt overrides the template, so the template never took part."""

    task = read_prepared("aime2026_30")[0]
    carried = task.model_copy(update={"public": task.public.model_copy(update={"prompt": "FIXED"})})
    first = to_verl_row(carried, user_template="{statement}")
    second = to_verl_row(carried, user_template="Q: {statement}")
    assert first["prompt"] == second["prompt"]
    assert first["extra_info"]["prompt_digest"] == second["extra_info"]["prompt_digest"]
    """A system prompt is an experiment variable, so it must not be baked into data."""

    task = read_prepared("aime2026_30")[0]
    first = to_verl_row(task, system_prompt="A")
    second = to_verl_row(task, system_prompt="B")
    assert first["prompt"][0]["content"] == "A"
    assert second["prompt"][0]["content"] == "B"
    # Only the rendered prompt and its provenance digest differ, so re-prompting needs
    # no rebuild while the row still records which instruction produced it.
    volatile = {"prompt_digest"}
    assert {k: v for k, v in first["extra_info"].items() if k not in volatile} == {
        k: v for k, v in second["extra_info"].items() if k not in volatile
    }
    assert first["extra_info"]["prompt_digest"] != (second["extra_info"]["prompt_digest"])
    assert first["reward_model"] == second["reward_model"]


def test_user_template_can_wrap_the_statement() -> None:
    task = read_prepared("aime2026_30")[0]
    row = to_verl_row(task, system_prompt=SYSTEM_PROMPT, user_template="Q: {statement}\nA:")
    assert row["prompt"][1]["content"].startswith("Q: ")
    assert row["prompt"][1]["content"].endswith("\nA:")


def test_gold_reaches_the_reward_side_and_never_the_prompt() -> None:
    for task, row in zip(read_prepared("aime2026_30"), _rows(), strict=True):
        gold = task.private.answer
        assert row["reward_model"]["ground_truth"] == gold
        assert row["env_kwargs"]["ground_truth"] == gold
        rendered = json.dumps(row["prompt"], ensure_ascii=False)
        assert f'"{gold}"' not in rendered


def test_ability_defaults_to_the_declared_domain() -> None:
    row = to_verl_row(read_prepared("aime2026_30")[0], system_prompt=SYSTEM_PROMPT)
    assert row["ability"] == "math"
    override = to_verl_row(
        read_prepared("aime2026_30")[0], system_prompt=SYSTEM_PROMPT, ability="reasoning"
    )
    assert override["ability"] == "reasoning"


def test_extra_info_keeps_task_identity_for_joining_back() -> None:
    for task, row in zip(read_prepared("aime2025_30"), _rows("aime2025_30"), strict=True):
        info = row["extra_info"]
        assert info["task_uid"] == task.identity.task_uid
        assert info["index"] == task.identity.source_order
        assert info["split"] == task.identity.split
        assert info["data_source"] == "aime2025_30"


def test_metadata_carries_unmapped_source_columns() -> None:
    row = to_verl_row(read_prepared("aime2025_30")[0], system_prompt=SYSTEM_PROMPT)
    assert json.loads(row["metadata"])["year"] == "2025"


def test_parquet_round_trip_preserves_rows() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from alphaapollo.data_preprocess.export import write_verl_parquet

    rows = _rows("aime2025_30")
    destination = pytest.importorskip("tempfile")
    with destination.TemporaryDirectory() as tmp:
        path = write_verl_parquet(rows, __import__("pathlib").Path(tmp) / "train.parquet")
        restored = pq.read_table(path).to_pylist()
    assert [row["extra_info"]["task_uid"] for row in restored] == [
        row["extra_info"]["task_uid"] for row in rows
    ]
