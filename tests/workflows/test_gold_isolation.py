"""The gold answer must never reach the process that runs the model.

`ScoredTask` carries the gold. It is bound *after* execution is planned and is
only ever read by the scorer -- except in one place: `scoring.run_cell` builds a
`WorkflowInput` out of it when no public input was injected. These tests pin
that seam, because nothing in the type system prevents a future field from
carrying gold across it.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.workflows import data as data_module
from alphaapollo.workflows import scoring as scoring_module
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.data import align_public_inputs_with_private_gold
from alphaapollo.workflows.records import ScoredTask, WorkflowInput

_GOLD = "31337"


def _prepared(tmp_path: Path) -> Path:
    """Build a two-row dataset whose gold is a string found nowhere else."""

    import json

    from alphaapollo.data_preprocess.prepare_aime import prepare as prepare_aime

    source = tmp_path / "aime.jsonl"
    source.write_text(
        "".join(
            json.dumps({"problem_idx": index, "problem": f"Problem {index}?", "answer": answer})
            + "\n"
            for index, answer in ((1, 313), (2, 62))
        ),
        encoding="utf-8",
    )
    prepare_aime(
        data_source=str(source),
        dataset_name="isolation",
        output_root=tmp_path / "prepared",
        revision=None,
        splits=("test",),
        output_format="jsonl",
    )
    return tmp_path / "prepared"


def _config(tmp_path: Path, root: Path) -> object:
    public = root / "isolation" / "v1" / "public" / "test.jsonl"
    return parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "isolation",
                "roles": [{"id": "solver", "target": "solver", "system_prompt": "Solve."}],
                "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
                "entry_step": "solve",
                "transitions": [],
            },
            "dataset": {
                "path": str(public),
                "format": "jsonl",
                "split": "test",
                "input_key": "statement",
                "id_key": "task_uid",
            },
            "runtimes": {
                "solver": {
                    "type": "alphaapollo",
                    "options": {
                        "backend": {"type": "fake", "options": {"text": "x"}},
                        "model": "offline",
                        "sampling": {"temperature": 0.0, "max_tokens": 8},
                        "max_turns": 1,
                    },
                }
            },
            "verifiers": {},
            "environment": {"type": "text_only", "options": {}},
            "output": {"directory": str(tmp_path / "out")},
            "scoring": {
                "dataset_root": str(root),
                "source_id": "isolation",
                "version": "v1",
            },
        }
    )


def test_binding_keeps_public_text_and_drops_the_private_source(tmp_path: Path) -> None:
    """The rebuilt task must carry the public statement, not the private one.

    They are equal here by construction, but the rebuild is what guarantees the
    fallback in `run_cell` can only surface public text.
    """

    root = _prepared(tmp_path)
    config = _config(tmp_path, root)
    inputs = data_module.load_prepared_inputs(config)

    aligned = align_public_inputs_with_private_gold(config, inputs)

    assert len(aligned) == 2
    for task, item in aligned:
        assert task.problem == item.problem
        assert task.url == "", "private source_uri must not survive into the scored task"
        assert task.gold_answer


def test_no_gold_reaches_a_workflow_input_built_from_a_scored_task() -> None:
    """`run_cell`'s fallback constructs the model's input from the gold-bearing task."""

    task = ScoredTask(id="p1", problem="Compute 1+1.", gold_answer=_GOLD, year="2026", url="")
    workflow_input = WorkflowInput(
        input_id="s0",
        problem=task.problem,
        metadata={"problem_id": task.id, "year": task.year},
    )

    serialized = repr(workflow_input)
    assert _GOLD not in serialized
    assert "gold" not in {key.lower() for key in workflow_input.metadata}


def test_the_fallback_reads_only_fields_the_binding_made_public() -> None:
    """Guard the seam itself, not one instance of it.

    A new field added to this metadata would silently widen what reaches the
    model. Whitelisting the attribute names read from the scored task makes that
    addition fail here first, where the reason is written down.
    """

    source = inspect.getsource(scoring_module.run_cell)
    start = source.index("workflow_input = (")
    end = source.index(")", source.index("metadata=", start))
    fallback = source[start:end]

    read_attributes = {
        line.split("cell.problem.")[1].split(",")[0].split(")")[0].strip()
        for line in fallback.splitlines()
        if "cell.problem." in line
    }

    assert read_attributes <= {"problem", "id", "year"}, (
        f"run_cell reads {sorted(read_attributes)} from the gold-bearing ScoredTask; "
        "only fields restricted to public content by align_public_inputs_with_private_gold "
        "may cross into a WorkflowInput"
    )
    assert "gold_answer" not in read_attributes


def test_scoring_is_refused_without_a_prepared_private_projection(tmp_path: Path) -> None:
    root = _prepared(tmp_path)
    config = _config(tmp_path, root)
    inputs = data_module.load_prepared_inputs(config)
    without_scoring = replace(config, scoring=None)

    with pytest.raises(ConfigError, match="requires a private prepared dataset"):
        align_public_inputs_with_private_gold(without_scoring, inputs)
