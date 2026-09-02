"""Load one self-contained AlphaLoop optimization recipe."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from alphaapollo.workflows.config import (
    RunConfig,
    compose_config_mapping,
    parse_run_config,
)

_FIELDS = {
    "version",
    "mutable_role",
    "output_directory",
    "tasks",
    "run",
    "alphaapollo",
}
_TASK_FIELDS = {"task_id", "problem", "gold"}


@dataclass(frozen=True, slots=True)
class AlphaLoopTask:
    """One public optimization task shared by Workflow and TextOpt."""

    task_id: str
    problem: str
    gold: str

    def __post_init__(self) -> None:
        for name in ("task_id", "problem", "gold"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"tasks[].{name} must be a non-empty string")

    def dataset_row(self) -> dict[str, str]:
        return {"task_id": self.task_id, "question": self.problem}


@dataclass(frozen=True, slots=True)
class AlphaLoopConfig:
    """Validated single-file composition for one prompt-optimization run."""

    source: Path
    run_config: RunConfig
    tasks: tuple[AlphaLoopTask, ...]
    mutable_role: str
    output_directory: Path
    version: int = 1

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError("AlphaLoop config version must be 1")
        if not isinstance(self.source, Path):
            raise TypeError("source must be a Path")
        if not isinstance(self.run_config, RunConfig):
            raise TypeError("run_config must be a RunConfig")
        if not self.tasks or any(not isinstance(task, AlphaLoopTask) for task in self.tasks):
            raise ValueError("tasks must contain at least one AlphaLoopTask")
        if len({task.task_id for task in self.tasks}) != len(self.tasks):
            raise ValueError("tasks contains duplicate task_id values")
        if len({task.problem for task in self.tasks}) != len(self.tasks):
            raise ValueError("tasks contains duplicate problem values")
        if not isinstance(self.mutable_role, str) or not self.mutable_role.strip():
            raise ValueError("mutable_role must be non-empty")
        if not isinstance(self.output_directory, Path):
            raise TypeError("output_directory must be a Path")


def load_config(path: str | Path) -> AlphaLoopConfig:
    """Load one file and validate its embedded Workflow, tasks, and TextOpt block."""

    source = Path(path).resolve()
    raw = compose_config_mapping(source)
    unknown = sorted(set(raw) - _FIELDS)
    if unknown:
        raise ValueError(f"unknown AlphaLoop config fields: {unknown}")
    missing = sorted(_FIELDS - set(raw))
    if missing:
        raise ValueError(f"missing AlphaLoop config fields: {missing}")

    version = raw["version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise TypeError("version must be an integer")
    mutable_role = raw["mutable_role"]
    if not isinstance(mutable_role, str):
        raise TypeError("mutable_role must be a string")
    output_directory = _path(raw["output_directory"], source, "output_directory")
    tasks = _tasks(raw["tasks"])
    run = raw["run"]
    if not isinstance(run, Mapping):
        raise TypeError("run must be a mapping")
    forbidden = sorted({"dataset", "output"}.intersection(run))
    if forbidden:
        raise ValueError(f"run fields are owned by AlphaLoop and must be omitted: {forbidden}")
    run_mapping = dict(run)
    run_mapping["dataset"] = {
        "path": str(output_directory / "inputs.jsonl"),
        "format": "jsonl",
        "input_key": "question",
        "id_key": "task_id",
        "metadata_keys": [],
    }
    run_mapping["output"] = {
        "directory": str(output_directory / "workflow"),
        "format": "jsonl",
    }
    run_config = parse_run_config(run_mapping, base_dir=source.parent)
    return AlphaLoopConfig(
        source=source,
        run_config=run_config,
        tasks=tasks,
        mutable_role=mutable_role,
        output_directory=output_directory,
        version=version,
    )


def with_output_directory(config: AlphaLoopConfig, directory: Path) -> AlphaLoopConfig:
    """Rebind every AlphaLoop-owned output path as one unit."""

    resolved = directory.resolve()
    run_config = replace(
        config.run_config,
        dataset=replace(config.run_config.dataset, path=resolved / "inputs.jsonl"),
        output=replace(config.run_config.output, directory=resolved / "workflow"),
    )
    return replace(config, run_config=run_config, output_directory=resolved)


def _tasks(value: object) -> tuple[AlphaLoopTask, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError("tasks must be a non-empty sequence")
    tasks: list[AlphaLoopTask] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(f"tasks[{index}] must be a mapping")
        unknown = sorted(set(item) - _TASK_FIELDS)
        missing = sorted(_TASK_FIELDS - set(item))
        if unknown:
            raise ValueError(f"unknown tasks[{index}] fields: {unknown}")
        if missing:
            raise ValueError(f"missing tasks[{index}] fields: {missing}")
        tasks.append(
            AlphaLoopTask(
                task_id=item["task_id"],
                problem=item["problem"],
                gold=item["gold"],
            )
        )
    return tuple(tasks)


def _path(value: object, source: Path, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path")
    path = Path(value)
    return (source.parent / path).resolve() if not path.is_absolute() else path.resolve()


__all__ = ["AlphaLoopConfig", "AlphaLoopTask", "load_config", "with_output_directory"]
