"""Strict configuration resolution for unified external Math benchmark runs."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.workflows.config import ConfigError, compose_config_mapping
from examples.math.registry import BENCHMARKS

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_PATH_OPTIONS = frozenset({"upstream_root", "data_dir", "generation_file"})


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """One resolved benchmark evaluation request, before catalog selection."""

    benchmark: str
    verifier: str
    tasks: Mapping[str, object] | None
    repeats_per_task: int
    run_config: Path
    model: str | None
    output_root: Path
    verifier_options: dict[str, Any]


def resolve_config(args: argparse.Namespace) -> EvaluationConfig:
    """Resolve YAML and explicit CLI overrides into one validated request."""

    config_arg = getattr(args, "config", None)
    source = Path(config_arg).expanduser().resolve() if config_arg is not None else None
    base_dir = source.parent if source is not None else Path.cwd().resolve()
    raw = compose_config_mapping(source) if source is not None else {}
    parsed = _parse_document(raw, base_dir=base_dir, required=source is not None)

    yaml_benchmark = parsed.get("benchmark")
    cli_benchmark = getattr(args, "benchmark", None)
    benchmark = cli_benchmark if cli_benchmark is not None else yaml_benchmark
    if benchmark is None:
        raise ConfigError("evaluation.benchmark is required (or pass --benchmark)")
    if not isinstance(benchmark, str) or benchmark not in BENCHMARKS:
        raise ConfigError(
            f"evaluation.benchmark must be one of {sorted(BENCHMARKS)}, got {benchmark!r}"
        )
    spec = BENCHMARKS[benchmark]

    benchmark_changed = yaml_benchmark is not None and benchmark != yaml_benchmark
    old_spec = BENCHMARKS.get(yaml_benchmark) if isinstance(yaml_benchmark, str) else None
    cli_tasks = _cli_tasks(args)
    if benchmark_changed and cli_tasks is None and parsed.get("tasks") is not None:
        raise ConfigError(
            "--benchmark cannot reuse evaluation.tasks from a different YAML benchmark; "
            "select tasks explicitly on the command line"
        )
    yaml_verifier_options = parsed.get("verifier_options", {})
    if benchmark_changed and yaml_verifier_options:
        raise ConfigError(
            "--benchmark cannot reuse evaluation.verifier_options from a different "
            "YAML benchmark; remove those options or use a matching benchmark"
        )

    yaml_verifier = parsed.get("verifier")
    cli_verifier = getattr(args, "verifier", None)
    if cli_verifier is not None:
        verifier = cli_verifier
    elif benchmark_changed and (
        yaml_verifier is None or (old_spec is not None and yaml_verifier == old_spec.verifier_name)
    ):
        verifier = spec.verifier_name
    else:
        verifier = yaml_verifier or spec.verifier_name
    if verifier != spec.verifier_name:
        raise ConfigError(
            f"verifier {verifier!r} is incompatible with benchmark {benchmark!r}; "
            f"expected {spec.verifier_name!r}"
        )

    yaml_run_config = parsed.get("run_config")
    cli_run_config = getattr(args, "run_config", None)
    if cli_run_config is not None:
        run_config = _resolve_path(cli_run_config, Path.cwd(), "--run-config")
    elif benchmark_changed:
        if yaml_run_config is None or (
            old_spec is not None and yaml_run_config == old_spec.config_path
        ):
            run_config = spec.config_path
        else:
            raise ConfigError(
                "--benchmark cannot reuse a custom run.config from a different YAML "
                "benchmark; pass --run-config explicitly for the selected benchmark"
            )
    else:
        run_config = yaml_run_config or spec.config_path
    recipe_owner = next(
        (name for name, candidate in BENCHMARKS.items() if candidate.config_path == run_config),
        None,
    )
    if recipe_owner is not None and recipe_owner != benchmark:
        raise ConfigError(
            f"run.config {run_config} belongs to benchmark {recipe_owner!r}, not {benchmark!r}"
        )

    tasks = cli_tasks if cli_tasks is not None else parsed.get("tasks")
    repeats = getattr(args, "repeats", None)
    if repeats is None:
        repeats = parsed.get("repeats_per_task", 1)
    repeats = _positive_int(repeats, "evaluation.repeats_per_task")

    model = getattr(args, "model", None)
    if model is None:
        model = parsed.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ConfigError("run.model must be a non-empty string or null")

    output_arg = getattr(args, "output_root", None)
    if output_arg is not None:
        output_root = _resolve_path(output_arg, Path.cwd(), "--output-root")
    else:
        output_root = parsed.get("output_root") or (
            REPOSITORY_ROOT / "runs" / "math" / "evaluations"
        )

    verifier_options = dict(yaml_verifier_options)
    return EvaluationConfig(
        benchmark=benchmark,
        verifier=verifier,
        tasks=tasks,
        repeats_per_task=repeats,
        run_config=run_config,
        model=None if model is None else model.strip(),
        output_root=output_root,
        verifier_options=verifier_options,
    )


def _parse_document(raw: Mapping[str, Any], *, base_dir: Path, required: bool) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ConfigError("evaluation config root must be a mapping")
    _reject_unknown(raw, {"version", "evaluation", "run"}, "evaluation config")
    if not raw:
        return {}
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ConfigError("evaluation config version must be 1")

    evaluation = _mapping(raw.get("evaluation"), "evaluation")
    _reject_unknown(
        evaluation,
        {
            "benchmark",
            "verifier",
            "tasks",
            "repeats_per_task",
            "verifier_options",
        },
        "evaluation",
    )
    run = _mapping(raw.get("run", {}), "run")
    _reject_unknown(run, {"config", "model", "output_root"}, "run")

    result: dict[str, Any] = {}
    benchmark = evaluation.get("benchmark")
    if benchmark is not None:
        if not isinstance(benchmark, str) or not benchmark.strip():
            raise ConfigError("evaluation.benchmark must be a non-empty string")
        result["benchmark"] = benchmark.strip()
    elif required:
        raise ConfigError("evaluation.benchmark is required")

    verifier = evaluation.get("verifier")
    if verifier is not None:
        if not isinstance(verifier, str) or not verifier.strip():
            raise ConfigError("evaluation.verifier must be a non-empty string")
        result["verifier"] = verifier.strip()
    if "tasks" in evaluation:
        result["tasks"] = _parse_tasks(evaluation["tasks"])
    if "repeats_per_task" in evaluation:
        result["repeats_per_task"] = _positive_int(
            evaluation["repeats_per_task"], "evaluation.repeats_per_task"
        )
    options = evaluation.get("verifier_options", {})
    options = _mapping(options, "evaluation.verifier_options")
    result["verifier_options"] = _resolve_option_paths(options, base_dir)

    if "config" in run:
        result["run_config"] = _resolve_path(run["config"], base_dir, "run.config")
    if "model" in run:
        model = run["model"]
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ConfigError("run.model must be a non-empty string or null")
        result["model"] = model
    if "output_root" in run:
        result["output_root"] = _resolve_path(run["output_root"], base_dir, "run.output_root")
    return result


def _parse_tasks(value: object) -> dict[str, object]:
    raw = _mapping(value, "evaluation.tasks")
    _reject_unknown(raw, {"mode", "ids", "official_ids"}, "evaluation.tasks")
    mode = raw.get("mode")
    if not isinstance(mode, str) or mode not in {"subset", "all"}:
        raise ConfigError("evaluation.tasks.mode must be 'subset' or 'all'")
    present = [name for name in ("ids", "official_ids") if name in raw]
    if mode == "all":
        if present:
            raise ConfigError("evaluation.tasks mode 'all' cannot include ids or official_ids")
        return {"mode": "all"}
    if len(present) != 1:
        raise ConfigError(
            "evaluation.tasks mode 'subset' requires exactly one of ids or official_ids"
        )
    name = present[0]
    values = _sequence(raw[name], f"evaluation.tasks.{name}")
    if not values:
        raise ConfigError(f"evaluation.tasks.{name} must not be empty")
    checked: list[Any] = []
    if name == "ids":
        for index, item in enumerate(values):
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ConfigError(f"evaluation.tasks.ids[{index}] must be a non-negative integer")
            checked.append(item)
    else:
        for index, item in enumerate(values):
            if not isinstance(item, str) or not item.strip():
                raise ConfigError(
                    f"evaluation.tasks.official_ids[{index}] must be a non-empty string"
                )
            checked.append(item.strip())
    if len(set(checked)) != len(checked):
        raise ConfigError(f"evaluation.tasks.{name} contains duplicate values")
    return {"mode": "subset", name: checked}


def _cli_tasks(args: argparse.Namespace) -> dict[str, object] | None:
    choices = [
        ("ids", getattr(args, "task_ids", None)),
        ("official_ids", getattr(args, "official_task_ids", None)),
        ("all", True if getattr(args, "all_tasks", False) else None),
    ]
    selected = [(name, value) for name, value in choices if value is not None]
    if len(selected) > 1:
        raise ConfigError("--task-ids, --official-task-ids, and --all-tasks are mutually exclusive")
    if not selected:
        return None
    name, value = selected[0]
    if name == "all":
        return {"mode": "all"}
    return _parse_tasks({"mode": "subset", name: value})


def _resolve_option_paths(options: Mapping[str, Any], base_dir: Path) -> dict[str, Any]:
    resolved = dict(options)
    for name in _PATH_OPTIONS.intersection(resolved):
        resolved[name] = str(_resolve_path(resolved[name], base_dir, f"verifier_options.{name}"))
    return resolved


def _resolve_path(value: object, base_dir: Path, where: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError(f"{where} must be a non-empty path")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base_dir / path).resolve()


def _positive_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{where} must be a positive integer")
    return value


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise ConfigError(f"{where} keys must be strings")
    return value


def _sequence(value: object, where: str) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{where} must be a list")
    return list(value)


def _reject_unknown(raw: Mapping[str, Any], allowed: set[str], where: str) -> None:
    if any(not isinstance(key, str) for key in raw):
        raise ConfigError(f"{where} keys must be strings")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"{where} contains unknown keys: {unknown}")


__all__ = ["EvaluationConfig", "resolve_config"]
