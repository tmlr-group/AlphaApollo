# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Evaluation-owned configuration adapter for canonical Workflow runs.

The evaluator adds only matrix policy (benchmark, conditions, samples, and
scheduling) to :class:`alphaapollo.workflows.config.RunConfig`.  Runtime,
Verifier, Environment, topology, and output resource contracts remain owned by
``alphaapollo.workflows``.

Legacy Reasoning evaluation recipes are rejected at this boundary.  Issue #184
requires callers to migrate to the canonical ``RunConfig`` in the same refactor
and explicitly rules out a temporary compatibility configuration language.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from alphaapollo.workflows.config import (
    ConfigError,
    OutputConfig,
    ResourceConfig,
    RunConfig,
    parse_run_config,
    read_config_mapping,
)

__all__ = [
    "EvaluationConfigError",
    "EvaluationMatrix",
    "EvaluationRunConfig",
    "coerce_config",
    "config_digest",
    "evaluation_condition",
    "parse_config",
    "read_config_mapping",
    "run_config_for_cell",
]


class EvaluationConfigError(ConfigError):
    """An evaluation recipe cannot be represented without semantic loss."""


# Sweep knobs owned by this runner. ``evaluation`` stays the RunConfig pointer at
# the prepared build, so the two blocks never contend for one key again.
_MATRIX_KEYS = frozenset({"dataset", "conditions", "k", "seed_base", "limit", "concurrency"})


@dataclass(frozen=True, slots=True)
class EvaluationMatrix:
    """Evaluation-only matrix and scheduling policy."""

    dataset: str = "aime2024_30"
    conditions: tuple[str, ...] = ("no_tool",)
    k: int = 1
    seed_base: int = 0
    limit: int | None = None
    concurrency: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise EvaluationConfigError("evaluation.dataset must be a non-empty string")
        if isinstance(self.conditions, (str, bytes)) or not isinstance(self.conditions, Sequence):
            raise EvaluationConfigError("evaluation.conditions must be a sequence")
        conditions = tuple(self.conditions)
        if not conditions or any(
            not isinstance(condition, str) or not condition.strip() for condition in conditions
        ):
            raise EvaluationConfigError("evaluation.conditions must contain non-empty strings")
        if len(set(conditions)) != len(conditions):
            raise EvaluationConfigError("evaluation.conditions contains duplicates")
        object.__setattr__(self, "conditions", conditions)
        _positive_int(self.k, "evaluation.k")
        _int(self.seed_base, "evaluation.seed_base")
        if self.limit is not None:
            _non_negative_int(self.limit, "evaluation.limit")
        _positive_int(self.concurrency, "evaluation.concurrency")


@dataclass(frozen=True, slots=True)
class EvaluationRunConfig:
    """A canonical Workflow recipe plus evaluation application policy."""

    run: RunConfig
    evaluation: EvaluationMatrix

    def __post_init__(self) -> None:
        if not isinstance(self.run, RunConfig):
            raise TypeError("run must be a RunConfig")
        if not isinstance(self.evaluation, EvaluationMatrix):
            raise TypeError("evaluation must be an EvaluationMatrix")

    @property
    def output_dir(self) -> str:
        return str(self.run.output.directory)


def parse_config(
    raw: Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> EvaluationRunConfig:
    """Parse a canonical run recipe with an optional evaluation matrix.

    Two neighbouring blocks describe different things and are kept apart:
    ``evaluation`` is the ``RunConfig`` pointer at the prepared build that owns
    the private gold, and ``matrix`` is this runner's own sweep policy
    (conditions, k, seeds, sharding).  Only ``matrix`` is consumed here; the rest
    of the mapping, ``evaluation`` included, is parsed as an ordinary
    ``RunConfig`` so both CLIs read one recipe the same way.

    Legacy Reasoning recipes are deliberately rejected.  Issue #184 requires
    in-repository callers to migrate in the same refactor and explicitly rules
    out a compatibility shim; attempting to compile the old solver/verifier/tool
    records here would also silently change ensemble voting, tool grants, and
    Lean-specific solver behavior.
    """

    if not isinstance(raw, Mapping):
        raise EvaluationConfigError("config root must be a mapping")
    mapping = dict(raw)
    root = Path.cwd() if base_dir is None else Path(base_dir)
    canonical_markers = {"runtimes", "verifiers", "environment", "output", "dataset"}
    if not canonical_markers.intersection(mapping):
        raise EvaluationConfigError(
            "legacy Reasoning evaluation recipes are unsupported; provide a canonical "
            "RunConfig (workflow, dataset, runtimes, verifiers, environment, output) "
            "with an optional evaluation block"
        )
    matrix_raw = mapping.pop("matrix", None)
    _reject_matrix_keys_under_evaluation(mapping.get("evaluation"))
    _reject_in_loop_grading(mapping.get("environment"))
    try:
        run = parse_run_config(mapping, base_dir=root)
    except ConfigError as exc:
        raise EvaluationConfigError(str(exc)) from exc
    default_dataset = (
        run.evaluation.source_id
        if run.evaluation is not None
        else _dataset_name_from_path(run.dataset.path)
    )
    evaluation = _parse_evaluation(matrix_raw, default_dataset=default_dataset)
    return EvaluationRunConfig(run=run, evaluation=evaluation)


def _reject_in_loop_grading(environment: Any) -> None:
    """Refuse an Environment that grades inside the episode.

    ``environment.options.grader_id`` makes the Environment produce reward from
    the gold answer, which means gold must be handed to the process running the
    model. That is correct for RL training and fatal here: evaluation's whole
    guarantee is that the public projection reaches the model and the private one
    reaches only the scorer. Accepting the option and quietly withholding gold
    would be worse -- the config would look honoured while silently doing
    nothing -- so this fails loudly instead.
    """

    if not isinstance(environment, Mapping):
        return
    options = environment.get("options")
    if isinstance(options, Mapping) and options.get("grader_id") is not None:
        raise EvaluationConfigError(
            "environment.options.grader_id grades inside the episode, which would put "
            "gold answers in the model's process; evaluation scores out of loop, so "
            "remove it here and keep it for training configs"
        )


def _reject_matrix_keys_under_evaluation(value: Any) -> None:
    """Fail loudly when sweep knobs are still written under ``evaluation``.

    The two blocks used to share one key, which silently left the prepared-data
    pointer unset for this CLI. A misplaced knob must name its new home rather
    than be dropped.
    """

    if not isinstance(value, Mapping):
        return
    misplaced = sorted(set(value) & _MATRIX_KEYS)
    if misplaced:
        raise EvaluationConfigError(
            f"evaluation matrix keys {misplaced} belong under a top-level 'matrix' block; "
            "'evaluation' now only points at the prepared dataset "
            "(dataset_root, source_id, version, report_name)"
        )


def coerce_config(value: object, *, base_dir: str | Path | None = None) -> EvaluationRunConfig:
    """Coerce only canonical records or mappings at the API boundary."""

    if isinstance(value, EvaluationRunConfig):
        return value
    if isinstance(value, RunConfig):
        dataset = (
            value.evaluation.source_id
            if value.evaluation is not None
            else _dataset_name_from_path(value.dataset.path)
        )
        return EvaluationRunConfig(
            run=value,
            evaluation=EvaluationMatrix(
                dataset=dataset,
                conditions=(evaluation_condition(value),),
            ),
        )
    if isinstance(value, Mapping):
        return parse_config(value, base_dir=base_dir)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        raise TypeError(
            "legacy dataclass recipes are unsupported; pass EvaluationRunConfig or RunConfig"
        )
    raise TypeError("config must be an EvaluationRunConfig, RunConfig, or canonical mapping")


def config_digest(config: EvaluationRunConfig | RunConfig | object) -> str:
    """Stable experiment identity; excludes credentials and scheduling knobs."""

    normalized = coerce_config(config)
    run_payload = _jsonable(normalized.run)
    run_payload.pop("output", None)
    # The evaluation registry name and explicit field mapping identify the input;
    # an absolute checkout/install path is machine-specific infrastructure.
    run_payload.get("dataset", {}).pop("path", None)
    for resource in run_payload.get("runtimes", {}).values():
        backend_options = resource.get("options", {}).get("backend", {}).get("options", {})
        backend_options.pop("api_key", None)
        backend_options.pop("base_url", None)
    evaluation = _jsonable(normalized.evaluation)
    evaluation.pop("concurrency", None)
    evaluation.pop("limit", None)
    payload = {"run": run_payload, "evaluation": evaluation}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def run_config_for_cell(
    config: EvaluationRunConfig,
    *,
    run_dir: Path,
    condition: str,
    seed: int,
) -> RunConfig:
    """Bind one matrix cell to a canonical, isolated Workflow output directory."""

    expected_condition = evaluation_condition(config.run)
    if condition != expected_condition:
        raise EvaluationConfigError(
            f"evaluation condition {condition!r} does not match the configured "
            f"Workflow resources ({expected_condition!r})"
        )
    runtimes: dict[str, ResourceConfig] = {}
    for name, resource in config.run.runtimes.items():
        options = _thaw(resource.options)
        if resource.type == "alphaapollo":
            sampling = dict(options.get("sampling", {}))
            sampling["seed"] = seed
            options["sampling"] = sampling
        runtimes[name] = ResourceConfig(type=resource.type, options=options)
    return replace(
        config.run,
        runtimes=MappingProxyType(runtimes),
        output=OutputConfig(directory=run_dir / "canonical", format="jsonl"),
        evaluation=None,
    )


def evaluation_condition(run: RunConfig) -> str:
    """Describe the tool mode already configured on a canonical Workflow run."""

    python_enabled = bool(run.environment.options.get("enable_python_code", False))
    tool_ids = {str(tool_id) for role in run.workflow.roles for tool_id in role.tools}
    for resource in run.runtimes.values():
        configured = resource.options.get("tools", ())
        if isinstance(configured, (tuple, list)):
            tool_ids.update(str(tool_id) for tool_id in configured)
    if python_enabled and tool_ids:
        return "python_code_and_" + "_".join(sorted(tool_ids))
    if python_enabled:
        return "python_code"
    if tool_ids:
        return "_".join(sorted(tool_ids))
    return "no_tool"


def _parse_evaluation(
    value: Any,
    *,
    default_dataset: str,
    default_conditions: tuple[str, ...] = ("no_tool",),
) -> EvaluationMatrix:
    raw = _mapping(value, "matrix")
    unknown = sorted(set(raw) - _MATRIX_KEYS)
    if unknown:
        raise EvaluationConfigError(f"unknown matrix keys: {unknown}")
    conditions = raw.get("conditions", default_conditions)
    if isinstance(conditions, str):
        conditions = (conditions,)
    return EvaluationMatrix(
        dataset=raw.get("dataset", default_dataset),
        conditions=tuple(conditions),
        k=raw.get("k", 1),
        seed_base=raw.get("seed_base", 0),
        limit=raw.get("limit"),
        concurrency=raw.get("concurrency", 1),
    )


def _dataset_name_from_path(path: Path) -> str:
    if path.stem == "public" and path.parent.name:
        return path.parent.name
    return path.stem


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise EvaluationConfigError(f"{where} must be a mapping")
    return dict(value)


def _positive_int(value: object, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EvaluationConfigError(f"{where} must be a positive int")


def _non_negative_int(value: object, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EvaluationConfigError(f"{where} must be a non-negative int")


def _int(value: object, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvaluationConfigError(f"{where} must be an int")


def _thaw(value: object) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, frozenset):
        return sorted((_thaw(item) for item in value), key=repr)
    return value


def _jsonable(value: object) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=repr)
    if isinstance(value, Path):
        return str(value)
    return value
