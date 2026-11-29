# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict mapping-to-record parsers, loaders, and parse-time boundary refusals."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from alphadiana.scorer.bio import BioGradingConfig

from alphaapollo.records._json import ConfigError
from alphaapollo.workflows._config.loading import compose_config_mapping, read_config_mapping
from alphaapollo.workflows._config.primitives import (
    _mapping,
    _optional_string,
    _raw_int,
    _raw_string,
    _raw_string_tuple,
    _reject_unknown,
    _require_identifier,
    _require_keys,
    _resolve_path,
    _sequence,
)
from alphaapollo.workflows._config.run_schema import (
    DatasetConfig,
    ExecutionConfig,
    MemoryConfig,
    OutputConfig,
    ResourceConfig,
    RunConfig,
    ScoringConfig,
)
from alphaapollo.workflows._config.schema import (
    EnsembleConfig,
    ParallelWorkflowConfig,
    RoleConfig,
    StepConfig,
    TransitionConfig,
    WorkflowConfig,
)


def parse_workflow_config(raw: Mapping[str, Any]) -> WorkflowConfig:
    """Validate a plain mapping as a topology-only Workflow config."""

    top = _mapping(raw, "workflow config")
    _reject_unknown(
        top,
        {"version", "name", "roles", "steps", "entry_step", "transitions", "ensemble", "parallel"},
        "workflow config",
    )
    required = {"version", "name", "roles", "steps"}
    if top.get("parallel") is None:
        required.add("entry_step")
    _require_keys(top, required, "workflow config")
    roles_raw = _sequence(top["roles"], "workflow.roles")
    steps_raw = _sequence(top["steps"], "workflow.steps")
    transitions_raw = _sequence(top.get("transitions", ()), "workflow.transitions")
    return WorkflowConfig(
        version=_raw_int(top["version"], "workflow.version"),
        name=_raw_string(top["name"], "workflow.name"),
        roles=tuple(_parse_role(value, index) for index, value in enumerate(roles_raw)),
        steps=tuple(_parse_step(value, index) for index, value in enumerate(steps_raw)),
        entry_step=(
            None
            if top.get("entry_step") is None
            else _raw_string(top["entry_step"], "workflow.entry_step")
        ),
        transitions=tuple(
            _parse_transition(value, index) for index, value in enumerate(transitions_raw)
        ),
        ensemble=_parse_ensemble(top["ensemble"]) if "ensemble" in top else None,
        parallel=_parse_parallel(top["parallel"]) if top.get("parallel") is not None else None,
    )


def _parse_parallel(value: Any) -> ParallelWorkflowConfig:
    raw = _mapping(value, "workflow.parallel")
    _reject_unknown(raw, {"inputs", "max_parallel_roles"}, "parallel")
    _require_keys(raw, {"inputs"}, "parallel")
    return ParallelWorkflowConfig(**raw)


def load_workflow_config(path: str | Path) -> WorkflowConfig:
    """Load and validate one topology preset."""

    return parse_workflow_config(read_config_mapping(path))


def parse_run_config(
    raw: Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> RunConfig:
    """Validate a complete run recipe.

    Relative dataset, Workflow preset, and output paths are resolved against
    ``base_dir``.  This makes a recipe independent of the caller's current
    working directory and behaves the same in a local checkout and on a remote
    worker.
    """

    top = _mapping(raw, "run config")
    _reject_unknown(
        top,
        {
            "version",
            "workflow",
            "dataset",
            "runtimes",
            "verifiers",
            "environment",
            "output",
            "execution",
            "scoring",
            "memory",
            "grading",
        },
        "run config",
    )
    _require_keys(
        top,
        {"version", "workflow", "dataset", "runtimes", "verifiers", "environment", "output"},
        "run config",
    )
    root = Path.cwd() if base_dir is None else Path(base_dir)
    root = root.resolve()

    workflow_raw = top["workflow"]
    if workflow_raw is None:
        workflow = None
    elif isinstance(workflow_raw, (str, Path)):
        workflow_path = _resolve_path(workflow_raw, root, "workflow")
        workflow = load_workflow_config(workflow_path)
    elif isinstance(workflow_raw, Mapping):
        workflow = parse_workflow_config(workflow_raw)
    else:
        raise ConfigError("run.workflow must be null, a preset path, or an inline mapping")

    scoring_raw = top.get("scoring")
    if scoring_raw is not None:
        _reject_in_loop_grading(top.get("environment"))

    return RunConfig(
        version=_raw_int(top["version"], "run.version"),
        workflow=workflow,
        dataset=_parse_dataset(top["dataset"], root),
        runtimes=_parse_resources(top["runtimes"], "run.runtimes"),
        verifiers=_parse_resources(top["verifiers"], "run.verifiers"),
        environment=_parse_resource(top["environment"], "run.environment"),
        output=_parse_output(top["output"], root),
        execution=_parse_execution(top.get("execution")),
        scoring=_parse_scoring(scoring_raw, root) if scoring_raw is not None else None,
        memory=_parse_memory(top.get("memory"), root),
        grading=_parse_grading(top.get("grading")),
    )


def load_run_config(path: str | Path) -> RunConfig:
    """Load a run recipe, resolving its relative paths beside the recipe file."""

    source = Path(path).resolve()
    return parse_run_config(compose_config_mapping(source), base_dir=source.parent)


def _parse_role(value: Any, index: int) -> RoleConfig:
    where = f"workflow.roles[{index}]"
    raw = _mapping(value, where)
    allowed = {
        "id",
        "target",
        "prompt_ref",
        "system_prompt",
        "model",
        "tools",
        "input_template",
        "output_format",
    }
    _reject_unknown(raw, allowed, where)
    _require_keys(raw, {"id", "target"}, where)
    if raw.get("prompt_ref") is not None and any(
        raw.get(name) is not None for name in ("system_prompt", "input_template")
    ):
        raise ConfigError(f"{where} cannot combine prompt_ref with system_prompt or input_template")
    return RoleConfig(
        id=_raw_string(raw["id"], f"{where}.id"),
        target=_raw_string(raw["target"], f"{where}.target"),
        prompt_ref=_optional_string(raw.get("prompt_ref"), f"{where}.prompt_ref"),
        system_prompt=_optional_string(raw.get("system_prompt"), f"{where}.system_prompt"),
        model=_optional_string(raw.get("model"), f"{where}.model"),
        tools=_raw_string_tuple(raw.get("tools", ()), f"{where}.tools"),
        input_template=_optional_string(raw.get("input_template"), f"{where}.input_template"),
        output_format=_optional_string(raw.get("output_format"), f"{where}.output_format"),
    )


def _parse_step(value: Any, index: int) -> StepConfig:
    where = f"workflow.steps[{index}]"
    raw = _mapping(value, where)
    allowed = {
        "id",
        "kind",
        "role",
        "input_template",
        "candidate_from",
        "output",
    }
    _reject_unknown(raw, allowed, where)
    _require_keys(raw, {"id", "kind", "role"}, where)
    output = raw.get("output", False)
    if not isinstance(output, bool):
        raise ConfigError(f"{where}.output must be a bool")
    return StepConfig(
        id=_raw_string(raw["id"], f"{where}.id"),
        kind=_raw_string(raw["kind"], f"{where}.kind"),
        role=_raw_string(raw["role"], f"{where}.role"),
        input_template=_optional_string(raw.get("input_template"), f"{where}.input_template"),
        candidate_from=_optional_string(raw.get("candidate_from"), f"{where}.candidate_from"),
        output=output,
    )


def _parse_transition(value: Any, index: int) -> TransitionConfig:
    where = f"workflow.transitions[{index}]"
    raw = _mapping(value, where)
    allowed = {"source", "target", "condition", "max_iterations"}
    _reject_unknown(raw, allowed, where)
    _require_keys(raw, {"source", "target"}, where)
    target = raw["target"]
    if target is not None and not isinstance(target, str):
        raise ConfigError(f"{where}.target must be a string or null")
    maximum = raw.get("max_iterations")
    if maximum is not None:
        maximum = _raw_int(maximum, f"{where}.max_iterations")
    return TransitionConfig(
        source=_raw_string(raw["source"], f"{where}.source"),
        target=target,
        condition=_raw_string(raw.get("condition", "always"), f"{where}.condition"),
        max_iterations=maximum,
    )


def _parse_ensemble(value: Any) -> EnsembleConfig:
    where = "workflow.ensemble"
    raw = _mapping(value, where)
    _reject_unknown(raw, {"replicas", "strategy", "selection_key"}, where)
    _require_keys(raw, {"replicas"}, where)
    return EnsembleConfig(
        replicas=_raw_int(raw["replicas"], f"{where}.replicas"),
        strategy=_raw_string(raw.get("strategy", "majority_vote"), f"{where}.strategy"),
        selection_key=_raw_string(
            raw.get("selection_key", "exact_text"),
            f"{where}.selection_key",
        ),
    )


def _parse_dataset(value: Any, base_dir: Path) -> DatasetConfig:
    where = "run.dataset"
    raw = _mapping(value, where)
    allowed = {
        "path",
        "format",
        "split",
        "input_key",
        "id_key",
        "metadata_keys",
        "task_payload_path",
        "task_payload_format",
        "task_payload_key",
        "task_payload_envelope",
    }
    _reject_unknown(raw, allowed, where)
    _require_keys(raw, {"path"}, where)
    raw_id_key = raw.get("id_key", "id")
    if raw_id_key is not None and not isinstance(raw_id_key, str):
        raise ConfigError(f"{where}.id_key must be a string or null")
    return DatasetConfig(
        path=_resolve_path(raw["path"], base_dir, f"{where}.path"),
        format=_raw_string(raw.get("format", "jsonl"), f"{where}.format"),
        split=_optional_string(raw.get("split"), f"{where}.split"),
        input_key=_raw_string(raw.get("input_key", "problem"), f"{where}.input_key"),
        id_key=raw_id_key,
        metadata_keys=_raw_string_tuple(raw.get("metadata_keys", ()), f"{where}.metadata_keys"),
        task_payload_path=(
            _resolve_path(raw["task_payload_path"], base_dir, f"{where}.task_payload_path")
            if raw.get("task_payload_path") is not None
            else None
        ),
        task_payload_format=_optional_string(
            raw.get("task_payload_format"),
            f"{where}.task_payload_format",
        ),
        task_payload_key=_raw_string(
            raw.get("task_payload_key", "env_payload"),
            f"{where}.task_payload_key",
        ),
        task_payload_envelope=_raw_string(
            raw.get("task_payload_envelope", "direct"),
            f"{where}.task_payload_envelope",
        ),
    )


def _parse_resources(value: Any, where: str) -> Mapping[str, ResourceConfig]:
    raw = _mapping(value, where)
    resources: dict[str, ResourceConfig] = {}
    for name, item in raw.items():
        _require_identifier(name, f"{where} key")
        resources[name] = _parse_resource(item, f"{where}.{name}")
    return MappingProxyType(resources)


def _parse_resource(value: Any, where: str) -> ResourceConfig:
    raw = _mapping(value, where)
    _reject_unknown(raw, {"type", "options"}, where)
    _require_keys(raw, {"type"}, where)
    options = raw.get("options", {})
    if not isinstance(options, Mapping):
        raise ConfigError(f"{where}.options must be a mapping")
    return ResourceConfig(
        type=_raw_string(raw["type"], f"{where}.type"),
        options=options,
    )


def _parse_output(value: Any, base_dir: Path) -> OutputConfig:
    where = "run.output"
    raw = _mapping(value, where)
    _reject_unknown(raw, {"directory", "format"}, where)
    _require_keys(raw, {"directory"}, where)
    return OutputConfig(
        directory=_resolve_path(raw["directory"], base_dir, f"{where}.directory"),
        format=_raw_string(raw.get("format", "jsonl"), f"{where}.format"),
    )


def _parse_execution(value: Any) -> ExecutionConfig:
    where = "run.execution"
    if value is None:
        return ExecutionConfig()
    raw = _mapping(value, where)
    _reject_unknown(raw, {"mode", "samples", "seed", "limit", "concurrency", "resume"}, where)
    return ExecutionConfig(
        mode=_raw_string(raw.get("mode", "workflow"), f"{where}.mode"),
        samples=_raw_int(raw.get("samples", 1), f"{where}.samples"),
        seed=_raw_int(raw.get("seed", 0), f"{where}.seed"),
        limit=_raw_int(raw["limit"], f"{where}.limit") if raw.get("limit") is not None else None,
        concurrency=_raw_int(raw.get("concurrency", 1), f"{where}.concurrency"),
        resume=raw.get("resume", True),
    )


def _parse_memory(value: Any, base_dir: Path | None = None) -> MemoryConfig | None:
    if value is None:
        return None
    where = "run.memory"
    raw = _mapping(value, where)
    _reject_unknown(
        raw,
        {
            "adapter",
            "mode",
            "profile",
            "top_k",
            "cross_run",
            "options",
            "persistent_backend",
            "persistent_config",
        },
        where,
    )
    cross_run = raw.get("cross_run", False)
    if not isinstance(cross_run, bool):
        raise ConfigError(f"{where}.cross_run must be a boolean")
    persistent_config = raw.get("persistent_config")
    if persistent_config is not None:
        persistent_config = _mapping(persistent_config, f"{where}.persistent_config")
    options = dict(_mapping(raw.get("options", {}), f"{where}.options"))
    if raw.get("adapter", "verification") == "math" and "initial_program_path" in options:
        root = Path.cwd() if base_dir is None else base_dir
        options["initial_program_path"] = str(
            _resolve_path(
                options["initial_program_path"],
                root,
                f"{where}.options.initial_program_path",
            )
        )
    return MemoryConfig(
        adapter=_raw_string(raw.get("adapter", "verification"), f"{where}.adapter"),
        mode=_raw_string(raw.get("mode", "working"), f"{where}.mode"),
        top_k=_raw_int(raw.get("top_k", 3), f"{where}.top_k"),
        profile=_raw_string(raw.get("profile", "semantic"), f"{where}.profile"),
        cross_run=cross_run,
        options=options,
        persistent_backend=_optional_string(
            raw.get("persistent_backend"), f"{where}.persistent_backend"
        ),
        persistent_config=persistent_config,
    )


def _parse_scoring(value: Any, base_dir: Path) -> ScoringConfig:
    where = "run.scoring"
    raw = _mapping(value, where)
    _reject_unknown(raw, {"type", "dataset_root", "source_id", "version", "report_name"}, where)
    scoring_type = _raw_string(raw.get("type", "prepared_answer"), f"{where}.type")
    if scoring_type == "prepared_answer":
        _require_keys(raw, {"dataset_root", "source_id"}, where)
    return ScoringConfig(
        type=scoring_type,
        dataset_root=(
            _resolve_path(raw["dataset_root"], base_dir, f"{where}.dataset_root")
            if raw.get("dataset_root") is not None
            else None
        ),
        source_id=_optional_string(raw.get("source_id"), f"{where}.source_id"),
        version=_raw_string(raw.get("version", "v1"), f"{where}.version"),
        report_name=_raw_string(raw.get("report_name", "report.json"), f"{where}.report_name"),
    )


def _parse_grading(value: Any) -> BioGradingConfig | None:
    if value is None:
        return None
    try:
        from alphadiana.scorer.bio import BioGradingConfig

        return BioGradingConfig.from_mapping(value)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _reject_in_loop_grading(environment: Any) -> None:
    """Refuse an Environment that grades inside the episode of a scored run.

    ``environment.options.grader_id`` makes the Environment produce reward from
    the gold answer, which means gold must be handed to the process running the
    model. That is correct for RL training and fatal next to ``scoring``: an
    evaluated run's whole guarantee is that the public projection reaches the
    model and the private one reaches only the scorer.

    ``resources._validate_environment_resource`` refuses the key for *every*
    Workflow config, scored or not, because this package composes only the
    out-of-loop path. This check exists so a scored recipe fails at parse time
    naming the boundary it crossed, rather than later with a generic unknown-key
    message; it is a better error, not the only one.
    """

    if not isinstance(environment, Mapping):
        return
    options = environment.get("options")
    if isinstance(options, Mapping) and options.get("grader_id") is not None:
        raise ConfigError(
            "environment.options.grader_id grades inside the episode, which would put "
            "gold answers in the model's process; a config with scoring grades out of "
            "loop from the private projection, so remove the option -- Workflow configs "
            "do not compose in-loop grading at all"
        )
