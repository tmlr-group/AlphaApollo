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

"""Repeated-run cell binding, stable config digests, and execution labels."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from alphaapollo.records._json import ConfigError, _thaw_json
from alphaapollo.workflows._config.parsing import parse_run_config
from alphaapollo.workflows._config.run_schema import (
    ExecutionConfig,
    OutputConfig,
    ResourceConfig,
    RunConfig,
)
from alphaapollo.workflows._config.schema import WorkflowConfig


def coerce_config(value: object, *, base_dir: str | Path | None = None) -> RunConfig:
    """Coerce a RunConfig or a canonical mapping at a programmatic boundary."""

    if isinstance(value, RunConfig):
        return value
    if isinstance(value, Mapping):
        return parse_run_config(value, base_dir=base_dir)
    raise TypeError("config must be a RunConfig or canonical mapping")


def _normalize_memory_for_digest(payload: dict[str, Any]) -> None:
    """Strip backward-compatible defaults and hash Math initial program contents."""

    # Adding an opt-in capability must not invalidate every existing memory-off
    # resume key. Before this field existed, its absent representation was no key.
    memory = payload.get("memory")
    if memory is None:
        payload.pop("memory", None)
        return
    if not isinstance(memory, dict):
        return
    if memory.get("cross_run") is False:
        # Same contract for memory-on identities: the switch's default (off)
        # representation predates the field and must keep the historical
        # digest, or every existing memory-enabled resume key breaks. Enabled
        # cross-run is a genuinely different memory identity and keys freshly.
        memory.pop("cross_run", None)
    if not memory.get("options"):
        # ``options`` was added with MathMemory. Its empty default is likewise
        # absent from every pre-Math memory identity; only configured options
        # are semantically meaningful and should re-key a run.
        memory.pop("options", None)
    if memory.get("adapter") == "math":
        options = memory.get("options")
        if isinstance(options, dict):
            initial_program_path = options.pop("initial_program_path", None)
            if isinstance(initial_program_path, str):
                path = Path(initial_program_path)
                try:
                    initial_program = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    raise ConfigError(
                        f"could not read Math initial program for config digest: {path}: {exc}"
                    ) from exc
                options["initial_program_sha256"] = hashlib.sha256(
                    initial_program.encode("utf-8")
                ).hexdigest()


def config_digest(config: RunConfig | object) -> str:
    """Return a stable run identity without credentials or machine-local paths."""

    payload = _jsonable(coerce_config(config))
    if payload["workflow"].get("parallel") is None:
        payload["workflow"].pop("parallel", None)
    payload.pop("output", None)
    # Preserve ordinary v1 identities written while the shared execution record
    # carried these unused optional scheduling fields.
    payload["execution"].update(scope=None, run_id=None, coverage=None)
    _normalize_memory_for_digest(payload)
    payload.get("dataset", {}).pop("path", None)
    payload.get("dataset", {}).pop("task_payload_path", None)
    scoring = payload.get("scoring")
    if isinstance(scoring, dict):
        scoring.pop("dataset_root", None)
        if scoring.get("type") == "prepared_answer":
            scoring.pop("type", None)
    execution = payload.get("execution")
    if isinstance(execution, dict):
        for key in ("concurrency", "limit", "resume"):
            execution.pop(key, None)
        if execution.get("mode") == "workflow":
            for key in ("mode", "scope", "run_id", "coverage"):
                execution.pop(key, None)
    for resource in payload.get("runtimes", {}).values():
        backend_options = resource.get("options", {}).get("backend", {}).get("options", {})
        backend_options.pop("api_key", None)
        backend_options.pop("base_url", None)
        profile = backend_options.get("local_profile")
        if isinstance(profile, dict):
            # Machine paths and the process-local dispatch deadline are evidence,
            # not portable configuration identity. Absent-profile hashes are unchanged.
            for key in ("artifact_path", "server_manifest", "dispatch_deadline"):
                profile.pop(key, None)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def run_config_for_cell(
    config: RunConfig,
    *,
    run_dir: Path,
    condition: str,
    seed: int,
) -> RunConfig:
    """Bind one repeated cell to an isolated output directory and sampling seed."""

    expected_condition = execution_label(config)
    if condition != expected_condition:
        raise ConfigError(
            f"run condition {condition!r} does not match configured resources "
            f"({expected_condition!r})"
        )
    runtimes: dict[str, ResourceConfig] = {}
    for name, resource in config.runtimes.items():
        options = _thaw_json(resource.options)
        if resource.type == "alphaapollo":
            sampling = dict(options.get("sampling", {}))
            sampling["seed"] = seed
            options["sampling"] = sampling
        if resource.type == "external":
            options["workspace_root"] = str(run_dir / "workspaces" / name)
        runtimes[name] = ResourceConfig(type=resource.type, options=options)
    return replace(
        config,
        runtimes=MappingProxyType(runtimes),
        output=OutputConfig(directory=run_dir / "canonical", format="jsonl"),
        execution=ExecutionConfig(),
        scoring=None,
        grading=None,
    )


def execution_label(run: RunConfig) -> str:
    """Return a report label derived from the actually configured tool surface."""

    if run.workflow is None:
        raise ConfigError("execution_label is defined only for Workflow runs")
    from alphaapollo.domains.math.tools import expand_math_tool_ids

    python_enabled = bool(run.environment.options.get("enable_python_code", False))
    declared = [str(tool_id) for role in run.workflow.roles for tool_id in role.tools]
    for resource in run.runtimes.values():
        configured = resource.options.get("tools", ())
        if isinstance(configured, (tuple, list)):
            declared.extend(str(tool_id) for tool_id in configured)
    try:
        tool_ids = set(expand_math_tool_ids(declared))
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"configured tools are invalid: {exc}") from exc
    if python_enabled and tool_ids:
        return "python_code_and_" + "_".join(sorted(tool_ids))
    if python_enabled:
        return "python_code"
    if tool_ids:
        return "_".join(sorted(tool_ids))
    return "no_tool"


def _jsonable(value: object) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if not (
                isinstance(value, WorkflowConfig)
                and field.name == "parallel"
                and value.parallel is None
            )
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
