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

"""Single-run and repeated/resumable orchestration for configured Workflows."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.records.workflow.checkpoints import IncrementalWorkflowRecorder
from alphaapollo.records.workflow.models import WorkflowInput, WorkflowResult
from alphaapollo.records.workflow.storage import persist_results
from alphaapollo.records.workflow.summary import RunRecord, ScoredTask
from alphaapollo.tool_execution.control import (
    clear_process_interrupt as clear_external_agent_interrupt,
)
from alphaapollo.tool_execution.control import interrupt_process_runs as interrupt_external_agents
from alphaapollo.tool_execution.control import shutdown_pool_on_interrupt
from alphaapollo.workflows.config import (
    ConfigError,
    RunConfig,
    coerce_config,
    compose_config_mapping,
    config_digest,
    execution_label,
    parse_run_config,
    run_config_for_cell,
)
from alphaapollo.workflows.config import (
    _apply_override as _apply_override,
)
from alphaapollo.workflows.config import read_config_mapping as read_config_mapping
from alphaapollo.workflows.data import (
    Cell,
    align_public_inputs_with_private_gold,
    expand_cells,
    load_prepared_inputs,
)
from alphaapollo.workflows.data import validate_inputs as _validate_injected_inputs
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.memory import WorkflowMemorySession
from alphaapollo.workflows.report import (
    build_report,
    decoding_summary,
    format_report_markdown,
    git_sha,
    model_label,
    resource_summary,
)
from alphaapollo.workflows.setup.composition import (
    WorkflowEnvironmentBinding,
    WorkflowGenerationBinding,
    WorkflowWorkspaceBinding,
    compose_resources,
    validate_composition_config,
)

if TYPE_CHECKING:
    from alphaapollo.workflows.memory.adapter import WorkflowMemoryAdapter

__all__ = [
    "clear_external_agent_interrupt",
    "interrupt_external_agents",
    "load_prepared_inputs",
    "load_configured_workflow",
    "needs_repeated_run",
    "run_repeated",
    "main",
    "read_config_mapping",
    "run",
    "run_workflow",
]


def main(argv: Sequence[str] | None = None) -> int:
    """Forward the legacy command to its Core application owner."""
    from alphacore_cli.workflow import main as command

    return command(argv)


def load_configured_workflow(path: str | Path, *, overrides: Sequence[str] = ()) -> RunConfig:
    """Bind a recipe and its declared overrides before any execution resource opens."""
    source = Path(path).resolve()
    raw = compose_config_mapping(source, overrides)
    return parse_run_config(raw, base_dir=source.parent)


def _needs_repeated_run(config: RunConfig) -> bool:
    """Whether this recipe takes the repeated/resumable path or one execution.

    The CLI and the programmatic entry point both have to answer this, and had to
    answer it identically: ``main`` needs it before it can size progress
    reporting, ``run`` needs it to pick the primitive. Written out twice, once as
    its own negation, they agreed only until someone added a fourth condition to
    one of them.
    """

    execution = config.execution
    return config.scoring is not None or execution.samples > 1 or execution.limit is not None


def run(
    config: RunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
) -> object:
    """Run one configured pipeline, including optional scoring and reporting.

    ``run_workflow`` remains the execution primitive used by Learning and other
    programmatic consumers. This application-level function adds repetition,
    resume, optional post-execution scoring, and reporting.
    """

    normalized = coerce_config(config)
    if not _needs_repeated_run(normalized):
        return run_workflow(normalized, inputs=inputs)
    if inputs is not None:
        raise ConfigError("injected inputs are unsupported for repeated or scored runs")
    return _run_repeated(normalized)


def _run_repeated(
    config: RunConfig,
    *,
    workdir: str | Path | None = None,
    resume: bool | None = None,
    progress: ProgressFn | None = None,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> dict[str, Any]:
    """Run repeated Workflow cells and write the aggregate JSON/Markdown report."""

    normalized = coerce_config(config)
    root = Path(workdir or config.output.directory)
    code_sha = git_sha()
    records = run_batch(
        normalized,
        workdir=root,
        resume=config.execution.resume if resume is None else resume,
        progress=progress,
        shard=shard,
        reverse=reverse,
    )
    solver_options, verifier_options, verifier_label = resource_summary(normalized)
    report = build_report(
        records,
        model=model_label(solver_options, verifier_label),
        config_digest=config_digest(normalized),
        seed_base=config.execution.seed,
        k=config.execution.samples,
        code_sha=code_sha,
        decoding=decoding_summary(normalized, solver_options, verifier_options),
    )
    report_directory = root
    if shard is not None and shard[1] > 1:
        index, count = shard
        report["provenance"]["shard"] = {"index": index, "count": count}
        if not records:
            return report
        for summary in report["conditions"].values():
            summary["pass_at_k"] = None
        # Keep shard reports under the existing cell condition directory.
        # Aggregate reports may already use any available root-level filename.
        report_directory = root / execution_label(normalized) / "shards" / f"{index}-of-{count}"
    report_directory.mkdir(parents=True, exist_ok=True)
    report_name = config.scoring.report_name if config.scoring is not None else "report.json"
    (report_directory / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (report_directory / "report.md").write_text(format_report_markdown(report), encoding="utf-8")
    return report


def run_workflow(
    config: RunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
    memory_adapter: WorkflowMemoryAdapter | None = None,
    event_observer=None,
    execution_control=None,
    environment_binding: WorkflowEnvironmentBinding | None = None,
    workspace_binding: WorkflowWorkspaceBinding | None = None,
    generation_binding: WorkflowGenerationBinding | None = None,
) -> list[WorkflowResult]:
    """Compose, execute, persist, and clean up one validated Workflow run."""

    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    if config.workflow.parallel is not None and execution_control is None:
        from alphaapollo.tool_execution.control import RunControl

        execution_control = RunControl()
    binding_options = (
        {} if environment_binding is None else {"environment_binding": environment_binding}
    )
    if workspace_binding is not None:
        binding_options["workspace_binding"] = workspace_binding
    if generation_binding is not None:
        binding_options["generation_binding"] = generation_binding
    materialized_inputs = None
    if environment_binding is not None or workspace_binding is not None:
        if inputs is None:
            raise ConfigError("supplied bindings require explicit ordinary WorkflowInput records")
        materialized_inputs = _validate_injected_inputs(inputs)
        if any(item.task_payload for item in materialized_inputs):
            raise ConfigError("supplied bindings refuse private task_payload inputs")
    validate_composition_config(config, **binding_options)
    if memory_adapter is not None and config.memory is None:
        raise ValueError("memory_adapter requires config.memory to be enabled")
    if materialized_inputs is None:
        materialized_inputs = (
            load_prepared_inputs(config) if inputs is None else _validate_injected_inputs(inputs)
        )
    from alphaapollo.workflows.local import local_run_evidence, validate_local_workflow

    validate_local_workflow(config, len(materialized_inputs))
    if event_observer is not None and not callable(event_observer):
        raise TypeError("event_observer must be callable")
    with (
        local_run_evidence(
            config,
            **({"execution_control": execution_control} if execution_control is not None else {}),
        ),
        compose_resources(
            config,
            **binding_options,
            **({"event_observer": event_observer} if event_observer is not None else {}),
            **({"execution_control": execution_control} if execution_control is not None else {}),
        ) as resources,
    ):
        for verifier in resources.verifiers.values():
            prepare_inputs = getattr(verifier, "prepare_inputs", None)
            if callable(prepare_inputs):
                prepare_inputs(materialized_inputs)
        incremental = IncrementalWorkflowRecorder(
            config.output.directory,
            resume=config.memory is not None and config.execution.resume,
        )
        memory: WorkflowMemorySession | None = None
        if config.memory is not None:
            memory_run_id = _workflow_memory_run_id(config, resources.workflow.name)
            if config.memory.adapter == "math":
                if memory_adapter is not None:
                    raise ValueError(
                        "memory_adapter injection cannot replace the configured MathMemory "
                        "search policy"
                    )
                from alphaapollo.domains.math.circle_packing import DEFAULT_TIMEOUT_SECONDS
                from alphaapollo.workflows.memory.math import MathMemorySession

                entry_step = resources.workflow.get_step(resources.workflow.entry_step)
                entry_role = resources.workflow.get_role(entry_step.role)

                memory = MathMemorySession(
                    config.memory,
                    workflow_name=resources.workflow.name,
                    run_id=memory_run_id,
                    journal_path=config.output.directory / "workflow-memory.jsonl",
                    environment_factory=resources.environment_factory,
                    runtime=resources.runtimes[entry_role.target],
                    evaluator_timeout_s=config.environment.options.get(
                        "timeout_s", DEFAULT_TIMEOUT_SECONDS
                    ),
                )
            else:
                memory = WorkflowMemorySession(
                    config.memory,
                    workflow_name=resources.workflow.name,
                    run_id=memory_run_id,
                    journal_path=config.output.directory / "workflow-memory.jsonl",
                    adapter=memory_adapter,
                )
            resources.close_after_runtimes(memory)
        if memory is not None and memory.profile.scratchpad:
            for runtime in resources.runtimes.values():
                configure = getattr(runtime, "configure_workspace_hooks", None)
                if callable(configure):
                    configure(
                        prepare=memory.prepare_agent_workspace,
                        observe=memory.observe_agent_workspace,
                    )
        executor = WorkflowExecutor(  # type: ignore[arg-type]
            resources.workflow,
            resources.runtimes,
            resources.verifiers,
            memory=memory,
            step_observer=incremental.record,
            **(
                {"role_binding": generation_binding, "execution_control": execution_control}
                if config.workflow.parallel is not None
                else {}
            ),
        )
        try:
            results = executor.run_batch(materialized_inputs)
        finally:
            if config.workflow.parallel is not None:
                executor.close()
        persist_results(config, results)
        return results


def _workflow_memory_run_id(config: RunConfig, workflow_name: str) -> str:
    """Reuse a durable memory identity when the same configured run resumes."""

    path = config.output.directory / "workflow-memory-run.json"
    digest = config_digest(config)
    if config.execution.resume and path.exists():
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"invalid workflow memory run metadata: {path}") from exc
        if (
            isinstance(metadata, dict)
            and metadata.get("version") == 1
            and metadata.get("workflow_name") == workflow_name
            and metadata.get("config_digest") == digest
            and isinstance(metadata.get("run_id"), str)
            and metadata["run_id"].strip()
        ):
            return metadata["run_id"]

    run_id = uuid.uuid4().hex
    metadata = {
        "version": 1,
        "workflow_name": workflow_name,
        "config_digest": digest,
        "run_id": run_id,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(metadata, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return run_id


ProgressFn = Callable[["RunRecord"], None]


def supported_plan_modes() -> frozenset[str]:
    """Return plan labels representable by the canonical Workflow DSL."""

    from alphaapollo.workflows.scoring import supported_plan_modes as implementation

    return implementation()


def run_batch(
    config: object,
    *,
    workdir: str | Path,
    problems: list[ScoredTask] | None = None,
    tool_executor_factory: object | None = None,
    resume: bool = True,
    progress: ProgressFn | None = None,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> list[RunRecord]:
    """Run ``inputs x samples`` through canonical Workflows, resumably."""

    from alphaapollo.workflows.scoring import run_cell

    normalized = coerce_config(config)
    validate_composition_config(normalized)
    execution = normalized.execution
    condition = execution_label(normalized)
    if tool_executor_factory is not None:
        raise ConfigError(
            "tool_executor_factory is a legacy execution injection; tools are composed "
            "from the canonical Workflow configuration"
        )
    run_config_for_cell(
        normalized,
        run_dir=Path(workdir) / ".preflight",
        condition=condition,
        seed=execution.seed,
    )

    task_rows: list[tuple[ScoredTask, WorkflowInput | None]]
    if problems is not None:
        task_rows = [(problem, None) for problem in problems]
    elif normalized.scoring is None:
        task_rows = [
            (
                ScoredTask(
                    id=item.input_id,
                    problem=item.problem,
                    gold_answer="",
                ),
                item,
            )
            for item in load_prepared_inputs(normalized)
        ]
    else:
        task_rows = align_public_inputs_with_private_gold(
            normalized,
            load_prepared_inputs(normalized),
        )
    if execution.limit is not None:
        task_rows = task_rows[: execution.limit]

    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    cells = expand_cells(
        task_rows,
        conditions=(condition,),
        k=execution.samples,
        seed_base=execution.seed,
        shard=shard,
        reverse=reverse,
    )

    expected_digest = config_digest(normalized)

    def execute(cell: Cell) -> RunRecord:
        record = run_cell(
            normalized,
            cell,
            root=root,
            tool_executor_factory=None,
            resume=resume,
            expected_digest=expected_digest,
        )
        if progress is not None:
            progress(record)
        return record

    workers = min(execution.concurrency, len(cells)) or 1
    if workers == 1:
        return [execute(cell) for cell in cells]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            return list(pool.map(execute, cells))
        except (KeyboardInterrupt, SystemExit):
            # Signals reach only this thread; stop the agents on the workers too.
            shutdown_pool_on_interrupt(pool)
            raise


# Public execution operations consumed by Core's command application.
needs_repeated_run = _needs_repeated_run
run_repeated = _run_repeated
