"""Public single-problem execution without benchmark or evaluator inputs.

Version 1 delegates execution and durable trajectories to the existing Workflow
runtime. Dataset bindings in the recipe are not read: callers supply only the
public problem and its opaque identifier. Scoring, memory and repeated runs
belong to their owning applications and are rejected at this boundary.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.records.workflow.models import WorkflowInput, WorkflowResult
from alphaapollo.records.workflow.storage import workflow_result_record
from alphaapollo.tool_execution.control import RunControl
from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolExecutor,
    ToolRequest,
    ToolResponse,
    ToolSpec,
)
from alphaapollo.workflows.config import ConfigError, RunConfig, load_run_config
from alphaapollo.workflows.environment_binding import WorkflowEnvironmentBinding
from alphaapollo.workflows.generation_binding import WorkflowGenerationBinding
from alphaapollo.workflows.run import run_workflow
from alphaapollo.workflows.workspace_binding import WorkflowWorkspaceBinding

EXECUTION_API_VERSION = 1

__all__ = [
    "EXECUTION_API_VERSION",
    "ExecutionResult",
    "RunControl",
    "WorkflowEnvironmentBinding",
    "execute_problem",
    "load_run_config",
    "tool_environment_binding",
    "workflow_result_record",
]


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """One execution summary plus its complete, unmodified Workflow result.

    Status is ``completed`` or ``incomplete``. Counts describe recorded model
    turns and requested tool calls across every solver and verifier trajectory.
    Token totals remain unknown when any recorded turn omits that usage field.
    The answer is the selected solver candidate, including when the terminal
    node is a verifier; verifier commentary is never returned as the answer.
    """

    task_id: str
    final_answer: str | None
    status: str
    termination_reason: str | None
    wall_seconds: float
    model_calls: int
    tool_calls: int
    prompt_tokens: int | None
    completion_tokens: int | None
    trajectory_path: Path
    workflow_result: WorkflowResult


def execute_problem(
    config: RunConfig,
    *,
    task_id: str,
    problem: str,
    output_dir: Path,
    control: RunControl | None = None,
    event_observer: Callable | None = None,
    generation_binding: WorkflowGenerationBinding | None = None,
    workspace_binding: WorkflowWorkspaceBinding | None = None,
    environment_binding: WorkflowEnvironmentBinding | None = None,
) -> ExecutionResult:
    """Execute one public problem, persist evidence, and release owned resources.

    Errors retain their original types. A failed run's output directory remains
    available for diagnosis. Cancellation uses ``RunControl.cancel()``; dispatch
    is cooperative, and KeyboardInterrupt still traverses Workflow cleanup.
    This interface does not claim a hard deadline for arbitrary provider calls.
    An optional ordinary workspace binding can supply caller-owned public files;
    the Workflow validates its declared identity and the Runtime owns cleanup.
    An optional environment binding supplies caller-owned public tools to a recipe
    with ``environment.type: provided``; see :func:`tool_environment_binding`.
    """

    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    item = WorkflowInput(input_id=task_id, problem=problem)
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a pathlib.Path")
    if control is not None and not isinstance(control, RunControl):
        raise TypeError("control must be a RunControl")
    if event_observer is not None and not callable(event_observer):
        raise TypeError("event_observer must be callable")
    if config.scoring is not None or config.grading is not None:
        raise ConfigError("execute_problem does not accept scoring or grading bindings")
    if config.dataset.task_payload_path is not None:
        raise ConfigError("execute_problem does not accept private task_payload bindings")
    if config.memory is not None:
        raise ConfigError("execute_problem requires task-isolated execution without memory")
    if config.execution.samples != 1 or config.execution.limit is not None:
        raise ConfigError("execute_problem accepts exactly one problem and one sample")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("output_dir must be absent or an empty directory; replay is unsupported")
    execution_control = RunControl() if control is None else control
    execution_control.check()
    effective = replace(
        config,
        output=replace(config.output, directory=output_dir.resolve()),
        execution=replace(config.execution, resume=False),
    )
    started = time.monotonic()
    results = run_workflow(
        effective,
        inputs=(item,),
        event_observer=event_observer,
        execution_control=execution_control,
        **({"generation_binding": generation_binding} if generation_binding is not None else {}),
        **({"workspace_binding": workspace_binding} if workspace_binding is not None else {}),
        **({"environment_binding": environment_binding} if environment_binding is not None else {}),
    )
    if len(results) != 1 or results[0].input_id != task_id:
        raise RuntimeError("Workflow did not return exactly the requested public problem")
    result = results[0]
    agents: dict[str, AgentResult] = {}
    for step in result.steps:
        agent = step.output if isinstance(step.output, AgentResult) else step.output.agent_result
        if agent is not None:
            previous = agents.setdefault(agent.task_id, agent)
            if previous != agent:
                raise RuntimeError("Workflow contains conflicting trajectory identities")
    turns = [turn for agent in agents.values() for turn in agent.turns]
    output = result.output
    selected = output if isinstance(output, AgentResult) else None
    if isinstance(output, VerificationResult):
        selected = agents.get(output.candidate_ref)
        answer = output.candidate
    else:
        answer = output.final_text if output is not None else None
    return ExecutionResult(
        task_id=task_id,
        final_answer=answer,
        status=result.status,
        termination_reason=selected.termination_reason if selected is not None else None,
        wall_seconds=time.monotonic() - started,
        model_calls=len(turns),
        tool_calls=sum(len(turn.generation_response.tool_calls) for turn in turns),
        prompt_tokens=_token_total(turns, "prompt_tokens"),
        completion_tokens=_token_total(turns, "completion_tokens"),
        trajectory_path=effective.output.directory / "trajectories.jsonl",
        workflow_result=result,
    )


def tool_environment_binding(
    executor: ToolExecutor,
    *,
    tool_specs: Sequence[ToolSpec],
    identity: Mapping[str, Any],
    max_tool_calls: int | None = None,
    max_observation_stream_bytes: int | None = None,
) -> WorkflowEnvironmentBinding:
    """Expose a caller-owned atomic tool executor to one ``provided`` recipe.

    Each Workflow acquisition gets a fresh ordinary tool Environment over the same
    executor; the executor stays caller-owned and is not closed here. Only the
    supplied specs are granted, and the recipe's roles select a subset of them.
    ``max_observation_stream_bytes`` raises the Environment's per-stream limit on
    the model-visible tool output (default 1 KiB) when results carry evidence the
    model must read in full. Provided environments currently require native
    AlphaApollo runtimes.
    """

    from alphaapollo.tool_execution.environments.default import (
        DefaultEnvironment,
        ExecutorToolBridge,
    )
    from alphaapollo.tool_execution.tools.registry import ToolCatalog

    specs = tuple(tool_specs)
    if max_tool_calls is not None and (
        isinstance(max_tool_calls, bool)
        or not isinstance(max_tool_calls, int)
        or max_tool_calls < 1
    ):
        raise ValueError("max_tool_calls must be a positive integer when provided")
    if max_observation_stream_bytes is not None and (
        isinstance(max_observation_stream_bytes, bool)
        or not isinstance(max_observation_stream_bytes, int)
        or not 1 <= max_observation_stream_bytes <= 2 * 1024 * 1024
    ):
        raise ValueError("max_observation_stream_bytes must be between 1 and 2097152")
    forwarding = _CallerOwnedExecutor(executor, ToolCatalog(specs))

    limits = (
        {}
        if max_observation_stream_bytes is None
        else {"max_observation_stream_bytes": max_observation_stream_bytes}
    )

    def acquire(task):
        # Workflow has already checked these grants against the specs; the bridge
        # enforces the same role grant again before any call reaches the executor.
        return DefaultEnvironment(
            tool_bridge=ExecutorToolBridge(
                forwarding,
                max_tool_calls=max_tool_calls,
                allowed_tool_ids=tuple(task.tools),
            ),
            **limits,
        )

    return WorkflowEnvironmentBinding(acquire, specs, identity)


class _CallerOwnedExecutor:
    """Forward calls while leaving the caller's executor open across acquisitions."""

    def __init__(self, executor: ToolExecutor, catalog: Any) -> None:
        if not isinstance(executor, ToolExecutor):
            raise TypeError("tool_environment_binding requires a ToolExecutor")
        self._executor = executor
        self.catalog = catalog

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        return self._executor.execute(request, context)


def _token_total(turns, key: str) -> int | None:
    if not turns:
        return None
    total = 0
    for turn in turns:
        value = turn.generation_response.usage.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        total += value
    return total
