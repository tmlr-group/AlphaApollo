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

"""Step prompt rendering, join payloads, and AgentTask / VerificationRequest assembly."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from alphaapollo.reasoning.agents import AgentResult, AgentTask
from alphaapollo.reasoning.verification import (
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from alphaapollo.records._json import _thaw_json
from alphaapollo.records.workflow.models import WorkflowStepOutput
from alphaapollo.workflows._executor.state import (
    WorkflowExecutionError,
    _ExecutionSlot,
    _invocation_id,
    _invocation_metadata,
)
from alphaapollo.workflows.plans import WorkflowPlan

if TYPE_CHECKING:
    from alphaapollo.workflows.memory import WorkflowMemorySession

_MAX_JOIN_INPUTS_BYTES = 65536


def _join_inputs_payload(named_inputs) -> str:
    """Render named join outputs as JSON under a bounded size.

    Parallel joins concatenate every producer's full final answer. Past the
    bound, whole entries are dropped in deterministic name order and the
    payload names what was omitted, so the model always sees valid JSON and
    an honest account instead of an unbounded prompt.
    """
    entries = {name: value.final_text for name, value in (named_inputs or {}).items()}
    names = sorted(entries)
    while True:
        omitted = sorted(set(entries) - set(names))
        payload = json.dumps(
            {name: entries[name] for name in names}
            | ({"_omitted_producers": omitted} if omitted else {}),
            ensure_ascii=False,
            sort_keys=True,
        )
        if len(payload.encode()) <= _MAX_JOIN_INPUTS_BYTES or not names:
            return payload
        names = names[:-1]


def _render_template(
    template: str,
    *,
    slot: _ExecutionSlot,
    candidate_from: str | None,
    iteration: int,
    request_id: str,
    role_id: str,
    model: str | None,
    tools: Sequence[str],
) -> str:
    previous = slot.history[-1].output if slot.history else None
    values = {
        "inputs": _join_inputs_payload(slot.named_inputs),
        "branch_index": str(slot.branch_index),
        "candidate": _candidate_text(slot, candidate_from),
        "feedback": _latest_feedback(slot),
        "input_id": slot.workflow_input.input_id,
        "iteration": str(iteration),
        "metadata": json.dumps(
            dict(slot.workflow_input.metadata), ensure_ascii=False, sort_keys=True
        ),
        "model": model or "",
        "previous_output": _output_text(previous),
        "problem": slot.workflow_input.problem,
        "request_id": request_id,
        "role": role_id,
        "tools": json.dumps(tuple(tools), ensure_ascii=False),
    }
    try:
        return template.format_map(values)
    except (KeyError, ValueError) as exc:  # Config validates templates; keep a clear guard.
        raise WorkflowExecutionError(f"could not render step template: {exc}") from exc


def _candidate_text(slot: _ExecutionSlot, candidate_from: str | None) -> str:
    result = _candidate_result(slot, candidate_from)
    return result.final_text if result is not None else slot.workflow_input.problem


def _candidate_result(
    slot: _ExecutionSlot,
    candidate_from: str | None,
) -> AgentResult | None:
    if candidate_from is not None:
        for result in reversed(slot.history):
            if result.step_id == candidate_from:
                if not isinstance(result.output, AgentResult):
                    raise WorkflowExecutionError(
                        f"candidate source {candidate_from!r} did not produce AgentResult"
                    )
                return result.output
        raise WorkflowExecutionError(
            f"candidate source {candidate_from!r} has not run on input "
            f"{slot.workflow_input.input_id!r}, branch {slot.branch_index}"
        )
    for result in reversed(slot.history):
        if isinstance(result.output, AgentResult):
            return result.output
    return None


def _select_verification_candidate(
    slot: _ExecutionSlot,
    request: VerificationRequest,
    *,
    verifier: Verifier,
) -> VerificationRequest:
    """Resolve a stateful Verifier's candidate choice from this branch history."""

    selected_ref = verifier.select_candidate_ref(request)
    if selected_ref == request.candidate_ref:
        return request
    if not isinstance(selected_ref, str) or not selected_ref.strip():
        raise WorkflowExecutionError(
            "verifier select_candidate_ref() must preserve the current reference "
            "or return a non-empty prior AgentResult task_id"
        )
    for item in reversed(slot.history):
        output = item.output
        if isinstance(output, AgentResult) and output.task_id == selected_ref:
            metadata = dict(request.metadata)
            metadata["candidate_termination_reason"] = output.termination_reason
            metadata.pop("candidate_artifact", None)
            artifact = output.metadata.get("candidate_artifact")
            if artifact is not None:
                metadata["candidate_artifact"] = artifact
            return replace(
                request,
                candidate=output.final_text,
                candidate_ref=output.task_id,
                metadata=metadata,
            )
    raise WorkflowExecutionError(
        "verifier select_candidate_ref() returned a reference outside the current "
        f"Workflow branch history: {selected_ref!r}"
    )


def _latest_feedback(slot: _ExecutionSlot) -> str:
    for result in reversed(slot.history):
        if isinstance(result.output, VerificationResult):
            return result.output.feedback
    return ""


def _output_text(output: WorkflowStepOutput | None) -> str:
    if output is None:
        return ""
    if isinstance(output, AgentResult):
        return output.final_text
    return output.feedback


def _attach_memory_context(
    *,
    memory: WorkflowMemorySession,
    slot: _ExecutionSlot,
    step_id: str,
    rendered_prompt: str,
    metadata: dict[str, object],
    record_provenance: Callable[[_ExecutionSlot], None],
) -> str:
    memory_context = memory.render_context(
        slot.workflow_input,
        branch_index=slot.branch_index,
        step_id=step_id,
        prompt=rendered_prompt,
    )
    memory_metadata = memory.task_metadata(
        slot.workflow_input,
        branch_index=slot.branch_index,
        step_id=step_id,
    )
    if not isinstance(memory_metadata, Mapping):
        raise WorkflowExecutionError("workflow memory task_metadata() must return a mapping")
    conflicts = sorted(set(metadata).intersection(memory_metadata))
    if conflicts:
        raise WorkflowExecutionError(
            f"workflow memory task metadata conflicts with executor fields: {conflicts}"
        )
    metadata.update(memory_metadata)
    record_provenance(slot)
    if memory_context:
        # Environment-backed runtimes replace `AgentTask.prompt` with the
        # environment-authored observation, so the context also travels
        # through metadata for the runtime to attach to the first model
        # message. `invoke_environment_init` strips it before the
        # environment sees metadata.
        metadata["agent_memory_context"] = memory_context
        return f"{rendered_prompt}\n\n{memory_context}"
    return rendered_prompt


def _build_agent_task(
    workflow: WorkflowPlan,
    slot: _ExecutionSlot,
    *,
    memory: WorkflowMemorySession | None,
    record_provenance: Callable[[_ExecutionSlot], None],
) -> AgentTask:
    step = workflow.get_step(slot.current_step)
    role = workflow.get_role(step.role)
    iteration = slot.step_counts.get(step.id, 0) + 1
    task_id = _invocation_id(slot, step.id, iteration)
    metadata = _invocation_metadata(slot, step.id, iteration, workflow.name)
    metadata.update({"actor": "solver", "role": role.id})
    template = step.input_template
    if template is None:
        template = role.input_template
    if template is None:
        template = (
            "{problem}\n\nRequired branch outputs (JSON):\n{inputs}"
            if slot.named_inputs
            else "{problem}"
        )
    rendered_prompt = _render_template(
        template,
        slot=slot,
        candidate_from=step.candidate_from,
        iteration=iteration,
        request_id=task_id,
        role_id=role.id,
        model=role.model,
        tools=role.tools,
    )
    # Memory is an agent-facing context layer. Environments that validate
    # the public task instruction (for example Robotics) must still see
    # the unaugmented prompt when they initialize their episode.
    metadata["environment_user_prompt"] = rendered_prompt
    if slot.named_inputs is not None:
        metadata["session_id"] = task_id
        metadata["workflow_join_inputs"] = {
            name: {"task_id": value.task_id, "text": value.final_text}
            for name, value in slot.named_inputs.items()
        }
    if memory is not None:
        rendered_prompt = _attach_memory_context(
            memory=memory,
            slot=slot,
            step_id=step.id,
            rendered_prompt=rendered_prompt,
            metadata=metadata,
            record_provenance=record_provenance,
        )
    if role.prompt_ref is not None:
        from alphaapollo.prompts import prompt_digest, resolve_prompt

        prompt = resolve_prompt(role.prompt_ref)
        metadata.update(
            prompt_ref=prompt.prompt_ref,
            prompt_version=prompt.version,
            prompt_digest=prompt_digest(role.system_prompt, rendered_prompt),
        )
    return AgentTask(
        task_id=task_id,
        system=role.system_prompt,
        prompt=rendered_prompt,
        model=role.model,
        routing_key=(
            f"{slot.workflow_input.input_id}:{workflow.name}:{step.id}:iteration-{iteration}"
        ),
        tools=role.tools,
        metadata=metadata,
        task_payload=_thaw_json(slot.workflow_input.task_payload),
        branch_id=(
            f"role-{step.id}" if slot.named_inputs is not None else f"branch-{slot.branch_index}"
        ),
        round_index=iteration - 1,
        sample_id=slot.branch_index,
    )


def _build_verification_request(
    workflow: WorkflowPlan,
    slot: _ExecutionSlot,
) -> VerificationRequest:
    step = workflow.get_step(slot.current_step)
    iteration = slot.step_counts.get(step.id, 0) + 1
    request_id = _invocation_id(slot, step.id, iteration)
    candidate_result = _candidate_result(slot, step.candidate_from)
    metadata = _invocation_metadata(slot, step.id, iteration, workflow.name)
    if candidate_result is not None:
        metadata["candidate_termination_reason"] = candidate_result.termination_reason
        artifact = candidate_result.metadata.get("candidate_artifact")
        if artifact is not None:
            metadata["candidate_artifact"] = artifact
        runtime_seconds = candidate_result.metadata.get("runtime_seconds")
        if (
            isinstance(runtime_seconds, (int, float))
            and not isinstance(runtime_seconds, bool)
            and runtime_seconds >= 0
        ):
            metadata["candidate_runtime_seconds"] = float(runtime_seconds)
    else:
        metadata.pop("candidate_termination_reason", None)
    return VerificationRequest(
        request_id=request_id,
        problem=slot.workflow_input.problem,
        candidate=(
            candidate_result.final_text
            if candidate_result is not None
            else slot.workflow_input.problem
        ),
        metadata=metadata,
        candidate_ref=(candidate_result.task_id if candidate_result is not None else None),
        branch_id=f"branch-{slot.branch_index}",
        round_index=iteration - 1,
        sample_id=slot.branch_index,
        routing_key=(
            f"{slot.workflow_input.input_id}:{workflow.name}:{step.id}:iteration-{iteration}"
        ),
    )
