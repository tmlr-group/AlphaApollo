#!/usr/bin/env python3
"""Run repeatable real-model acceptance for issue #143 M4.2.

The runner exercises the canonical issue-#184 composition path:

    Workflow -> AgentRuntime -> Generation -> Environment -> ToolGateway

Each case advertises only the schemas needed to create its workspace fixture and
exercise one target public tool. Every seed writes a self-contained evidence
record with provider-preserved structured calls, normalized requests, canonical
execution records, the model feedback transcript, the final answer, and cleanup.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keep the documented ``python scripts/run_m4_tool_acceptance.py`` entrypoint
# importable when Python sets ``sys.path[0]`` to ``scripts/``.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.reasoning.runtime import AgentResult, AgentTask, AlphaApolloAgentRuntime
from alphaapollo.workflows import (
    CONFIG_VERSION,
    RoleConfig,
    StepConfig,
    Workflow,
    WorkflowConfig,
    WorkflowExecutor,
    WorkflowInput,
)

PUBLIC_TOOL_IDS = ("read", "bash", "edit", "write", "grep", "find", "ls")
_SYSTEM = (
    "You are validating a coding workspace. Follow the requested tool sequence exactly, "
    "make at most one structured tool call per turn, inspect every tool result, and only "
    "then give the requested final response. Never pretend a tool succeeded."
)
_TAG_SYSTEM = (
    "You are a careful mathematician. You must run Python by emitting exactly one "
    "<python_code>...</python_code> block, inspect its <tool_response>, and then give "
    "the final answer in \\boxed{...}."
)


@dataclass(frozen=True, slots=True)
class AcceptanceCase:
    target: str
    tools: tuple[str, ...]
    prompt: str
    expected_final: str


CASES = (
    AcceptanceCase(
        target="bash",
        tools=("bash",),
        prompt=(
            "Use bash to compute 987654321 * 123456789 exactly. After reading the tool "
            "result, put the exact integer in your final response."
        ),
        expected_final="121932631112635269",
    ),
    AcceptanceCase(
        target="write",
        tools=("write",),
        prompt=(
            "Use write to create notes.txt containing exactly M4_WRITE_SENTINEL_9f2c "
            "followed by a newline. If the tool succeeds, answer WRITE_DONE."
        ),
        expected_final="WRITE_DONE",
    ),
    AcceptanceCase(
        target="read",
        tools=("write", "read"),
        prompt=(
            "First use write to create read_case.txt containing READ_SENTINEL_7ab3. "
            "Then use read on read_case.txt. Include READ_SENTINEL_7ab3 in the final "
            "response only after seeing it in the read result."
        ),
        expected_final="READ_SENTINEL_7ab3",
    ),
    AcceptanceCase(
        target="edit",
        tools=("write", "edit", "read"),
        prompt=(
            "Use write to create edit_case.txt containing status=old. Then use edit "
            "with oldText status=old and newText status=new. Finally read the file and "
            "include status=new in the final response."
        ),
        expected_final="status=new",
    ),
    AcceptanceCase(
        target="grep",
        tools=("write", "grep"),
        prompt=(
            "Use write to create logs/events.txt with two lines: alpha and "
            "GREP_SENTINEL_c481. Then use grep with a literal pattern to locate "
            "GREP_SENTINEL_c481 and include that sentinel in the final response."
        ),
        expected_final="GREP_SENTINEL_c481",
    ),
    AcceptanceCase(
        target="find",
        tools=("write", "find"),
        prompt=(
            "Use write to create src/m4_target.py containing print('ok'). Then use find "
            "with pattern **/*.py from path . and include src/m4_target.py in the final "
            "response."
        ),
        expected_final="src/m4_target.py",
    ),
    AcceptanceCase(
        target="ls",
        tools=("write", "ls"),
        prompt=(
            "Use write to create listing/m4_entry.txt containing listed. Then use ls on "
            "listing and include m4_entry.txt in the final response."
        ),
        expected_final="m4_entry.txt",
    ),
)


@dataclass(frozen=True, slots=True)
class _DirectGenerationResponse:
    """Direct-response projection used only for the pre-#189 Common backend."""

    request_id: str
    group_id: str
    sample_id: int
    content: str
    reasoning_content: str | None = None
    finish_reason: str | None = None
    tool_calls: tuple[object, ...] = ()
    usage: Mapping[str, Any] = field(default_factory=dict)
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)


class _LegacyGenerationBatchAdapter:
    """Keep this executable usable until #189 is the repository baseline.

    The canonical Runtime sees only the one-request/one-response batch contract.
    This script-local adapter can be deleted as soon as Common exposes
    ``OpenAICompatibleGenerationBackend`` on the target branch.
    """

    def __init__(self, delegate: object) -> None:
        self._delegate = delegate

    def generate_batch(self, requests: Sequence[object]) -> list[_DirectGenerationResponse]:
        from alphaapollo.common.generation.types import GenerationRequest, SamplingOptions

        responses: list[_DirectGenerationResponse] = []
        for request in requests:
            sampling = request.sampling  # type: ignore[attr-defined]
            legacy_request = GenerationRequest(
                model=request.model,  # type: ignore[attr-defined]
                messages=request.messages,  # type: ignore[attr-defined]
                sampling=SamplingOptions(
                    temperature=sampling.temperature,
                    max_tokens=sampling.max_tokens,
                    n=1,
                ),
                tools=getattr(request, "tools", ()),
                tool_choice=getattr(request, "tool_choice", None),
                provider_options=getattr(request, "provider_options", {}),
            )
            response = self._delegate.generate(legacy_request)  # type: ignore[attr-defined]
            candidates = tuple(getattr(response, "candidates", ()))
            if len(candidates) != 1:
                raise RuntimeError(
                    "legacy OpenAI-compatible backend must return exactly one candidate"
                )
            candidate = candidates[0]
            responses.append(
                _DirectGenerationResponse(
                    request_id=request.request_id,  # type: ignore[attr-defined]
                    group_id=request.group_id,  # type: ignore[attr-defined]
                    sample_id=request.sample_id,  # type: ignore[attr-defined]
                    content=candidate.content,
                    reasoning_content=getattr(candidate, "reasoning_content", None),
                    finish_reason=getattr(candidate, "finish_reason", None),
                    tool_calls=tuple(getattr(candidate, "tool_calls", ()) or ()),
                    usage=dict(getattr(response, "usage", {}) or {}),
                    backend_metadata=dict(getattr(response, "backend_metadata", {}) or {}),
                )
            )
        return responses

    def close(self) -> None:
        _close_generation_backend(self._delegate)


class RecordingBackend:
    """Retain backend-neutral direct requests and responses as JSON evidence."""

    def __init__(self, delegate: object) -> None:
        self.delegate = delegate
        self.requests: list[dict[str, Any]] = []
        self.responses: list[dict[str, Any]] = []

    def generate_batch(self, requests: Sequence[object]) -> list[object]:
        materialized = tuple(requests)
        self.requests.extend(_generation_request_payload(request) for request in materialized)
        responses = list(self.delegate.generate_batch(materialized))  # type: ignore[attr-defined]
        self.responses.extend(_generation_response_payload(response) for response in responses)
        return responses


class RecordingBridge:
    """Capture canonical bridge results without changing the production bridge."""

    def __init__(self, delegate: object, results: list[Any]) -> None:
        self.delegate = delegate
        self.results = results

    def dispatch(self, action: Any, context: Any) -> Any:
        result = self.delegate.dispatch(action, context)  # type: ignore[attr-defined]
        self.results.append(result)
        return result

    def close(self) -> None:
        self.delegate.close()  # type: ignore[attr-defined]


class _ToolEnvironment:
    """Environment-owned provider projection for the canonical singular Runtime."""

    def __init__(self, environment: object) -> None:
        self._environment = environment

    def init(self, context: object) -> object:
        return self._environment.init(context)  # type: ignore[attr-defined, no-any-return]

    def step(self, action: object) -> object:
        return self._environment.step(action)  # type: ignore[attr-defined, no-any-return]

    def project_response(self, response: object) -> dict[str, Any]:
        message = _generation_response_message(response)
        return {
            "id": getattr(response, "request_id", None),
            "choices": [
                {
                    "message": message,
                    "finish_reason": getattr(response, "finish_reason", None),
                }
            ],
            "usage": dict(getattr(response, "usage", {}) or {}),
            "backend_metadata": dict(getattr(response, "backend_metadata", {}) or {}),
        }

    def continuation_messages(
        self, response: object, transition: object
    ) -> tuple[Mapping[str, Any], ...]:
        if bool(getattr(transition, "done", False)):
            return ()
        assistant = _generation_response_message(response)
        calls = assistant.get("tool_calls", [])
        metadata = getattr(transition, "metadata", {}) or {}
        request = metadata.get("tool_request") if isinstance(metadata, Mapping) else None
        call_id = request.get("call_id") if isinstance(request, Mapping) else None
        matching = [call for call in calls if call.get("id") == call_id]
        observation = str(getattr(transition, "observation", "") or "")
        if len(matching) == 1 and isinstance(call_id, str) and call_id:
            assistant["tool_calls"] = matching
            return (
                assistant,
                {"role": "tool", "tool_call_id": call_id, "content": observation},
            )
        assistant.pop("tool_calls", None)
        return (assistant, {"role": "user", "content": observation})

    def terminate(self, reason: str = "runtime_requested") -> None:
        self._environment.terminate(reason)  # type: ignore[attr-defined]

    def close(self) -> None:
        self._environment.close()  # type: ignore[attr-defined]


def parse_seeds(value: str) -> tuple[int, ...]:
    seeds: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start < 0 or end < start:
                raise ValueError(f"invalid seed range {item!r}")
            seeds.extend(range(start, end + 1))
        else:
            seed = int(item)
            if seed < 0:
                raise ValueError("seeds must be non-negative")
            seeds.append(seed)
    unique = tuple(dict.fromkeys(seeds))
    if not unique:
        raise ValueError("at least one seed is required")
    return unique


def classify_attempt(
    case: AcceptanceCase,
    result: AgentResult,
    bridge_results: Sequence[Any],
    *,
    cleanup_clean: bool,
) -> str:
    if not cleanup_clean:
        return "cleanup_failure"
    target = [
        item for item in bridge_results if item.request and item.request.tool_id == case.target
    ]
    if any(item.error is not None for item in bridge_results):
        return "parse_failure"
    if not target:
        return "no_call"
    if not any(item.response is not None and item.response.exit_code == 0 for item in target):
        return "execution_failure"
    if case.expected_final not in result.final_text:
        return "result_not_consumed"
    return "success"


def _build_store(jsonl_path: Path, artifact_root: Path) -> Any:
    """Build durable evidence without depending on the removed session facade."""

    from alphaapollo.common.execution import ArtifactStore
    from alphaapollo.common.trajectory import TrajectoryStore

    return TrajectoryStore(
        jsonl_path=Path(jsonl_path),
        artifacts=ArtifactStore(Path(artifact_root)),
    )


def _new_openai_backend(*, base_url: str, api_key: str) -> object:
    """Prefer #189's backend while retaining a temporary old-base executable path."""

    try:
        from alphaapollo.common.generation import OpenAICompatibleGenerationBackend
    except ImportError:
        from alphaapollo.common.generation import OpenAICompatibleBackend

        return _LegacyGenerationBatchAdapter(
            OpenAICompatibleBackend(base_url=base_url, api_key=api_key)
        )
    return OpenAICompatibleGenerationBackend(base_url=base_url, api_key=api_key)


def _close_generation_backend(backend: object) -> None:
    close = getattr(backend, "close", None)
    if callable(close):
        close()
        return
    client = getattr(backend, "_client", None)
    close = getattr(client, "close", None)
    if callable(close):
        close()


def _runtime(
    backend: object,
    args: argparse.Namespace,
    store: Any,
    recorded: list[Any],
    *,
    seed: int,
    schemas: tuple[dict[str, Any], ...],
    allowed_tool_ids: tuple[str, ...],
) -> AlphaApolloAgentRuntime:
    from alphaapollo.common.environment import (
        DefaultEnvironment,
        GatewayToolBridge,
        TrajectoryEnvironmentEventSink,
    )
    from alphaapollo.common.execution import ExecutionRuntime, ToolGateway

    def environment_factory(_task: AgentTask) -> _ToolEnvironment:
        bridge = RecordingBridge(
            GatewayToolBridge(
                ToolGateway(runtime=ExecutionRuntime()),
                max_tool_calls=args.max_tool_calls,
                allowed_tool_ids=allowed_tool_ids,
            ),
            recorded,
        )
        environment = DefaultEnvironment(
            tool_bridge=bridge,
            event_sink=TrajectoryEnvironmentEventSink(store),
            execution_mode="isolated",
            tool_timeout_s=args.timeout_s,
        )
        return _ToolEnvironment(environment)

    return AlphaApolloAgentRuntime(
        backend,
        model=args.model,
        environment_factory=environment_factory,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        seed=seed,
        tools=schemas,
    )


def _run_agent(
    runtime: AlphaApolloAgentRuntime,
    *,
    input_id: str,
    actor: str,
    system: str,
    prompt: str,
    model: str,
    tool_ids: tuple[str, ...],
) -> AgentResult:
    """Run one canonical top-level Workflow step and return its Agent result."""

    workflow = Workflow.from_config(
        WorkflowConfig(
            version=CONFIG_VERSION,
            name="m4_tool_acceptance",
            roles=(
                RoleConfig(
                    id=actor,
                    target="acceptance_runtime",
                    system_prompt=system,
                    model=model,
                    tools=tool_ids,
                ),
            ),
            steps=(StepConfig(id="run", kind="agent", role=actor, output=True),),
            entry_step="run",
        )
    )
    result = WorkflowExecutor(
        workflow,
        {"acceptance_runtime": runtime},
        {},
    ).run(
        WorkflowInput(
            input_id=input_id,
            problem=prompt,
            metadata={
                "session_id": input_id,
                "actor": actor,
                "branch_id": f"candidate/{actor}",
                "acceptance": "issue-143-m4.2",
            },
        )
    )
    if not isinstance(result.output, AgentResult):
        raise RuntimeError("single-agent acceptance Workflow returned no AgentResult")
    return result.output


def _generation_response_message(response: object) -> dict[str, Any]:
    content = getattr(response, "content", None)
    if not isinstance(content, str):
        raise TypeError("Generation response content must be a string")
    message: dict[str, Any] = {"role": "assistant", "content": content}
    reasoning = getattr(response, "reasoning_content", None)
    if isinstance(reasoning, str):
        message["reasoning_content"] = reasoning
    calls = tuple(getattr(response, "tool_calls", ()) or ())
    if calls:
        message["tool_calls"] = [_wire_tool_call(call) for call in calls]
    return message


def _wire_tool_call(call: object) -> dict[str, Any]:
    renderer = getattr(call, "to_openai_tool_call", None)
    if callable(renderer):
        rendered = renderer()
        if not isinstance(rendered, Mapping):
            raise TypeError("tool call renderer must return a mapping")
        return dict(rendered)
    if isinstance(call, Mapping):
        return dict(call)
    call_id = getattr(call, "id", None)
    name = getattr(call, "name", None)
    arguments = getattr(call, "arguments", None)
    if not all(isinstance(value, str) for value in (call_id, name, arguments)):
        raise TypeError("Generation tool call is malformed")
    return {
        "id": call_id,
        "type": getattr(call, "type", "function"),
        "function": {"name": name, "arguments": arguments},
    }


def _bridge_payload(result: Any) -> dict[str, Any]:
    try:
        model_feedback = result.observation_text()
    except ValueError:
        model_feedback = result.model_output or result.refusal_message or ""
    return {
        "request": (
            {
                "call_id": result.request.call_id,
                "tool_id": result.request.tool_id,
                "arguments": dict(result.request.arguments),
                "source": result.request.source,
            }
            if result.request is not None
            else None
        ),
        "response": (
            {
                "call_id": result.response.call_id,
                "tool_id": result.response.tool_id,
                "stdout": result.response.stdout,
                "stderr": result.response.stderr,
                "exit_code": result.response.exit_code,
                "artifacts": [ref.model_dump(mode="json") for ref in result.response.artifacts],
            }
            if result.response is not None
            else None
        ),
        "error": (
            {
                "stage": result.error.stage,
                "code": result.error.code,
                "message": result.error.message,
            }
            if result.error is not None
            else None
        ),
        "record": result.record.model_dump(mode="json") if result.record is not None else None,
        "model_feedback": model_feedback,
    }


def _usage_payload(response: object) -> dict[str, int]:
    usage = getattr(response, "usage", {}) or {}
    if not isinstance(usage, Mapping):
        return {"prompt_tokens": 0, "completion_tokens": 0}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens", 0))
    completion = usage.get("completion_tokens", usage.get("output_tokens", 0))
    return {
        "prompt_tokens": prompt if isinstance(prompt, int) and not isinstance(prompt, bool) else 0,
        "completion_tokens": (
            completion if isinstance(completion, int) and not isinstance(completion, bool) else 0
        ),
    }


def _result_usage(result: AgentResult) -> dict[str, int]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for turn in result.turns:
        current = _usage_payload(turn.generation_response)
        for name in usage:
            usage[name] += current[name]
    return usage


def _result_tool_counts(result: AgentResult) -> tuple[int, int]:
    calls = 0
    failures = 0
    for turn in result.turns:
        metadata = getattr(turn.environment_transition, "metadata", {}) or {}
        if not isinstance(metadata, Mapping) or metadata.get("tool_request") is None:
            continue
        calls += 1
        failures += int(metadata.get("tool_error") is not None)
    return calls, failures


def _turn_payload(turn: object) -> dict[str, Any]:
    request = turn.generation_request  # type: ignore[attr-defined]
    response = turn.generation_response  # type: ignore[attr-defined]
    transition = turn.environment_transition  # type: ignore[attr-defined]
    metadata = getattr(transition, "metadata", {}) or {}
    tool_request = metadata.get("tool_request") if isinstance(metadata, Mapping) else None
    tool_response = metadata.get("tool_response") if isinstance(metadata, Mapping) else None
    tool_error = metadata.get("tool_error") if isinstance(metadata, Mapping) else None
    tool = None
    if tool_request is not None or tool_error is not None:
        tool = {
            "request": dict(tool_request) if isinstance(tool_request, Mapping) else None,
            "response": dict(tool_response) if isinstance(tool_response, Mapping) else None,
            "ok": tool_response is not None and tool_error is None,
            "error": dict(tool_error) if isinstance(tool_error, Mapping) else tool_error,
        }
    return {
        "index": turn.index,  # type: ignore[attr-defined]
        "model_input": [dict(message) for message in request.messages],
        "model_output": response.content,
        "finish_reason": getattr(response, "finish_reason", None),
        "tool": tool,
        "usage": _usage_payload(response),
    }


def _agent_result_payload(result: AgentResult) -> dict[str, Any]:
    tool_calls, tool_failures = _result_tool_counts(result)
    return {
        "task_id": result.task_id,
        "turns": [_turn_payload(turn) for turn in result.turns],
        "termination_reason": result.termination_reason,
        "tool_calls": tool_calls,
        "tool_failures": tool_failures,
        "usage": _result_usage(result),
        "final_response": result.final_text,
    }


def _generation_request_payload(request: object) -> dict[str, Any]:
    sampling = request.sampling  # type: ignore[attr-defined]
    return {
        "request_id": getattr(request, "request_id", None),
        "group_id": getattr(request, "group_id", ""),
        "sample_id": getattr(request, "sample_id", 0),
        "model": request.model,  # type: ignore[attr-defined]
        "messages": [dict(message) for message in request.messages],  # type: ignore[attr-defined]
        "sampling": asdict(sampling),
        "tools": [dict(tool) for tool in getattr(request, "tools", ())],
        "tool_choice": getattr(request, "tool_choice", None),
        "provider_options": dict(getattr(request, "provider_options", {})),
    }


def _generation_response_payload(response: object) -> dict[str, Any]:
    # Accept the old nested record here as well so historical evidence fixtures
    # remain readable while new Runtime turns use the direct response shape.
    candidates = getattr(response, "candidates", None)
    direct = tuple(candidates) if candidates is not None else (response,)
    return {
        "request_id": getattr(response, "request_id", None),
        "group_id": getattr(response, "group_id", ""),
        "sample_id": getattr(response, "sample_id", 0),
        "candidates": [
            {
                "content": candidate.content,
                "reasoning_content": getattr(candidate, "reasoning_content", None),
                "finish_reason": getattr(candidate, "finish_reason", None),
                "tool_calls": [
                    _wire_tool_call(call)
                    for call in tuple(getattr(candidate, "tool_calls", ()) or ())
                ],
            }
            for candidate in direct
        ],
        "usage": dict(getattr(response, "usage", {}) or {}),
        "backend_metadata": dict(getattr(response, "backend_metadata", {}) or {}),
    }


def _apollo_containers() -> set[str]:
    try:
        result = subprocess.run(
            ["podman", "ps", "-a", "--filter", "name=apollo_pod_", "--format", "{{.Names}}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return set()
    return {name for name in result.stdout.splitlines() if name}


def _redacted_endpoint(base_url: str) -> str:
    scheme = base_url.split("://", 1)[0] if "://" in base_url else "unknown"
    return f"{scheme}://<endpoint>/v1"


def _redacted_argv(argv: Sequence[str]) -> list[str]:
    redacted: list[str] = []
    hide_next = False
    for item in argv:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
        elif item == "--api-key":
            redacted.append(item)
            hide_next = True
        elif item.startswith("--api-key="):
            redacted.append("--api-key=<redacted>")
        else:
            redacted.append(item)
    return redacted


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    )
    return result.stdout.strip() or "unknown"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _run_case(
    case: AcceptanceCase,
    seed: int,
    args: argparse.Namespace,
    delegate: object,
    output: Path,
) -> dict[str, Any]:
    from alphaapollo.common.execution.tools import get_tool_spec

    attempt_dir = output / "cases" / case.target / f"seed-{seed}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    store = _build_store(attempt_dir / "trajectory.jsonl", attempt_dir / "artifacts")
    backend = RecordingBackend(delegate)
    bridge_results: list[Any] = []
    schemas = tuple(get_tool_spec(tool_id).to_openai_tool() for tool_id in case.tools)
    containers_before = _apollo_containers()
    error: str | None = None
    result: AgentResult | None = None
    try:
        runtime = _runtime(
            backend,
            args,
            store,
            bridge_results,
            seed=seed,
            schemas=schemas,
            allowed_tool_ids=case.tools,
        )
        result = _run_agent(
            runtime,
            input_id=f"m4-{case.target}-seed-{seed}",
            actor="solver",
            system=_SYSTEM,
            prompt=case.prompt,
            model=args.model,
            tool_ids=case.tools,
        )
    except Exception as exc:  # noqa: BLE001 - evidence retains provider/runtime failures
        error = f"{type(exc).__name__}: {exc}"
    finally:
        store.close()
    leaked = sorted(_apollo_containers() - containers_before)
    cleanup_clean = not leaked
    status = (
        classify_attempt(case, result, bridge_results, cleanup_clean=cleanup_clean)
        if result is not None and error is None
        else "execution_failure"
    )
    payload: dict[str, Any] = {
        "case": asdict(case),
        "seed": seed,
        "status": status,
        "schema": list(schemas),
        "raw_generation_requests": backend.requests,
        "raw_generation_responses": backend.responses,
        "normalized_exchanges": [_bridge_payload(item) for item in bridge_results],
        "agent_result": _agent_result_payload(result) if result is not None else None,
        "runner_error": error,
        "cleanup": {"clean": cleanup_clean, "leaked_containers": leaked},
        "trajectory": str(attempt_dir / "trajectory.jsonl"),
        "artifacts": str(attempt_dir / "artifacts"),
    }
    _write_json(attempt_dir / "evidence.json", payload)
    return payload


def _run_tag_regression(
    actor: str,
    seed: int,
    args: argparse.Namespace,
    delegate: object,
    output: Path,
) -> dict[str, Any]:
    attempt_dir = output / "v2_python" / actor
    store = _build_store(attempt_dir / "trajectory.jsonl", attempt_dir / "artifacts")
    backend = RecordingBackend(delegate)
    bridge_results: list[Any] = []
    containers_before = _apollo_containers()
    error: str | None = None
    result: AgentResult | None = None
    try:
        runtime = _runtime(
            backend,
            args,
            store,
            bridge_results,
            seed=seed,
            schemas=(),
            allowed_tool_ids=("python",),
        )
        result = _run_agent(
            runtime,
            input_id=f"m4-v2-python-{actor}",
            actor=actor,
            system=_TAG_SYSTEM,
            prompt="What is 6*7? Run Python before answering.",
            model=args.model,
            tool_ids=(),
        )
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    finally:
        store.close()
    leaked = sorted(_apollo_containers() - containers_before)
    python_success = any(
        item.request is not None
        and item.request.tool_id == "python"
        and item.response is not None
        and item.response.exit_code == 0
        for item in bridge_results
    )
    success = result is not None and error is None and python_success and "42" in result.final_text
    payload: dict[str, Any] = {
        "actor": actor,
        "seed": seed,
        "status": "success" if success and not leaked else "execution_failure",
        "advertised_schemas": [],
        "raw_generation_requests": backend.requests,
        "raw_generation_responses": backend.responses,
        "normalized_exchanges": [_bridge_payload(item) for item in bridge_results],
        "agent_result": _agent_result_payload(result) if result is not None else None,
        "runner_error": error,
        "cleanup": {"clean": not leaked, "leaked_containers": leaked},
        "trajectory": str(attempt_dir / "trajectory.jsonl"),
    }
    _write_json(attempt_dir / "evidence.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18901/v1")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model", default="qwen3.5-27b")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--seeds", default="0-7")
    parser.add_argument("--cases", default=",".join(PUBLIC_TOOL_IDS))
    parser.add_argument("--output-dir", default="runs/m4_tool_acceptance")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--skip-tag-regression", action="store_true")
    args = parser.parse_args(argv)

    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    selected_ids = tuple(item.strip() for item in args.cases.split(",") if item.strip())
    unknown = sorted(set(selected_ids) - set(PUBLIC_TOOL_IDS))
    if unknown:
        parser.error(f"unknown cases: {', '.join(unknown)}")
    selected = tuple(case for case in CASES if case.target in selected_ids)
    if not selected:
        parser.error("at least one case is required")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(args.output_dir) / run_id
    output.mkdir(parents=True, exist_ok=False)
    delegate = _new_openai_backend(base_url=args.base_url, api_key=args.api_key)
    manifest = {
        "issue": 143,
        "milestone": "M4.2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "command": shlex.join(_redacted_argv([sys.executable, *sys.argv])),
        "model": args.model,
        "endpoint_class": _redacted_endpoint(args.base_url),
        "decoding": {
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "max_turns": args.max_turns,
            "max_tool_calls": args.max_tool_calls,
            "seeds": list(seeds),
        },
        "cases": [asdict(case) for case in selected],
    }
    _write_json(output / "manifest.json", manifest)

    attempts: list[dict[str, Any]] = []
    tag_results: list[dict[str, Any]] = []
    try:
        for case in selected:
            for seed in seeds:
                print(f"[{case.target}] seed={seed}", flush=True)
                attempt = _run_case(case, seed, args, delegate, output)
                attempts.append(
                    {
                        "tool": case.target,
                        "seed": seed,
                        "status": attempt["status"],
                        "evidence": str(
                            output / "cases" / case.target / f"seed-{seed}" / "evidence.json"
                        ),
                    }
                )
                print(f"[{case.target}] seed={seed} -> {attempt['status']}", flush=True)

        if not args.skip_tag_regression:
            for actor in ("solver", "verifier"):
                print(f"[v2-python] actor={actor}", flush=True)
                tag_results.append(_run_tag_regression(actor, seeds[0], args, delegate, output))
    finally:
        _close_generation_backend(delegate)

    counts_by_tool: dict[str, dict[str, int]] = {}
    for case in selected:
        counts = Counter(
            attempt["status"] for attempt in attempts if attempt["tool"] == case.target
        )
        counts_by_tool[case.target] = dict(sorted(counts.items()))
    successful_tools = sorted(
        tool_id for tool_id, counts in counts_by_tool.items() if counts.get("success", 0) >= 1
    )
    tag_ok = args.skip_tag_regression or all(item["status"] == "success" for item in tag_results)
    passed = set(successful_tools) == {case.target for case in selected} and tag_ok
    summary = {
        **manifest,
        "status": "passed" if passed else "failed",
        "attempts": attempts,
        "counts_by_tool": counts_by_tool,
        "successful_tools": successful_tools,
        "v2_python": tag_results,
        "evidence_root": str(output),
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "counts": counts_by_tool}, sort_keys=True))
    print(f"evidence: {output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
