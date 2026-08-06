"""Composition root for TextGrad, GEPA, and SkillOpt task evaluation.

Learning owns prompt optimization policy. This module connects that policy to
Reasoning's ``AgentRuntime`` and Common's trajectory store without creating a
Learning to Reasoning product-line dependency.

This PR's production task path is deliberately single-turn, text-only, and
no-tool: ``_TextOnlyBridge`` plus ``max_turns=1`` provides an auditable
``AgentRuntime.run(AgentTask)`` replacement for direct model proposals. A
tool-capable or multi-turn task runtime is follow-up scope, not an implied
capability of this builder.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.common.environment import (
    AgentEnvironment,
    AgentRuntimeEnvironmentAdapter,
    ToolBridgeResult,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.execution import ExecutionContext
from alphaapollo.common.generation import OpenAICompatibleBackend
from alphaapollo.common.trajectory import TrajectoryQuery, TrajectoryStore
from alphaapollo.learning.text_opt.budget import Budget
from alphaapollo.learning.text_opt.fitness import DataInst, redact
from alphaapollo.learning.text_opt.main_text_opt import _cfg
from alphaapollo.learning.text_opt.main_text_opt import main_entry as run_text_opt
from alphaapollo.learning.text_opt.sampling import (
    GenerationMessageLLM,
    ProviderOptionsBackend,
    TaskSample,
    UnscorableTaskSample,
)
from alphaapollo.reasoning.answers import extract_boxed_answer
from alphaapollo.reasoning.eval.aime import check_aime_answer, normalize_integer_answer
from alphaapollo.reasoning.runtimes import (
    AgentResult,
    AgentRuntime,
    AgentTask,
    AgentTurn,
    AlphaApolloAgentRuntime,
)
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows import default_solver_system_prompt
from alphaapollo.schema import ProvenanceRef, TrajectoryEvent, TrajectoryEventType

_PROVENANCE = ProvenanceRef(id="workflows.text_opt.task_sampler", version="1")


RuntimeFactory = Callable[[str, TrajectoryStore, float | None], AgentRuntime]


class _PersistedResultError(RuntimeError):
    """Internal typed failure converted to an unscorable persisted sample."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _TextOnlyBridge:
    """Treat every model action as final text while retaining Environment captures."""

    def dispatch(self, action: Any, context: ExecutionContext) -> ToolBridgeResult:
        del context
        if not isinstance(action, str):
            raise TypeError("text-only task environment requires string model output")
        return ToolBridgeResult(model_output=action)


def _capturing_text_environment(
    *,
    store: TrajectoryStore,
    session_id: str,
    branch_id: str,
    round_index: int,
) -> AgentRuntimeEnvironmentAdapter:
    environment = AgentEnvironment(
        tool_bridge=_TextOnlyBridge(),
        event_sink=TrajectoryEnvironmentEventSink(store),
        execution_mode="no_tool",
    )
    return AgentRuntimeEnvironmentAdapter(
        environment,
        session_id=session_id,
        actor="text_opt_task",
        branch_id=branch_id,
        round_index=round_index,
        episode_context={"role": "text_opt_task"},
    )


class RuntimeTaskSampler:
    """Run candidate prompts through ``AgentRuntime`` and persist clean results."""

    def __init__(
        self,
        *,
        runtime_factory: RuntimeFactory,
        trajectory_root: str | Path,
        branch_id: str = "text-opt",
    ) -> None:
        if not branch_id.strip():
            raise ValueError("branch_id must be non-empty")
        self._runtime_factory = runtime_factory
        self._root = Path(trajectory_root).expanduser().resolve()
        self._branch_id = branch_id
        self._lock = threading.Lock()
        self._next_index = 0

    def sample(self, system_prompt: str, problem: str) -> TaskSample:
        return self._sample(system_prompt, problem, timeout_s=None)

    def sample_with_timeout(
        self,
        system_prompt: str,
        problem: str,
        *,
        timeout_s: float,
    ) -> TaskSample:
        """Run one task with a transport deadline bounded by the run meter."""

        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        return self._sample(system_prompt, problem, timeout_s=float(timeout_s))

    def _sample(
        self,
        system_prompt: str,
        problem: str,
        *,
        timeout_s: float | None,
    ) -> TaskSample:
        if not system_prompt.strip() or not problem.strip():
            raise ValueError("system prompt and problem must be non-empty")
        with self._lock:
            index = self._next_index
            self._next_index += 1
        session_id = f"text-opt-sample-{index:06d}-{uuid.uuid4().hex[:8]}"
        run_dir = self._root / session_id
        trajectory_path = run_dir / "traj.jsonl"
        store = build_store(trajectory_path, run_dir / "artifacts")
        validation_error: _PersistedResultError | None = None
        persisted_completion: str | None = None
        try:
            runtime = self._runtime_factory(session_id, store, timeout_s)
            task = AgentTask(
                system=system_prompt,
                prompt=problem,
                metadata={
                    "role": "text_opt_task",
                    "session_id": session_id,
                    "round": 0,
                },
            )
            try:
                result = runtime.run(task)
            except Exception as exc:
                _append_event(
                    store,
                    session_id=session_id,
                    branch_id=self._branch_id,
                    payload={
                        "capture_kind": "runtime_failure",
                        "termination_reason": "error",
                        "error_type": type(exc).__name__,
                    },
                )
                # Preserve the provider/runtime exception type while making
                # the durable failure trajectory discoverable by the metered
                # optimizer boundary.
                try:
                    exc.trajectory_location = str(trajectory_path)
                except (AttributeError, TypeError):
                    pass
                raise
            _persist_result(
                store,
                session_id=session_id,
                branch_id=self._branch_id,
                result=result,
            )
            try:
                persisted_completion = _validate_persisted_result(store, session_id, result)
            except _PersistedResultError as exc:
                validation_error = exc
        finally:
            store.close()

        location = str(trajectory_path)
        if validation_error is not None:
            raise UnscorableTaskSample(validation_error.reason, location)
        if result.termination_reason != "final":
            raise UnscorableTaskSample(result.termination_reason, location)
        if persisted_completion is None:
            raise UnscorableTaskSample("incomplete_trajectory", location)
        tools = tuple(
            {
                "request": dict(turn.tool.request),
                "response": (dict(turn.tool.response) if turn.tool.response is not None else None),
                "ok": turn.tool.ok,
                "error": turn.tool.error,
            }
            for turn in result.turns
            if turn.tool is not None
        )
        return TaskSample(
            completion=persisted_completion,
            termination_reason=result.termination_reason,
            trajectory_location=location,
            usage={
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
            },
            tool_exchanges=tools,
            runtime_result=result,
        )


def _persist_result(
    store: TrajectoryStore,
    *,
    session_id: str,
    branch_id: str,
    result: AgentResult,
) -> None:
    for turn in result.turns:
        interaction = _interaction_record(turn)
        blob = store.put_blob(
            json.dumps(interaction, ensure_ascii=False).encode("utf-8"),
            type_="application/vnd.alphaapollo.model-interaction+json",
            created_by="workflows.text_opt.task_sampler",
            provenance=_PROVENANCE,
        )
        _append_event(
            store,
            session_id=session_id,
            branch_id=branch_id,
            payload={
                "capture_kind": "model_interaction",
                "role": "text_opt_task",
                "round": 0,
                "turn": turn.index,
                "finish_reason": turn.finish_reason,
                "prompt_tokens": turn.usage.prompt_tokens,
                "completion_tokens": turn.usage.completion_tokens,
                "has_tool_call": turn.tool is not None,
                "interaction_ref": blob.model_dump(mode="json"),
            },
            artifacts=[blob],
        )
    _append_event(
        store,
        session_id=session_id,
        branch_id=branch_id,
        payload={
            "capture_kind": "runtime_result",
            "termination_reason": result.termination_reason,
            "turns": len(result.turns),
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "tool_calls": result.tool_calls,
            "tool_failures": result.tool_failures,
        },
    )


def _interaction_record(turn: AgentTurn) -> dict[str, Any]:
    """Return the canonical persisted representation of one runtime turn."""

    return {
        "role": "text_opt_task",
        "round": 0,
        "turn": turn.index,
        "model_input": [dict(message) for message in turn.model_input],
        "model_output": turn.model_output,
        "finish_reason": turn.finish_reason,
        "usage": {
            "prompt_tokens": turn.usage.prompt_tokens,
            "completion_tokens": turn.usage.completion_tokens,
        },
        "tool": (
            None
            if turn.tool is None
            else {
                "request": dict(turn.tool.request),
                "response": dict(turn.tool.response) if turn.tool.response is not None else None,
                "ok": turn.tool.ok,
                "error": turn.tool.error,
            }
        ),
    }


def _append_event(
    store: TrajectoryStore,
    *,
    session_id: str,
    branch_id: str,
    payload: dict[str, Any],
    artifacts: list[Any] | None = None,
) -> None:
    store.append(
        TrajectoryEvent(
            type=TrajectoryEventType.EVIDENCE_ADDED,
            event_id=str(uuid.uuid4()),
            session_id=session_id,
            branch_id=branch_id,
            timestamp=datetime.now(timezone.utc),
            payload=TrajectoryStore.stamp_payload(payload, source_flags=[]),
            provenance=_PROVENANCE,
            artifact_refs=artifacts or [],
        )
    )


def _validate_persisted_result(
    store: TrajectoryStore,
    session_id: str,
    result: AgentResult,
) -> str:
    expected_turns = len(result.turns)
    if expected_turns <= 0:
        raise _PersistedResultError("incomplete_trajectory")
    query = TrajectoryQuery(session_id=session_id)
    events = store.read_events(query)
    clean_events = store.read_events(
        TrajectoryQuery(session_id=session_id, exclude_contaminated=True)
    )
    if [event.event_id for event in clean_events] != [event.event_id for event in events]:
        # Common's neutral filter checks both event payload flags and every
        # attached ArtifactRef. Any filtered event makes the whole task sample
        # ineligible: partial clean views must never reach score_fn.
        raise _PersistedResultError("contaminated_trajectory")
    interaction_events = [
        event for event in events if event.payload.get("capture_kind") == "model_interaction"
    ]
    result_events = [
        event for event in events if event.payload.get("capture_kind") == "runtime_result"
    ]
    if len(interaction_events) != expected_turns or len(result_events) != 1:
        raise _PersistedResultError("incomplete_trajectory")
    if [event.payload.get("turn") for event in interaction_events] != list(range(expected_turns)):
        raise _PersistedResultError("incomplete_trajectory")
    result_payload = result_events[0].payload
    expected_result_payload = {
        "termination_reason": result.termination_reason,
        "turns": expected_turns,
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "tool_calls": result.tool_calls,
        "tool_failures": result.tool_failures,
    }
    if any(result_payload.get(key) != value for key, value in expected_result_payload.items()):
        raise _PersistedResultError("incomplete_trajectory")

    required_interaction_fields = {
        "model_input",
        "model_output",
        "finish_reason",
        "usage",
    }
    persisted_outputs: list[str] = []
    for event, turn in zip(interaction_events, result.turns, strict=True):
        if len(event.artifact_refs) != 1:
            raise _PersistedResultError("incomplete_trajectory")
        ref = event.artifact_refs[0]
        if event.payload.get("interaction_ref") != ref.model_dump(mode="json"):
            raise _PersistedResultError("incomplete_trajectory")
        try:
            interaction = json.loads(store.get_blob(ref))
        except (OSError, TypeError, ValueError):
            raise _PersistedResultError("incomplete_trajectory") from None
        if (
            not isinstance(interaction, Mapping)
            or not required_interaction_fields.issubset(interaction)
            or not isinstance(interaction["model_input"], list)
            or not isinstance(interaction["model_output"], str)
            or not isinstance(interaction["usage"], Mapping)
        ):
            raise _PersistedResultError("incomplete_trajectory")
        expected_interaction = _interaction_record(turn)
        if dict(interaction) != expected_interaction:
            raise _PersistedResultError("incomplete_trajectory")
        expected_event_payload = {
            "turn": turn.index,
            "finish_reason": turn.finish_reason,
            "prompt_tokens": turn.usage.prompt_tokens,
            "completion_tokens": turn.usage.completion_tokens,
            "has_tool_call": turn.tool is not None,
        }
        if any(event.payload.get(key) != value for key, value in expected_event_payload.items()):
            raise _PersistedResultError("incomplete_trajectory")
        persisted_outputs.append(interaction["model_output"])
    if result.final_text != persisted_outputs[-1]:
        raise _PersistedResultError("incomplete_trajectory")
    return persisted_outputs[-1]


def aime_score_fn(inst: DataInst, completion: str) -> tuple[float, str]:
    """Score AIME outside the runtime while keeping feedback free of gold."""

    extracted = extract_boxed_answer(completion)
    normalized = normalize_integer_answer(extracted)
    if normalized is None or not 0 <= normalized <= 999:
        feedback = (
            "FORMAT-INVALID: no \\boxed{N} with integer N in [0, 999] was "
            "found. The prompt must instruct the model to end with \\boxed{N}."
        )
        return 0.0, redact(feedback, inst)
    if check_aime_answer(extracted, str(inst["gold"])) is True:
        return 1.0, redact("CORRECT: the boxed answer matches the reference.", inst)
    feedback = (
        "WRONG: a well-formed boxed answer was produced but it does not match "
        "the reference. The reasoning likely erred; the format is fine."
    )
    return 0.0, redact(feedback, inst)


def _provider_options(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": _strict_bool(spec, "enable_thinking", False)
            }
        }
    }


def _request_timeout(spec: Mapping[str, Any]) -> float:
    value = spec.get("request_timeout_s", 300.0)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("endpoint.request_timeout_s must be finite and positive")
    return float(value)


def _strict_bool(spec: Mapping[str, Any], key: str, default: bool) -> bool:
    value = spec.get(key, default)
    if not isinstance(value, bool):
        raise TypeError(f"endpoint.{key} must be a boolean")
    return value


def _temperature(spec: Mapping[str, Any]) -> float:
    value = spec.get("temperature", 0.0)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("endpoint.temperature must be finite and non-negative")
    return float(value)


def _validate_endpoint(spec: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise TypeError(f"{name} must be a mapping")
    allowed = {
        "base_url",
        "model",
        "api_key",
        "temperature",
        "enable_thinking",
        "request_timeout_s",
        "model_source",
        "server_implementation",
    }
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"unknown {name} fields: {sorted(unknown)}")
    for field in ("base_url", "model"):
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            raise ValueError(f"{name}.{field} must be a non-empty string")
    if "api_key" in spec and not isinstance(spec["api_key"], str):
        raise TypeError(f"{name}.api_key must be a string")
    for field in ("model_source", "server_implementation"):
        if field in spec and not isinstance(spec[field], str):
            raise TypeError(f"{name}.{field} must be a string")
    _strict_bool(spec, "enable_thinking", False)
    _temperature(spec)
    _request_timeout(spec)
    return spec


def _endpoint_identity(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "base_url": spec["base_url"],
        "model": spec["model"],
        "model_source": spec.get("model_source"),
        "server_implementation": spec.get("server_implementation"),
        "temperature": _temperature(spec),
        "enable_thinking": _strict_bool(spec, "enable_thinking", False),
        "request_timeout_s": _request_timeout(spec),
    }


def _build_backend(
    spec: dict[str, Any],
    *,
    timeout_s: float | None = None,
) -> OpenAICompatibleBackend:
    configured_timeout = _request_timeout(spec)
    effective_timeout = (
        configured_timeout if timeout_s is None else min(configured_timeout, timeout_s)
    )
    return OpenAICompatibleBackend(
        base_url=spec["base_url"],
        api_key=spec.get("api_key", "EMPTY"),
        max_retries=0,
        timeout=effective_timeout,
    )


def _build_task_sampler(
    spec: dict[str, Any],
    *,
    max_tokens: int,
    trajectory_root: Path,
) -> RuntimeTaskSampler:
    def runtime_factory(
        session_id: str,
        store: TrajectoryStore,
        timeout_s: float | None,
    ) -> AgentRuntime:
        backend = ProviderOptionsBackend(
            _build_backend(spec, timeout_s=timeout_s),
            _provider_options(spec),
        )
        return AlphaApolloAgentRuntime(
            backend,
            model=spec["model"],
            env_factory=lambda round_index=0: _capturing_text_environment(
                store=store,
                session_id=session_id,
                branch_id="text-opt",
                round_index=round_index,
            ),
            temperature=_temperature(spec),
            max_tokens=max_tokens,
            max_turns=1,
        )

    return RuntimeTaskSampler(
        runtime_factory=runtime_factory,
        trajectory_root=trajectory_root,
    )


def _build_reflection_llm(spec: dict[str, Any], *, max_tokens: int):
    return GenerationMessageLLM(
        _build_backend(spec),
        model=spec["model"],
        temperature=_temperature(spec),
        max_tokens=max_tokens,
        provider_options=_provider_options(spec),
        strip_inline_thinking=_strict_bool(spec, "enable_thinking", False),
        request_timeout_s=_request_timeout(spec),
    )


def main_entry(
    config_path: str,
    *,
    workdir: str | Path | None = None,
) -> dict[str, Any]:
    import yaml

    config_file = Path(config_path).resolve()
    root = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if not isinstance(root, dict):
        raise ValueError("config root must be a mapping")
    cfg = _cfg(root)
    budget = Budget.from_config(cfg.get("budget"))
    endpoint = _validate_endpoint(cfg["endpoint"], name="endpoint")
    reflection_spec = cfg.get("reflection_endpoint")
    if reflection_spec is None:
        reflection_spec = endpoint
    reflection_endpoint = _validate_endpoint(
        reflection_spec,
        name="reflection_endpoint",
    )
    run_root = (
        Path(workdir).expanduser().resolve()
        if workdir is not None
        else (Path.cwd() / "text_opt_runs").resolve()
    )
    sampler = _build_task_sampler(
        endpoint,
        max_tokens=budget.max_tokens,
        trajectory_root=run_root / "trajectories",
    )
    reflection = _build_reflection_llm(
        reflection_endpoint,
        max_tokens=budget.max_tokens,
    )
    result = run_text_opt(
        str(config_file),
        task_llm=sampler,
        reflection_llm=reflection,
        score_fn=aime_score_fn,
        seed_preset_resolver=lambda name: (
            default_solver_system_prompt() if name == "alphaapollo_solver" else None
        ),
        run_identity={
            "task_endpoint": _endpoint_identity(endpoint),
            "reflection_endpoint": _endpoint_identity(reflection_endpoint),
            "score_fn": "alphaapollo.workflows.text_opt.aime_score_fn:v1",
        },
    )
    result["trajectory_root"] = str(run_root / "trajectories")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="unified text optimization entry")
    parser.add_argument("--config", required=True, help="path to a text-opt YAML config")
    parser.add_argument("--out", default=None, help="write the result JSON here")
    parser.add_argument(
        "--workdir",
        default=None,
        help="directory for durable task trajectories and optimizer artifacts",
    )
    args = parser.parse_args()
    result = main_entry(args.config, workdir=args.workdir)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()


__all__ = ["RuntimeTaskSampler", "aime_score_fn", "main", "main_entry"]
