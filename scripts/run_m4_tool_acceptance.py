#!/usr/bin/env python3
"""Run repeatable real-model acceptance for issue #143 M4.2.

Each case advertises only the schemas needed to create its workspace fixture and
exercise one target public tool. Every seed writes a self-contained evidence
record with the provider-preserved structured calls, normalized requests,
canonical execution records, model feedback transcript, final answer, and
container cleanup result.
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
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keep the documented ``python scripts/run_m4_tool_acceptance.py`` entrypoint
# importable when Python sets ``sys.path[0]`` to ``scripts/``.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.common.environment import (
    AgentEnvironment,
    AgentRuntimeEnvironmentAdapter,
    GatewayToolBridge,
    ToolBridgeResult,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.execution import ExecutionRuntime, ToolGateway
from alphaapollo.common.execution.tools import get_tool_spec
from alphaapollo.common.generation import (
    GenerationBackend,
    GenerationRequest,
    GenerationResponse,
    OpenAICompatibleBackend,
)
from alphaapollo.reasoning.runtimes import AgentResult, AgentTask, AlphaApolloAgentRuntime
from alphaapollo.reasoning.session import build_store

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


class RecordingBackend:
    """Retain the backend-neutral response that preserves raw tool-call JSON."""

    def __init__(self, delegate: GenerationBackend) -> None:
        self.delegate = delegate
        self.requests: list[dict[str, Any]] = []
        self.responses: list[dict[str, Any]] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(_generation_request_payload(request))
        response = self.delegate.generate(request)
        self.responses.append(_generation_response_payload(response))
        return response


class RecordingBridge:
    """Capture canonical bridge results without changing the production bridge."""

    def __init__(self, delegate: GatewayToolBridge) -> None:
        self.delegate = delegate
        self.results: list[ToolBridgeResult] = []

    def dispatch(self, action: Any, context: Any) -> ToolBridgeResult:
        result = self.delegate.dispatch(action, context)
        self.results.append(result)
        return result

    def close(self) -> None:
        self.delegate.close()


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
    bridge_results: Sequence[ToolBridgeResult],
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


def _runtime(
    backend: GenerationBackend,
    args: argparse.Namespace,
    store: Any,
    recorded: list[ToolBridgeResult],
    *,
    actor: str,
    session_id: str,
    seed: int,
    schemas: tuple[dict[str, Any], ...],
    allowed_tool_ids: tuple[str, ...],
) -> AlphaApolloAgentRuntime:
    def env_factory(round_index: int = 0) -> AgentRuntimeEnvironmentAdapter:
        bridge = RecordingBridge(
            GatewayToolBridge(
                ToolGateway(runtime=ExecutionRuntime()),
                max_tool_calls=args.max_tool_calls,
                allowed_tool_ids=allowed_tool_ids,
            )
        )
        bridge.results = recorded
        env = AgentEnvironment(
            tool_bridge=bridge,
            event_sink=TrajectoryEnvironmentEventSink(store),
            execution_mode="isolated",
            tool_timeout_s=args.timeout_s,
        )
        return AgentRuntimeEnvironmentAdapter(
            env,
            session_id=session_id,
            actor=actor,
            branch_id=f"candidate/{actor}",
            round_index=round_index,
            episode_context={"actor": actor, "acceptance": "issue-143-m4.2"},
        )

    return AlphaApolloAgentRuntime(
        backend,
        model=args.model,
        env_factory=env_factory,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        seed=seed,
        tools=schemas,
    )


def _bridge_payload(result: ToolBridgeResult) -> dict[str, Any]:
    try:
        model_feedback = result.observation_text()
    except ValueError:
        # Ordinary assistant turns have no tool observation; retain the raw
        # model text in the evidence stream instead of dropping the attempt.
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


def _agent_result_payload(result: AgentResult) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    for turn in result.turns:
        turns.append(
            {
                "index": turn.index,
                "model_input": [dict(message) for message in turn.model_input],
                "model_output": turn.model_output,
                "finish_reason": turn.finish_reason,
                "tool": (
                    {
                        "request": dict(turn.tool.request),
                        "response": (
                            dict(turn.tool.response) if turn.tool.response is not None else None
                        ),
                        "ok": turn.tool.ok,
                        "error": turn.tool.error,
                    }
                    if turn.tool is not None
                    else None
                ),
                "usage": asdict(turn.usage),
            }
        )
    return {
        "turns": turns,
        "termination_reason": result.termination_reason,
        "tool_calls": result.tool_calls,
        "tool_failures": result.tool_failures,
        "usage": asdict(result.usage),
        "final_response": result.final_text,
    }


def _generation_request_payload(request: GenerationRequest) -> dict[str, Any]:
    return {
        "model": request.model,
        "messages": [dict(message) for message in request.messages],
        "sampling": asdict(request.sampling),
        "tools": [dict(tool) for tool in request.tools],
        "tool_choice": request.tool_choice,
        "provider_options": dict(request.provider_options),
    }


def _generation_response_payload(response: GenerationResponse) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": candidate.content,
                "reasoning_content": candidate.reasoning_content,
                "finish_reason": candidate.finish_reason,
                "tool_calls": [call.to_openai_tool_call() for call in candidate.tool_calls],
            }
            for candidate in response.candidates
        ],
        "usage": dict(response.usage),
        "backend_metadata": dict(response.backend_metadata),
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
    delegate: GenerationBackend,
    output: Path,
) -> dict[str, Any]:
    attempt_dir = output / "cases" / case.target / f"seed-{seed}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    store = build_store(attempt_dir / "trajectory.jsonl", attempt_dir / "artifacts")
    backend = RecordingBackend(delegate)
    bridge_results: list[ToolBridgeResult] = []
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
            actor="solver",
            session_id=f"m4-{case.target}-seed-{seed}",
            seed=seed,
            schemas=schemas,
            allowed_tool_ids=case.tools,
        )
        result = runtime.run(AgentTask(system=_SYSTEM, prompt=case.prompt))
    except Exception as exc:  # noqa: BLE001 - evidence must retain provider/runtime failures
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
    delegate: GenerationBackend,
    output: Path,
) -> dict[str, Any]:
    attempt_dir = output / "v2_python" / actor
    store = build_store(attempt_dir / "trajectory.jsonl", attempt_dir / "artifacts")
    backend = RecordingBackend(delegate)
    bridge_results: list[ToolBridgeResult] = []
    containers_before = _apollo_containers()
    error: str | None = None
    result: AgentResult | None = None
    try:
        runtime = _runtime(
            backend,
            args,
            store,
            bridge_results,
            actor=actor,
            session_id=f"m4-v2-python-{actor}",
            seed=seed,
            schemas=(),
            allowed_tool_ids=("python",),
        )
        result = runtime.run(
            AgentTask(system=_TAG_SYSTEM, prompt="What is 6*7? Run Python before answering.")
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
    delegate = OpenAICompatibleBackend(base_url=args.base_url, api_key=args.api_key)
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

    tag_results: list[dict[str, Any]] = []
    if not args.skip_tag_regression:
        for actor in ("solver", "verifier"):
            print(f"[v2-python] actor={actor}", flush=True)
            tag_results.append(_run_tag_regression(actor, seeds[0], args, delegate, output))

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
