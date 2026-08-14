#!/usr/bin/env python3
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

"""Run one task through several external coding agents and compare the results.

This is the live counterpart to the offline example: it drives the real CLIs
through :class:`ExternalAgentRuntime` and prints what each one actually did, so
the trajectory contract can be checked against agents that behave differently.

    python scripts/run_external_agent_smoke.py --agents claude_code,codex
    python scripts/run_external_agent_smoke.py --agents codex --out runs/smoke

Requires the selected CLIs on PATH and working credentials for each. Every agent
runs in its own temporary workspace; nothing is written to the repository.

The expected answer is compared *after* the run and is never shown to an agent —
it is grading input, not model input.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from shutil import which
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from alphaapollo.reasoning.runtime.agent_runtime import AgentResult, AgentTask  # noqa: E402
from alphaapollo.reasoning.runtime.external import session_factory  # noqa: E402
from alphaapollo.reasoning.runtime.external_agent_runtime import (  # noqa: E402
    ExternalAgentRuntime,
)

# AIME 2024 problem 60, the same record the offline example uses.
PROBLEM = (
    "Every morning Aya goes for a 9-kilometer-long walk and stops at a coffee shop "
    "afterwards. When she walks at a constant speed of s kilometers per hour, the walk "
    "takes her 4 hours, including t minutes spent in the coffee shop. When she walks "
    "s+2 kilometers per hour, the walk takes her 2 hours and 24 minutes, including t "
    "minutes spent in the coffee shop. Suppose Aya walks at s+1/2 kilometers per hour. "
    "Find the number of minutes the walk takes her, including the t minutes spent in "
    "the coffee shop."
)
SYSTEM_PROMPT = (
    "You are a careful mathematician. Verify your arithmetic by running python3 "
    "through your shell tool. End your reply with exactly: Final answer: <number>"
)
EXPECTED_ANSWER = "204"

#: CLI binary and session options per agent. Tool access is granted narrowly:
#: each agent only needs a shell to check its own arithmetic.
AGENTS: dict[str, dict[str, Any]] = {
    "claude_code": {
        "binary": "claude",
        "session": {
            "model": "sonnet",
            "tools": ["Bash"],
            "permission_mode": "bypassPermissions",
            "safe_mode": True,
        },
    },
    "codex": {
        "binary": "codex",
        "session": {"sandbox": "workspace-write"},
    },
    "pi": {
        "binary": "pi",
        "session": {"tool_mode": "allowlist", "tools": ["bash"]},
    },
}


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    selected = [name.strip() for name in arguments.agents.split(",") if name.strip()]
    unknown = [name for name in selected if name not in AGENTS]
    if unknown:
        print(f"unknown agents: {unknown}; available: {sorted(AGENTS)}", file=sys.stderr)
        return 2

    task = AgentTask(
        task_id="aime2024-60-external-smoke",
        system=SYSTEM_PROMPT,
        prompt=PROBLEM,
    )

    rows: list[dict[str, Any]] = []
    for name in selected:
        rows.append(_run_agent(name, task, timeout_s=arguments.timeout, out=arguments.out))

    _print_table(rows)
    failures = [row for row in rows if row["status"] != "ok"]
    if failures:
        print(f"\n{len(failures)} of {len(rows)} agent(s) did not produce a usable result.")
        return 1
    return 0


def _run_agent(name: str, task: AgentTask, *, timeout_s: float, out: Path | None) -> dict[str, Any]:
    spec = AGENTS[name]
    binary = spec["binary"]
    if which(binary) is None:
        print(f"[{name}] skipped: {binary!r} is not on PATH")
        return {"agent": name, "status": "missing_cli"}

    options = {**spec["session"], "timeout_s": timeout_s}
    runtime = ExternalAgentRuntime(
        session_factory(name, options), agent=name, model=str(options.get("model", "default"))
    )
    print(f"[{name}] running (timeout {timeout_s:.0f}s) ...")
    started = time.monotonic()
    try:
        result = runtime.run(task)
    except Exception as exc:  # noqa: BLE001 - one agent must not abort the comparison
        print(f"[{name}] failed: {type(exc).__name__}: {exc}")
        return {"agent": name, "status": "error", "detail": f"{type(exc).__name__}: {exc}"}
    finally:
        runtime.terminate()
    elapsed = time.monotonic() - started

    if out is not None:
        destination = out / f"{name}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(_summary(result), indent=2, default=str))
        print(f"[{name}] trajectory summary written to {destination}")

    tool_calls = sum(len(turn.generation_response.tool_calls) for turn in result.turns)
    return {
        "agent": name,
        "status": "ok" if result.termination_reason == "final" else result.termination_reason,
        "turns": len(result.turns),
        "tool_calls": tool_calls,
        "correct": EXPECTED_ANSWER in result.final_text,
        "trainable": any(turn.generation_response.is_trainable for turn in result.turns),
        "seconds": round(elapsed, 1),
        "final_line": _final_line(result.final_text),
    }


def _summary(result: AgentResult) -> dict[str, Any]:
    return {
        "task_id": result.task_id,
        "termination_reason": result.termination_reason,
        "metadata": dict(result.metadata),
        "final_text": result.final_text,
        "turns": [
            {
                "index": turn.index,
                "text": turn.generation_response.content,
                "reasoning": turn.generation_response.reasoning_content,
                "tool_calls": [
                    {"id": call.id, "name": call.name, "arguments": call.arguments}
                    for call in turn.generation_response.tool_calls
                ],
                "usage": dict(turn.generation_response.usage),
                "observation": turn.environment_transition.observation.to_dict(),
                "done": turn.environment_transition.done,
                "termination_reason": turn.environment_transition.termination_reason,
            }
            for turn in result.turns
        ],
    }


def _final_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:60] if lines else ""


def _print_table(rows: Sequence[dict[str, Any]]) -> None:
    print()
    header = (
        f"{'agent':<14}{'status':<10}{'turns':>6}{'tools':>7}{'correct':>9}{'sec':>7}  final line"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        if row["status"] in {"missing_cli", "error"}:
            print(
                f"{row['agent']:<14}{row['status']:<10}{'-':>6}{'-':>7}{'-':>9}{'-':>7}  "
                f"{row.get('detail', '')[:60]}"
            )
            continue
        print(
            f"{row['agent']:<14}{row['status']:<10}{row['turns']:>6}{row['tool_calls']:>7}"
            f"{str(row['correct']):>9}{row['seconds']:>7}  {row['final_line']}"
        )
    print()
    print(f"expected answer: {EXPECTED_ANSWER} (compared after the run, never shown to an agent)")
    trainable = [row["agent"] for row in rows if row.get("trainable")]
    if trainable:
        print(f"WARNING: {trainable} reported trainable turns; external text must never be.")
    else:
        print("all external turns are correctly marked non-trainable")


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_external_agent_smoke.py",
        description="Run one task through several external coding agents and compare them.",
    )
    parser.add_argument(
        "--agents",
        default="claude_code,codex",
        help=f"comma-separated agents to run; available: {','.join(sorted(AGENTS))}",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="per-agent timeout in seconds")
    parser.add_argument(
        "--out", type=Path, default=None, help="directory for per-agent trajectory summaries"
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
