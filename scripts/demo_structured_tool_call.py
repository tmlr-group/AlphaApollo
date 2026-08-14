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

"""Real-model structured tool-call demo (#143 M3-Z acceptance evidence).

Drives a served model through the canonical issue-#184 production stack and
prints the advertised schemas, model turns, normalized tool exchange, final
answer, and cleanup result.

    python scripts/demo_structured_tool_call.py \
        --base-url http://127.0.0.1:18901/v1 --model qwen3.5-27b

The chain is:

    Workflow -> AgentRuntime -> Generation -> Environment -> ToolGateway
    -> ExecutionRuntime -> rootless Podman -> model continuation -> final answer

``--tag-regression`` runs the v2 ``<python_code>`` path for both actors instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.reasoning.runtime import AgentResult
from scripts.run_m4_tool_acceptance import (
    _apollo_containers,
    _build_store,
    _close_generation_backend,
    _new_openai_backend,
    _result_tool_counts,
    _result_usage,
    _run_agent,
    _runtime,
    _turn_payload,
)

_SOLVER_SYSTEM = (
    "You are a careful assistant with access to a bash tool that runs inside an "
    "isolated Linux workspace. When a question is easier to answer by running a "
    "command, call the bash tool exactly once, read its result, and only then give "
    "your final answer in plain text."
)
_TAG_SYSTEM = (
    "You are a careful mathematician. You may run Python by emitting a "
    "<python_code>...</python_code> block; its result returns as "
    "<tool_response>...</tool_response> and you then continue before giving the "
    "final answer in \\boxed{...}."
)


def _redact(base_url: str) -> str:
    """Report the endpoint class, never a credential-bearing URL."""

    return base_url.split("://", 1)[0] + "://<endpoint>/v1"


def _report(title: str, result: AgentResult, *, schemas: tuple[dict[str, Any], ...]) -> None:
    print(f"\n===== {title} =====")
    print(f"advertised tools: {[tool['function']['name'] for tool in schemas]}")
    for turn in result.turns:
        payload = _turn_payload(turn)
        print(f"\n-- turn {payload['index']}")
        print(f"model output: {payload['model_output']!r}")
        tool = payload["tool"]
        if tool is None:
            print("tool: (none)")
            continue
        print(f"normalized request: {json.dumps(tool['request'], sort_keys=True)}")
        print(f"execution record:   {json.dumps(tool['response'], sort_keys=True)}")
        print(f"ok: {tool['ok']}  error: {tool['error']}")
    tool_calls, tool_failures = _result_tool_counts(result)
    usage = _result_usage(result)
    print(f"\ntermination: {result.termination_reason}")
    print(f"tool calls: {tool_calls}  failures: {tool_failures}")
    print(f"usage: {usage['prompt_tokens']}+{usage['completion_tokens']}")
    print(f"final answer: {result.final_text!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18901/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="qwen3.5-27b")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-tool-calls", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--session-id", default="m3z-demo")
    parser.add_argument("--output-dir", default="runs/m3z_demo")
    parser.add_argument(
        "--prompt",
        default=(
            "What is 987654321 * 123456789? Use the bash tool to compute it "
            "exactly, then give the number."
        ),
    )
    parser.add_argument(
        "--expect",
        default="121932631112635269",
        help="string the final answer must contain; empty disables the check",
    )
    parser.add_argument(
        "--tag-regression",
        action="store_true",
        help="run the v2 <python_code> path for both actors instead",
    )
    args = parser.parse_args(argv)

    from alphaapollo.common.execution.tools import get_tool_spec

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    store = _build_store(output / "trajectory.jsonl", output / "artifacts")
    backend = _new_openai_backend(base_url=args.base_url, api_key=args.api_key)
    containers_before = _apollo_containers()

    print("model:", args.model)
    print("endpoint:", _redact(args.base_url))
    print(
        "decoding:",
        json.dumps(
            {
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                "max_turns": args.max_turns,
            },
            sort_keys=True,
        ),
    )

    consumed = True
    try:
        if args.tag_regression:
            for actor in ("solver", "verifier"):
                recorded: list[Any] = []
                runtime = _runtime(
                    backend,
                    args,
                    store,
                    recorded,
                    seed=args.seed,
                    schemas=(),
                    allowed_tool_ids=("python",),
                )
                result = _run_agent(
                    runtime,
                    input_id=f"{args.session_id}-{actor}",
                    actor=actor,
                    system=_TAG_SYSTEM,
                    prompt="What is 6*7? Verify it by running Python first.",
                    model=args.model,
                    tool_ids=(),
                )
                _report(f"v2 <python_code> regression: {actor}", result, schemas=())
        else:
            schemas = (get_tool_spec("bash").to_openai_tool(),)
            recorded = []
            runtime = _runtime(
                backend,
                args,
                store,
                recorded,
                seed=args.seed,
                schemas=schemas,
                allowed_tool_ids=("bash",),
            )
            result = _run_agent(
                runtime,
                input_id=args.session_id,
                actor="solver",
                system=_SOLVER_SYSTEM,
                prompt=args.prompt,
                model=args.model,
                tool_ids=("bash",),
            )
            _report("structured bash call", result, schemas=schemas)
            tool_calls, _ = _result_tool_counts(result)
            if tool_calls == 0:
                consumed = False
                print(
                    "\nNOTE: the model answered without calling a tool. "
                    "Re-run or adjust --prompt; this is a model-behavior result, "
                    "not a transport failure.",
                    file=sys.stderr,
                )
            if args.expect:
                consumed = args.expect in result.final_text
                print(
                    f"\nresult consumed by the model: "
                    f"{'yes' if consumed else 'NO'} (expected {args.expect!r} "
                    f"in the final answer)"
                )
    finally:
        store.close()
        _close_generation_backend(backend)

    leaked = _apollo_containers() - containers_before
    print(f"container cleanup: {'clean' if not leaked else f'LEAKED {sorted(leaked)}'}")
    print(f"trajectory: {output / 'trajectory.jsonl'}")
    return 0 if not leaked and consumed else 1


if __name__ == "__main__":
    raise SystemExit(main())
