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

Drives a served model through the production stack and prints the evidence the
issue asks for: the schemas that were sent, the raw structured response, the
normalized ``ToolRequest``, the execution record, the final answer, and the
container cleanup check.

    python scripts/demo_structured_tool_call.py \\
        --base-url http://127.0.0.1:18901/v1 --model qwen3.5-27b

The chain is the production one -- nothing here is demo-only:

    Generation -> AgentRuntime -> Environment -> ToolGateway -> ExecutionRuntime
    -> rootless Podman -> <tool_response> -> the same model loop -> final answer

``--tag-regression`` runs the v2 ``<python_code>`` path for both actors instead,
so the compatibility path can be shown to still work from the same script.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from alphaapollo.common.environment import (
    AgentEnvironment,
    AgentRuntimeEnvironmentAdapter,
    GatewayToolBridge,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.execution import ExecutionRuntime, ToolGateway
from alphaapollo.common.execution.tools import get_tool_spec
from alphaapollo.common.generation import OpenAICompatibleBackend
from alphaapollo.reasoning.runtimes import AgentTask, AlphaApolloAgentRuntime
from alphaapollo.reasoning.session import build_store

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


def _apollo_containers() -> set[str]:
    result = subprocess.run(
        ["podman", "ps", "-a", "--filter", "name=apollo_pod_", "--format", "{{.Names}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return {name for name in result.stdout.splitlines() if name}


def _runtime(
    backend: OpenAICompatibleBackend,
    args: argparse.Namespace,
    store: Any,
    *,
    actor: str,
    tools: tuple[dict[str, Any], ...],
    allowed_tool_ids: tuple[str, ...],
) -> AlphaApolloAgentRuntime:
    def env_factory(round_index: int = 0) -> AgentRuntimeEnvironmentAdapter:
        gateway = ToolGateway(runtime=ExecutionRuntime())
        bridge = GatewayToolBridge(
            gateway,
            max_tool_calls=args.max_tool_calls,
            allowed_tool_ids=allowed_tool_ids,
        )
        env = AgentEnvironment(
            tool_bridge=bridge,
            event_sink=TrajectoryEnvironmentEventSink(store),
            execution_mode="isolated",
            tool_timeout_s=args.timeout_s,
        )
        return AgentRuntimeEnvironmentAdapter(
            env,
            session_id=args.session_id,
            actor=actor,
            branch_id=f"candidate/{actor}",
            round_index=round_index,
            episode_context={"actor": actor},
        )

    return AlphaApolloAgentRuntime(
        backend,
        model=args.model,
        env_factory=env_factory,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        seed=args.seed,
        tools=tools,
    )


def _report(title: str, result: Any, *, schemas: tuple[dict[str, Any], ...]) -> None:
    print(f"\n===== {title} =====")
    print(f"advertised tools: {[tool['function']['name'] for tool in schemas]}")
    for turn in result.turns:
        print(f"\n-- turn {turn.index}")
        print(f"model output: {turn.model_output!r}")
        if turn.tool is None:
            print("tool: (none)")
            continue
        print(f"normalized request: {json.dumps(turn.tool.request, sort_keys=True)}")
        print(f"execution record:   {json.dumps(turn.tool.response, sort_keys=True)}")
        print(f"ok: {turn.tool.ok}  error: {turn.tool.error}")
    print(f"\ntermination: {result.termination_reason}")
    print(f"tool calls: {result.tool_calls}  failures: {result.tool_failures}")
    print(f"usage: {result.usage.prompt_tokens}+{result.usage.completion_tokens}")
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
    # The task is deliberately one the model cannot answer from memory and one
    # that no other tool would serve better: the final answer is evidence that
    # the tool result actually came back and was read. Listing a directory would
    # prove neither -- an empty workspace answers "0", which is guessable, and
    # `ls` is its own tool.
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

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    store = build_store(output / "trajectory.jsonl", output / "artifacts")
    backend = OpenAICompatibleBackend(base_url=args.base_url, api_key=args.api_key)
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
                runtime = _runtime(
                    backend,
                    args,
                    store,
                    actor=actor,
                    tools=(),
                    allowed_tool_ids=("python",),
                )
                result = runtime.run(
                    AgentTask(
                        system=_TAG_SYSTEM,
                        prompt="What is 6*7? Verify it by running Python first.",
                    )
                )
                _report(f"v2 <python_code> regression: {actor}", result, schemas=())
        else:
            schemas = (get_tool_spec("bash").to_openai_tool(),)
            runtime = _runtime(
                backend,
                args,
                store,
                actor="solver",
                tools=schemas,
                allowed_tool_ids=("bash",),
            )
            result = runtime.run(AgentTask(system=_SOLVER_SYSTEM, prompt=args.prompt))
            _report("structured bash call", result, schemas=schemas)
            if result.tool_calls == 0:
                consumed = False
                print(
                    "\nNOTE: the model answered without calling a tool. "
                    "Re-run or adjust --prompt; this is a model-behavior result, "
                    "not a transport failure.",
                    file=sys.stderr,
                )
            if args.expect:
                # The expected value is not derivable without running the command,
                # so a correct final answer is evidence the result reached the model.
                consumed = args.expect in result.final_text
                print(
                    f"\nresult consumed by the model: "
                    f"{'yes' if consumed else 'NO'} (expected {args.expect!r} "
                    f"in the final answer)"
                )
    finally:
        store.close()

    leaked = _apollo_containers() - containers_before
    print(f"container cleanup: {'clean' if not leaked else f'LEAKED {sorted(leaked)}'}")
    print(f"trajectory: {output / 'trajectory.jsonl'}")
    return 0 if not leaked and consumed else 1


if __name__ == "__main__":
    raise SystemExit(main())
