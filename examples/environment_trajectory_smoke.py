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

"""Generate an inspectable full-content Environment trajectory with fakes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alphaapollo.common.environment import (
    DefaultEnvironment,
    EnvironmentTrajectoryReader,
    ToolBridgeResult,
    TrajectoryEnvironmentEventSink,
)
from alphaapollo.common.execution import (
    ArtifactStore,
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.schemas import ToolCallRecord
from alphaapollo.common.trajectory import TrajectoryStore


class FakeAgentRuntime:
    def respond(self, observation: str) -> str:
        if "<tool_response>" not in observation:
            return (
                "I need an exact numeric result, so I will use Python to avoid "
                "an arithmetic slip.\n"
                "<python_code>\n"
                "result = 204\n"
                "print(result)\n"
                "</python_code>"
            )
        return (
            "The environment returned 204 with a successful exit code. "
            "That confirms the computation, so the final answer is 204."
        )


class FakeResolvedToolBridge:
    """Stand in for a Tool/Sandbox-owned bridge without parsing its protocol."""

    def __init__(self) -> None:
        self._tool_returned = False

    def dispatch(
        self,
        action: object,
        context: ExecutionContext,
    ) -> ToolBridgeResult:
        if not self._tool_returned:
            self._tool_returned = True
            request = ToolRequest(
                call_id="fake-python-call",
                tool_id="python",
                arguments={"code": "result = 204\nprint(result)"},
                source="resolved-fake",
            )
            return ToolBridgeResult(
                request=request,
                response=ToolResponse(
                    call_id=request.call_id,
                    tool_id=request.tool_id,
                    stdout="204\n",
                ),
                record=ToolCallRecord(
                    tool_id=request.tool_id,
                    args=request.arguments,
                    stdout="204\n",
                ),
            )
        return ToolBridgeResult(model_output=str(action))


def run(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    events_path = output_dir / "events.jsonl"
    resolved_path = output_dir / "resolved_trajectory.json"
    if events_path.exists() or resolved_path.exists():
        raise FileExistsError(f"refusing to overwrite an existing smoke trajectory in {output_dir}")

    store = TrajectoryStore(
        jsonl_path=events_path,
        artifacts=ArtifactStore(output_dir / "artifacts"),
    )
    try:
        runtime = FakeAgentRuntime()
        env = DefaultEnvironment(
            tool_bridge=FakeResolvedToolBridge(),
            event_sink=TrajectoryEnvironmentEventSink(store),
            max_steps=3,
        )
        initial, _ = env.init(
            session_id="environment-trajectory-smoke",
            actor="solver",
            branch_id="solver",
            initial_observation="Compute the requested value.",
            episode_context={
                "workflow": "vanilla",
                "model": "fake-agent-runtime",
                "config_version": 1,
                "system_prompt": (
                    "Provide a concise visible rationale, use tools when useful, "
                    "then state the final answer."
                ),
            },
        )
        tool_step = env.step(runtime.respond(initial))
        final_step = env.step(runtime.respond(tool_step["observations"]))
        assert final_step["done"] is True
        env.close()

        view = EnvironmentTrajectoryReader(store).read_session("environment-trajectory-smoke")
        resolved_path.write_text(
            json.dumps(view.export_json(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        store.close()
    return events_path, resolved_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    events_path, resolved_path = run(args.output_dir)
    print(f"events={events_path}")
    print(f"resolved={resolved_path}")


if __name__ == "__main__":
    main()
