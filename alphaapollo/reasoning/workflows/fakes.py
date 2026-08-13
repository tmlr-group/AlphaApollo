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

"""Deterministic, offline stand-ins for the model backend and the tool executor.

These let VanillaWorkflow and the batch runner execute end to end with no server
and no sandbox, so wiring, control flow (including FAIL -> revise), trajectory
capture, and the report can be tested deterministically. They are NOT accuracy
proxies -- the ``fake`` backend emits canned text, and the fake tool executor
returns a fixed observation. Step 2 swaps these for the real vLLM backend and the
real ``ToolExecutor`` with no change to the workflow.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.generation.types import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)

__all__ = ["FakeToolExecutor", "ScriptedBackend"]

Responder = Callable[[Sequence[Mapping[str, object]]], str]


class ScriptedBackend:
    """A ``GenerationBackend`` that returns canned text deterministically.

    ``responder`` may be a callable ``(messages) -> str`` (full control for tests)
    or a fixed string returned for every turn. Usage is a coarse deterministic
    estimate so token metrics are exercised without a real tokenizer.
    """

    def __init__(self, responder: Responder | str) -> None:
        if isinstance(responder, str):
            text = responder
            self._responder: Responder = lambda _messages: text
        else:
            self._responder = responder

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        content = self._responder(request.messages)
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in request.messages) // 4
        completion_tokens = max(1, len(content) // 4)
        return GenerationResponse(
            candidates=(GenerationCandidate(content=content, finish_reason="stop"),),
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )


class FakeToolExecutor:
    """A ``ToolExecutor`` that returns a deterministic response without a sandbox.

    ``handler`` may override the default to shape stdout per request (useful for
    tests that assert on tool output). The default echoes a fixed marker so the
    ``python_code`` path is exercised end to end offline.
    """

    def __init__(self, handler: Callable[[ToolRequest], ToolResponse] | None = None) -> None:
        self._handler = handler

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if self._handler is not None:
            return self._handler(request)
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout="(fake tool output)",
            stderr="",
            exit_code=0,
        )
