"""Small deterministic backend driving actual ordinary Workflow tool turns."""

import json
from dataclasses import replace

from alphaapollo.reasoning.agents.model.base import GenerationResponse, ToolCall
from alphaapollo.workflows.config import ResourceConfig
from alphaapollo.workflows.setup.resources import runtime
from tests.integration.workflows.test_environment_binding import config


def recipe(tmp_path, identity, tools, turns=3):
    cfg = config(tmp_path, tools=tools, max_turns=turns)
    return replace(cfg, environment=ResourceConfig("provided", {"identity": identity}))


class Backend:
    def __init__(self, calls):
        self.calls = calls
        self.requests = []
        self.closed = 0

    def generate_batch(self, requests):
        output = []
        for request in requests:
            index = len(self.requests)
            self.requests.append(request)
            calls = ()
            if index < len(self.calls):
                name, arguments = self.calls[index]
                calls = (ToolCall(f"domain-{index}", name, json.dumps(arguments)),)
            output.append(
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="" if calls else "Observed result retained.",
                    tool_calls=calls,
                    finish_reason="tool_calls" if calls else "stop",
                )
            )
        return output

    def close(self):
        self.closed += 1


def use_backend(monkeypatch, calls):
    backend = Backend(calls)
    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **kw: backend)
    return backend
