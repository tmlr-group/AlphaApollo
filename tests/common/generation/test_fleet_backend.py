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

"""FleetBackend: capability routing, affinity, and request translation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.common.generation.api import GenerationError, OpenAICompatibleBackend
from alphaapollo.common.generation.fleet import load_registry
from alphaapollo.common.generation.routing import FleetBackend
from alphaapollo.common.generation.types import (
    GenerationRequest,
    RequestContext,
    SamplingOptions,
)

FLEET = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "examples"
    / "generation_fleet.json"
)


def _factory(sink: list[tuple[str, dict]]):
    def make(endpoint: str):
        def create(**kwargs):
            sink.append((endpoint, kwargs))
            message = SimpleNamespace(
                content="  ANSWER: ok  ",
                reasoning_content="  routed reasoning  ",
            )
            usage = SimpleNamespace(prompt_tokens=11, completion_tokens=7)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="stop")],
                usage=usage,
            )

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )

    return make


def _backend(sink: list[tuple[str, dict]]) -> FleetBackend:
    backend = FleetBackend(load_registry(FLEET), client_factory=_factory(sink))
    backend._now = lambda: 1.0
    return backend


def _request(
    caps: list[str] | None = None,
    *,
    priority: int = 0,
    routing_key: str = "",
    provider_options: dict | None = None,
    context: bool = True,
) -> GenerationRequest:
    return GenerationRequest(
        model="auto",
        messages=[{"role": "user", "content": "q"}],
        sampling=SamplingOptions(temperature=0.2, max_tokens=64),
        provider_options=provider_options or {},
        context=(
            RequestContext(
                capabilities=tuple(caps or ()),
                priority=priority,
                routing_key=routing_key,
            )
            if context
            else None
        ),
    )


# ------------------------------------------------------------- L1 routing
def test_reasoning_capability_routes_to_big_model_l2_endpoint():
    calls: list[tuple[str, dict]] = []
    response = _backend(calls).generate(_request(["reasoning"]))

    endpoint, kwargs = calls[0]
    assert endpoint == "http://localhost:9001/v1"
    assert kwargs["model"] == "qwen2_5_14b_inst"
    assert response.backend_metadata["served_model"] == "qwen2_5_14b_inst"
    assert response.backend_metadata["endpoint"] == endpoint


def test_no_context_routes_to_default_model():
    calls: list[tuple[str, dict]] = []
    _backend(calls).generate(_request(context=False))

    endpoint, kwargs = calls[0]
    assert endpoint == "http://localhost:9000/v1"
    assert kwargs["model"] == "qwen3_4b_inst"


def test_advisory_request_model_is_overridden_by_selection():
    """`request.model` is advisory; the registry decides the served model."""
    calls: list[tuple[str, dict]] = []
    _backend(calls).generate(_request(["code"]))
    assert calls[0][1]["model"] == "qwen3_4b_inst"
    assert "auto" not in {kwargs["model"] for _, kwargs in calls}


# ----------------------------------------------------- response translation
def test_response_preserves_content_reasoning_and_usage():
    calls: list[tuple[str, dict]] = []
    response = _backend(calls).generate(_request(["code"]))

    assert response.first.content == "  ANSWER: ok  "
    assert response.first.reasoning_content == "  routed reasoning  "
    assert response.first.finish_reason == "stop"
    assert response.usage == {"prompt_tokens": 11, "completion_tokens": 7}


def test_empty_choices_raise_generation_error():
    def factory(endpoint: str):
        def create(**kwargs):
            return SimpleNamespace(choices=[], usage=None)

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )

    backend = FleetBackend(load_registry(FLEET), client_factory=factory)
    backend._now = lambda: 1.0
    with pytest.raises(GenerationError):
        backend.generate(_request(["code"]))


# ------------------------------------------------------------------ affinity
def test_routing_key_forwards_as_openai_user_field():
    calls: list[tuple[str, dict]] = []
    _backend(calls).generate(_request(["reasoning"], routing_key="worker-a"))
    assert calls[0][1]["user"] == "worker-a"


def test_no_routing_key_means_no_user_field():
    calls: list[tuple[str, dict]] = []
    _backend(calls).generate(_request(["reasoning"]))
    assert "user" not in calls[0][1]


def test_provider_options_user_wins_over_affinity():
    calls: list[tuple[str, dict]] = []
    _backend(calls).generate(
        _request(
            ["reasoning"],
            routing_key="worker-a",
            provider_options={"user": "explicit"},
        )
    )
    assert calls[0][1]["user"] == "explicit"


# ------------------------------------------------------------- guard rails
def test_provider_options_cannot_override_standard_keys():
    calls: list[tuple[str, dict]] = []
    with pytest.raises(GenerationError):
        _backend(calls).generate(
            _request(["code"], provider_options={"model": "sneaky"})
        )
    assert calls == []


def test_plain_backend_ignores_context_field():
    """Regression: `GenerationRequest.context` is additive — the existing
    single-endpoint backend must behave identically with it set."""
    sink: list[dict] = []

    def create(**kwargs):
        sink.append(kwargs)
        message = SimpleNamespace(content="ok", reasoning_content=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=None,
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    backend = OpenAICompatibleBackend(
        base_url="http://unused/v1",
        client_factory=lambda **_: client,
    )

    response = backend.generate(_request(["reasoning"], routing_key="worker-a"))

    assert response.first.content == "ok"
    assert sink[0]["model"] == "auto"
    assert "user" not in sink[0]
    assert "context" not in sink[0]


def test_request_context_rejects_bool_priority():
    with pytest.raises(TypeError):
        RequestContext(priority=True)
