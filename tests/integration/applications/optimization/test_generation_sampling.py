# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

"""Apollo generation sampling preserves transport identity, deadlines and failure evidence."""

from __future__ import annotations

import pytest

from alphaapollo.integrations.hebe.generation_sampling import GenerationMessageLLM


def test_generation_message_llm_caps_per_request_timeout() -> None:
    class Backend:
        def __init__(self) -> None:
            self.timeout_s: float | None = None

        def generate(self, request):
            self.timeout_s = request.provider_options["timeout"]
            from alphaapollo.reasoning.agents.model import GenerationResponse

            return GenerationResponse(
                request_id=request.request_id,
                content="ok",
                finish_reason="stop",
            )

    backend = Backend()
    llm = GenerationMessageLLM(
        backend,
        model="reflection-model",
        temperature=0.0,
        max_tokens=100,
        request_timeout_s=30.0,
    )

    assert (
        llm.propose_with_timeout(
            [{"role": "user", "content": "reflect"}],
            timeout_s=7.5,
        )
        == "ok"
    )
    assert backend.timeout_s == pytest.approx(7.5)


def test_generation_message_llm_uses_ordered_generation_batch() -> None:
    from alphaapollo.reasoning.agents.model import GenerationResponse

    class Backend:
        def __init__(self) -> None:
            self.requests = []

        def generate_batch(self, requests):  # noqa: ANN001, ANN201
            self.requests = list(requests)
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    content=f"response-{index}",
                    finish_reason="stop",
                )
                for index, request in enumerate(self.requests)
            ]

    backend = Backend()
    llm = GenerationMessageLLM(
        backend,
        model="reflection-model",
        temperature=0.0,
        max_tokens=100,
        request_timeout_s=30.0,
    )

    result = llm.propose_batch_with_timeout(
        [
            [{"role": "user", "content": "first"}],
            [{"role": "user", "content": "second"}],
        ],
        timeout_s=7.5,
    )

    assert result == ["response-0", "response-1"]
    assert [request.messages[0]["content"] for request in backend.requests] == [
        "first",
        "second",
    ]
    assert all(request.provider_options["timeout"] == 7.5 for request in backend.requests)


def test_generation_run_identity_binds_transport_concurrency() -> None:
    from alphaapollo.reasoning.agents.model import (
        BATCH_EXECUTION_CLIENT_CONCURRENT,
        POLICY_SOURCE_REMOTE_ENGINE,
        BackendCapabilities,
    )

    class Backend:
        def __init__(self, max_concurrency: int) -> None:
            self.capabilities = BackendCapabilities(
                token_native=False,
                logprobs=False,
                tool_calls=False,
                policy_source=POLICY_SOURCE_REMOTE_ENGINE,
                batch_execution=(
                    BATCH_EXECUTION_CLIENT_CONCURRENT if max_concurrency > 1 else "sequential"
                ),
                max_concurrency=max_concurrency,
            )

    identities = [
        GenerationMessageLLM(
            Backend(max_concurrency),
            model="reflection-model",
            temperature=0.0,
            max_tokens=100,
        ).run_identity
        for max_concurrency in (1, 4)
    ]
    assert identities[0]["backend_capabilities"]["max_concurrency"] == 1
    assert identities[1]["backend_capabilities"]["max_concurrency"] == 4
    assert identities[0] != identities[1]


def test_generation_run_identity_binds_backend_and_provider_options() -> None:
    class Backend:
        capabilities = None

        def __init__(self, endpoint: str) -> None:
            self.run_identity = {"endpoint_sha256": endpoint}

    first = GenerationMessageLLM(
        Backend("endpoint-a"),
        model="reflection-model",
        temperature=0.0,
        max_tokens=100,
        provider_options={"reasoning_effort": "low"},
    ).run_identity
    second = GenerationMessageLLM(
        Backend("endpoint-b"),
        model="reflection-model",
        temperature=0.0,
        max_tokens=100,
        provider_options={"reasoning_effort": "high"},
    ).run_identity

    assert first["backend"] != second["backend"]
    assert first["provider_options_sha256"] != second["provider_options_sha256"]


@pytest.mark.parametrize(
    ("content", "finish_reason", "message"),
    [
        ("partial", "length", "truncated"),
        ("", "stop", "no visible text"),
        ("text", "content_filter", "stopped"),
    ],
)
def test_generation_message_llm_validates_every_batch_response(
    content: str,
    finish_reason: str,
    message: str,
) -> None:
    from alphahebe.optimization.lifecycle.contracts.prompt import MessageLLMError

    from alphaapollo.reasoning.agents.model import GenerationResponse

    class Backend:
        def generate_batch(self, requests):  # noqa: ANN001, ANN201
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    content=content,
                    finish_reason=finish_reason,
                )
                for request in requests
            ]

    llm = GenerationMessageLLM(
        Backend(),
        model="reflection-model",
        temperature=0.0,
        max_tokens=100,
    )

    with pytest.raises(MessageLLMError, match=message) as caught:
        llm.propose_batch([[{"role": "user", "content": "prompt"}]])
    assert caught.value.partial_response.content == content
    assert caught.value.partial_response.finish_reason == finish_reason
    assert caught.value.partial_responses == (caught.value.partial_response,)


def test_truncated_reflection_retains_consumed_usage() -> None:
    from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMError

    from alphaapollo.reasoning.agents.model import GenerationResponse

    class Backend:
        def generate(self, request):
            return GenerationResponse(
                request_id=request.request_id,
                content="Incomplete reflection",
                finish_reason="length",
                usage={"prompt_tokens": 590, "completion_tokens": 256},
                backend_metadata={"physical_attempts": 1},
            )

    llm = GenerationMessageLLM(Backend(), model="reflection", temperature=0, max_tokens=256)
    with pytest.raises(MessageLLMError, match="truncated") as caught:
        llm.propose([{"role": "user", "content": "Improve the prompt."}])
    assert caught.value.partial_response.usage == {"prompt_tokens": 590, "completion_tokens": 256}
    assert caught.value.partial_response.backend_metadata["physical_attempts"] == 1


def test_generation_message_llm_fails_on_backend_order_mismatch() -> None:
    from alphaapollo.reasoning.agents.model import (
        POLICY_SOURCE_REMOTE_ENGINE,
        BackendCapabilities,
        GenerationBackend,
        GenerationError,
        GenerationResponse,
    )

    class ReversingBackend(GenerationBackend):
        @property
        def capabilities(self):  # noqa: ANN201
            return BackendCapabilities(
                token_native=False,
                logprobs=False,
                tool_calls=False,
                policy_source=POLICY_SOURCE_REMOTE_ENGINE,
            )

        def _generate_batch(self, requests):  # noqa: ANN001, ANN201
            responses = [
                GenerationResponse(request_id=request.request_id, content="ok")
                for request in requests
            ]
            return list(reversed(responses))

    llm = GenerationMessageLLM(
        ReversingBackend(),
        model="reflection-model",
        temperature=0.0,
        max_tokens=100,
    )

    with pytest.raises(GenerationError, match="request_id"):
        llm.propose_batch(
            [
                [{"role": "user", "content": "first"}],
                [{"role": "user", "content": "second"}],
            ]
        )
