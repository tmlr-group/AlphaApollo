from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents.model import (
    CodexSubscriptionGenerationBackend,
    GenerationError,
    GenerationRequest,
    SamplingOptions,
)
from alphaapollo.reasoning.agents.model.backends.codex_subscription import (
    CodexTurnOutcome,
    serialize_codex_messages,
)


def _request(
    request_id: str = "req-1",
    *,
    messages: tuple[dict[str, str], ...] | None = None,
    provider_options: dict[str, object] | None = None,
) -> GenerationRequest:
    return GenerationRequest(
        request_id=request_id,
        model="gpt-5.6-luna",
        messages=messages
        or (
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Say hello."},
        ),
        sampling=SamplingOptions(temperature=0.7, top_p=0.9, max_tokens=123),
        provider_options=provider_options or {},
    )


class _Transport:
    def __init__(self, outcomes: list[object] | None = None) -> None:
        self.outcomes = list(outcomes or [CodexTurnOutcome("hello", "completed", {})])
        self.calls: list[dict[str, object]] = []

    def run(self, **kwargs):  # noqa: ANN003, ANN201 - fake protocol implementation
        assert Path(kwargs["cwd"]).is_dir()
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_direct_system_user_mapping_and_usage() -> None:
    transport = _Transport(
        [
            CodexTurnOutcome(
                "hello",
                "completed",
                {
                    "prompt_tokens": 10,
                    "cached_input_tokens": 4,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            )
        ]
    )
    backend = CodexSubscriptionGenerationBackend(
        reasoning_effort="medium", transport_factory=lambda: transport
    )

    response = backend.generate(_request(provider_options={"seed": 7, "timeout": 30}))

    assert response.content == "hello"
    assert response.usage["cached_input_tokens"] == 4
    assert transport.calls[0]["developer_instructions"] == "[system]\nBe concise."
    assert transport.calls[0]["input_text"] == "Say hello."
    assert transport.calls[0]["timeout_s"] == 30
    assert response.backend_metadata["backend"] == "codex_subscription"


def test_multiturn_messages_use_stable_role_tagged_serialization() -> None:
    messages = (
        {"role": "system", "content": "system"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "second"},
    )

    first = serialize_codex_messages(messages)
    second = serialize_codex_messages(messages)

    assert first == second
    assert '"role":"assistant","content":"answer"' in first.input_text


@pytest.mark.parametrize(
    ("outcome", "match"),
    [
        (CodexTurnOutcome("", "completed", {}), "no text"),
        (CodexTurnOutcome("text", "interrupted", {}), "status"),
    ],
)
def test_rejects_nonconforming_codex_turns(outcome: CodexTurnOutcome, match: str) -> None:
    backend = CodexSubscriptionGenerationBackend(transport_factory=lambda: _Transport([outcome]))

    with pytest.raises(GenerationError, match=match):
        backend.generate(_request())


def test_rejects_requested_tools_before_starting_transport() -> None:
    transport = _Transport()
    backend = CodexSubscriptionGenerationBackend(transport_factory=lambda: transport)
    request = _request()
    request = GenerationRequest(
        request_id=request.request_id,
        model=request.model,
        messages=request.messages,
        sampling=request.sampling,
        tools=({"type": "function", "function": {"name": "x"}},),
    )

    with pytest.raises(GenerationError, match="does not support requested tools"):
        backend.generate(request)

    assert transport.calls == []


def test_retries_only_up_to_configured_count() -> None:
    transport = _Transport(
        [RuntimeError("rate limit"), CodexTurnOutcome("recovered", "completed", {})]
    )
    backend = CodexSubscriptionGenerationBackend(max_retries=1, transport_factory=lambda: transport)

    assert backend.generate(_request()).content == "recovered"
    assert len(transport.calls) == 2


def test_retry_can_recover_from_an_empty_codex_turn() -> None:
    transport = _Transport(
        [
            CodexTurnOutcome("", "completed", {}),
            CodexTurnOutcome("recovered", "completed", {}),
        ]
    )
    backend = CodexSubscriptionGenerationBackend(max_retries=1, transport_factory=lambda: transport)

    assert backend.generate(_request()).content == "recovered"
    assert len(transport.calls) == 2


def test_zero_retries_fails_after_one_attempt() -> None:
    transport = _Transport([RuntimeError("rate limit")])
    backend = CodexSubscriptionGenerationBackend(transport_factory=lambda: transport)

    with pytest.raises(GenerationError, match="generation failed"):
        backend.generate(_request())

    assert len(transport.calls) == 1


def test_batch_preserves_order_and_enforces_max_concurrency() -> None:
    lock = threading.Lock()
    active = 0
    peak = 0

    class ConcurrentTransport(_Transport):
        def run(self, **kwargs):  # noqa: ANN003, ANN201
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.03)
                text = str(kwargs["input_text"])
                return CodexTurnOutcome(text, "completed", {})
            finally:
                with lock:
                    active -= 1

    transport = ConcurrentTransport()
    backend = CodexSubscriptionGenerationBackend(
        max_concurrency=2, transport_factory=lambda: transport
    )
    requests = [
        _request(f"req-{index}", messages=({"role": "user", "content": str(index)},))
        for index in range(5)
    ]

    responses = backend.generate_batch(requests)

    assert [response.content for response in responses] == ["0", "1", "2", "3", "4"]
    assert peak == 2


def test_capabilities_and_run_identity() -> None:
    backend = CodexSubscriptionGenerationBackend(max_concurrency=6)

    assert backend.capabilities.max_concurrency == 6
    assert backend.capabilities.tool_calls is False
    assert backend.capabilities.trainable is False
    assert backend.run_identity == {
        "type": "codex_subscription",
        "reasoning_effort": "medium",
    }
