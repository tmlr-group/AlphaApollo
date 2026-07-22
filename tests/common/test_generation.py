from __future__ import annotations

from types import SimpleNamespace

import pytest

from alphaapollo.common.generation import (
    GenerationBackend,
    GenerationError,
    GenerationRequest,
    OpenAICompatibleBackend,
    SamplingOptions,
)


class _Completions:
    def __init__(self, response: object | None = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.last_kwargs: dict | None = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.response


class _Client:
    def __init__(self, completions: _Completions):
        self.chat = SimpleNamespace(completions=completions)


def _response(
    content: str | None = "  answer  ",
    *,
    reasoning: str | None = None,
    finish_reason: str | None = "stop",
):
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2)
    return SimpleNamespace(id="response-1", model="model-a", choices=[choice], usage=usage)


def _backend(completions: _Completions) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(
        base_url="http://localhost:8000/v1",
        api_key="secret-not-logged",
        client_factory=lambda **_: _Client(completions),
    )


def _request(**kwargs) -> GenerationRequest:
    return GenerationRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        sampling=SamplingOptions(temperature=0.0, max_tokens=16),
        **kwargs,
    )


def test_backend_passes_transport_defaults_to_client_factory() -> None:
    captured: dict = {}

    def client_factory(**kwargs):
        captured.update(kwargs)
        return _Client(_Completions(_response()))

    OpenAICompatibleBackend(
        base_url="http://localhost:8000/v1",
        api_key="secret-not-logged",
        client_factory=client_factory,
    )

    assert captured == {
        "base_url": "http://localhost:8000/v1",
        "api_key": "secret-not-logged",
        "max_retries": 3,
        "timeout": 300.0,
    }


def test_backend_satisfies_protocol_and_preserves_request_shape() -> None:
    completions = _Completions(_response(reasoning="  scratch  "))
    backend = _backend(completions)
    assert isinstance(backend, GenerationBackend)

    messages = [{"role": "user", "content": "solve"}]
    result = backend.generate(
        GenerationRequest(
            model="model-a",
            messages=messages,
            sampling=SamplingOptions(temperature=0.2, max_tokens=123, n=1),
            provider_options={"extra_body": {"feature": True}},
        )
    )

    assert completions.last_kwargs == {
        "model": "model-a",
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 123,
        "n": 1,
        "extra_body": {"feature": True},
    }
    assert result.first.content == "  answer  "
    assert result.first.reasoning_content == "  scratch  "
    assert result.first.finish_reason == "stop"
    assert result.usage == {"prompt_tokens": 3, "completion_tokens": 2}


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (SimpleNamespace(choices=[]), "no choices"),
        (_response(content=None), "no text content"),
    ],
)
def test_malformed_responses_fail_loud(response: object, message: str) -> None:
    backend = _backend(_Completions(response))
    request = _request()
    with pytest.raises(GenerationError, match=message):
        backend.generate(request)


def test_provider_options_cannot_override_standard_fields() -> None:
    backend = _backend(_Completions(_response()))
    request = _request(provider_options={"model": "different"})
    with pytest.raises(GenerationError, match="cannot override"):
        backend.generate(request)


def test_whitespace_and_length_limited_content_is_preserved_for_owner_policy() -> None:
    backend = _backend(_Completions(_response(content="  ", finish_reason="length")))
    request = _request()
    candidate = backend.generate(request).first
    assert candidate.content == "  "
    assert candidate.finish_reason == "length"


def test_reasoning_only_response_normalizes_missing_content_to_empty_text() -> None:
    backend = _backend(_Completions(_response(content=None, reasoning="  internal proof  ")))
    request = _request()

    candidate = backend.generate(request).first

    assert candidate.content == ""
    assert candidate.reasoning_content == "  internal proof  "


def test_whitespace_only_reasoning_is_preserved_exactly() -> None:
    backend = _backend(_Completions(_response(content=None, reasoning="  ")))

    candidate = backend.generate(_request()).first

    assert candidate.content == ""
    assert candidate.reasoning_content == "  "


def test_backend_preserves_provider_errors() -> None:
    backend = _backend(_Completions(error=RuntimeError("contains-secret")))
    request = _request()
    with pytest.raises(RuntimeError, match="contains-secret"):
        backend.generate(request)


@pytest.mark.parametrize(
    "options",
    [SamplingOptions(temperature=0.0, max_tokens=1, n=1)],
)
def test_sampling_options_accept_positive_limits(options: SamplingOptions) -> None:
    assert options.max_tokens == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 0.0, "max_tokens": 0},
        {"temperature": 0.0, "max_tokens": 1, "n": 0},
        {"temperature": True, "max_tokens": 1},
    ],
)
def test_sampling_options_reject_non_positive_limits(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SamplingOptions(**kwargs)


def test_generation_request_requires_owner_selected_sampling_policy() -> None:
    with pytest.raises(TypeError, match="sampling"):
        GenerationRequest(  # type: ignore[call-arg]
            model="m",
            messages=[{"role": "user", "content": "x"}],
        )
