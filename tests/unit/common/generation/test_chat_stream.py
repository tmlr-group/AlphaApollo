"""Deterministic transport faults; these do not establish real model support."""

from types import SimpleNamespace as NS

import pytest

from alphaapollo.reasoning.agents.model.backends.openai_compatible import (
    OpenAICompatibleGenerationBackend,
)
from alphaapollo.reasoning.agents.model.base import (
    GenerationError,
    GenerationRequest,
    SamplingOptions,
)


def chunk(text=None, *, calls=None, finish=None, usage=None, model="test"):
    return NS(
        id="response",
        model=model,
        usage=usage,
        choices=[NS(index=0, delta=NS(content=text, tool_calls=calls), finish_reason=finish)],
    )


def run(chunks, events):
    class Stream:
        closed = False

        def __iter__(self):
            yield from chunks

        def close(self):
            self.closed = True

    stream = Stream()

    def create(**options):
        assert options["stream"] is True
        assert options["stream_options"] == {"include_usage": True}
        return stream

    backend = OpenAICompatibleGenerationBackend(
        base_url="http://127.0.0.1:8080/v1",
        stream=True,
        max_retries=0,
        event_observer=events.append,
        client_factory=lambda **_: NS(chat=NS(completions=NS(create=create))),
    )
    request = GenerationRequest(
        request_id="task:0",
        model="test",
        messages=({"role": "user", "content": "x"},),
        sampling=SamplingOptions(temperature=0, max_tokens=10),
    )
    return backend, request, stream


def test_native_deltas_are_observed_before_generator_finishes():
    events = []

    def chunks():
        yield chunk("ha")
        assert [e["text"] for e in events if e["kind"] == "text_delta"] == ["ha"]
        yield chunk("ha", finish="stop")  # Identical text is real work, not duplicate delivery.
        yield NS(id="response", model="test", usage=NS(completion_tokens=2), choices=[])

    backend, request, stream = run(chunks(), events)
    result = backend.generate(request)
    assert result.content == "haha"
    assert result.usage["completion_tokens"] == 2
    assert result.backend_metadata["stream_timing"]["first_text_s"] >= 0
    assert stream.closed


@pytest.mark.parametrize("mode", [None, "read_only_tools", "scoped_tools", "approved_python"])
def test_scoped_profile_requests_single_tool_without_changing_other_profiles(mode):
    from dataclasses import replace

    backend, request, stream = run([chunk("done", finish="stop")], [])
    from alphaapollo.reasoning.agents.model import local

    backend._profile_policy = local
    backend._local_profile = {"mode": mode} if mode else None
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return stream

    backend._client.chat.completions.create = create
    request = replace(request, tools=({"type": "function", "function": {"name": "read"}},))
    response = backend._one(request)
    assert ("parallel_tool_calls" in captured) == (mode in {"scoped_tools", "approved_python"})
    if mode in {"scoped_tools", "approved_python"}:
        assert captured["parallel_tool_calls"] is False
        assert response.backend_metadata["parallel_tool_calls_requested"] is False


@pytest.mark.parametrize("mode", [None, "read_only_tools", "scoped_tools", "approved_python"])
def test_local_tool_only_response_is_usable_only_in_an_opted_in_tool_mode(mode):
    import time

    backend, request, stream = run(
        [
            chunk(
                calls=[
                    NS(
                        index=0,
                        id="call-1",
                        function=NS(name="run_python", arguments='{"code":"print(1)"}'),
                    )
                ],
                finish="tool_calls",
            )
        ],
        [],
    )
    from alphaapollo.reasoning.agents.model import local

    backend._profile_policy = local
    backend._local_profile = {"mode": mode, "served_model": "test"}
    if mode is None:
        with pytest.raises(GenerationError, match="no usable text"):
            backend._timed_one(request, time.monotonic())
    else:
        response = backend._timed_one(request, time.monotonic())
        assert response.content == "" and response.tool_calls[0].name == "run_python"
        assert response.usage == {}
    assert stream.closed


def test_stop_closes_partial_stream_and_preserves_unknown_usage():
    from alphaapollo.tool_execution.control import RunControl, StopRequested

    control, events = RunControl(), []

    def chunks():
        yield chunk("partial")
        control.cancel()
        yield chunk("never displayed", finish="stop")

    backend, request, stream = run(chunks(), events)
    backend._execution_control = control
    with pytest.raises(StopRequested):
        backend.generate(request)
    assert stream.closed
    assert [e["text"] for e in events if e["kind"] == "text_delta"] == ["partial"]
    assert events[-1]["kind"] == "generation_failed"
    assert not any("usage" in e for e in events)


def test_complete_tool_fragments_keep_provider_identity_and_missing_usage():
    events = []

    def call(args, first=False):
        return NS(
            index=0,
            id="call-1" if first else None,
            function=NS(name="read" if first else None, arguments=args),
        )

    backend, request, stream = run(
        [
            chunk(calls=[call('{"path":', True)]),
            chunk(calls=[call('"notes.txt"}')], finish="tool_calls"),
        ],
        events,
    )
    response = backend.generate(request)
    assert response.tool_calls[0].id == "call-1"
    assert response.tool_calls[0].arguments == '{"path":"notes.txt"}'
    assert response.usage == {}
    assert response.content == ""
    assert stream.closed


@pytest.mark.parametrize(
    "chunks",
    [
        [chunk("partial")],
        [chunk("a"), chunk("b", model="other", finish="stop")],
        [
            chunk(
                calls=[NS(index=0, id="call", function=NS(name="read", arguments="{}"))],
                finish="length",
            )
        ],
        [chunk("a", finish="stop"), chunk("again")],
    ],
)
def test_partial_or_invalid_stream_never_becomes_a_response(chunks):
    events = []
    backend, request, stream = run(chunks, events)
    with pytest.raises(GenerationError):
        backend.generate(request)
    assert stream.closed
    assert events[-1]["kind"] == "generation_failed"


def test_observer_failure_preserves_canonical_completion():
    events = []
    backend, request, stream = run([chunk("partial"), chunk("end", finish="stop")], events)

    def fail(event):
        if event["kind"] == "text_delta":
            raise OSError("fixture journal failure")

    backend._event_observer = fail
    assert backend.generate(request).content == "partialend"
    assert stream.closed


def test_stream_refuses_retries_and_token_native_mode_before_client_creation():
    for options in ({"max_retries": 1}, {"max_retries": 0, "return_token_ids": True}):
        with pytest.raises(ValueError):
            OpenAICompatibleGenerationBackend(
                base_url="http://127.0.0.1:8080/v1", stream=True, **options
            )


def test_empty_chunks_and_elapsed_time_cannot_bypass_stream_bounds(monkeypatch):
    chunks = [NS(id="response", model="test", usage=None, choices=[])] * 16385
    backend, request, stream = run(chunks, [])
    with pytest.raises(GenerationError, match="limit"):
        backend.generate(request)
    assert stream.closed
    from alphaapollo.reasoning.agents.model.backends import _chat_stream

    clock = iter([0, 0, 301, 302])
    monkeypatch.setattr(_chat_stream, "time", NS(monotonic=lambda: next(clock)))
    backend, request, _ = run([chunk("late", finish="stop")], [])
    with pytest.raises(GenerationError, match="elapsed"):
        backend.generate(request)


def test_fragmented_names_and_ids_are_assembled_once():
    chunks = [
        chunk(calls=[NS(index=0, id="call-", function=NS(name="re", arguments="{"))]),
        chunk(
            calls=[NS(index=0, id="1", function=NS(name="ad", arguments='"path":"x"}'))],
            finish="tool_calls",
        ),
    ]
    backend, request, _ = run(chunks, [])
    response = backend.generate(request)
    assert (response.tool_calls[0].id, response.tool_calls[0].name) == ("call-1", "read")
