"""Assemble native chat chunks without changing the final generation contract."""

import time
from types import SimpleNamespace

from alphaapollo.common.generation.base import GenerationError


def receive_stream(client, kwargs, request, observer, timeout, control=None):
    started = time.monotonic()
    sequence = 0
    content, reasoning, calls = [], [], {}
    response_id = model = finish = usage = first_text = None
    size = received = 0

    def emit(kind, **payload):
        nonlocal sequence
        sequence += 1
        if observer is not None:
            try:
                observer(
                    {
                        "kind": kind,
                        "request_id": request.request_id,
                        "group_id": request.group_id,
                        "sample_id": request.sample_id,
                        "fragment": sequence,
                        "elapsed_s": time.monotonic() - started,
                        **payload,
                    }
                )
            except Exception:
                pass  # Observers cannot change the canonical generation result.

    emit("generation_started")
    stream = None
    try:
        if control is not None:
            control.check()
        stream = client.chat.completions.create(
            **kwargs, stream=True, stream_options={"include_usage": True}
        )
        for chunk in stream:
            if control is not None:
                control.check()
            received += 1
            if received > 16384 or time.monotonic() - started > timeout:
                raise GenerationError("stream exceeds chunk or elapsed-time limit")
            for field, previous in (("id", response_id), ("model", model)):
                value = getattr(chunk, field, None)
                if not isinstance(value, str) or not value or (previous and value != previous):
                    raise GenerationError("stream response/model identity changed or is missing")
            response_id, model = chunk.id, chunk.model
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue  # Usage-only terminal chunks are part of the provider protocol.
            if len(choices) != 1 or choices[0].index != 0 or finish is not None:
                raise GenerationError("stream requires one ordered unfinished choice")
            choice, delta = choices[0], choices[0].delta
            for field, parts in (("content", content), ("reasoning_content", reasoning)):
                value = getattr(delta, field, None)
                if value is None:
                    continue
                if not isinstance(value, str):
                    raise GenerationError("stream text delta must be a string")
                parts.append(value)
                size += len(value.encode())
                if field == "content" and value:
                    if first_text is None:
                        first_text = time.monotonic() - started
                    emit("text_delta", text=value)
            for fragment in getattr(delta, "tool_calls", None) or ():
                index = fragment.index
                if type(index) is not int or not 0 <= index < 32:
                    raise GenerationError("invalid streamed tool index")
                call = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                function = getattr(fragment, "function", None)
                call_id = getattr(fragment, "id", None)
                name = getattr(function, "name", None)
                args = getattr(function, "arguments", None)
                for key, value in (("id", call_id), ("name", name)):
                    if value is not None:
                        if not isinstance(value, str):
                            raise GenerationError("streamed tool identity must be a string")
                        call[key] += value
                        if len(call[key]) > 256:
                            raise GenerationError("streamed tool identity exceeds limit")
                if args is not None:
                    if not isinstance(args, str):
                        raise GenerationError("tool argument delta must be a string")
                    call["arguments"] += args
                    size += len(args.encode())
                emit(
                    "tool_arguments_delta",
                    tool_index=index,
                    call_id=call["id"],
                    name=call["name"],
                    arguments_delta=args or "",
                )
            if size > 256 * 1024 or sequence > 16384:
                raise GenerationError("stream exceeds bounded response size")
            if choice.finish_reason is not None:
                finish = choice.finish_reason
        if not isinstance(finish, str) or not finish:
            raise GenerationError("stream ended before a terminal finish reason")
        if calls and (
            finish != "tool_calls" or any(not c["id"] or not c["name"] for c in calls.values())
        ):
            raise GenerationError("incomplete streamed tool call; nothing dispatched")
        if len({c["id"] for c in calls.values()}) != len(calls):
            raise GenerationError("duplicate tool call identity")
        message = SimpleNamespace(
            content="".join(content),
            reasoning_content="".join(reasoning) or None,
            tool_calls=[
                SimpleNamespace(
                    id=c["id"], function=SimpleNamespace(name=c["name"], arguments=c["arguments"])
                )
                for _, c in sorted(calls.items())
            ],
        )
        return SimpleNamespace(
            id=response_id,
            model=model,
            usage=usage,
            choices=[SimpleNamespace(message=message, finish_reason=finish)],
            stream_timing={
                "first_text_s": first_text,
                "elapsed_s": time.monotonic() - started,
                "fragments": sequence,
                "received_chunks": received,
            },
        )
    except Exception:
        emit("generation_failed")
        raise
    finally:
        if stream is not None:
            stream.close()
