"""The injectable ``SessionLLM`` model seam (03-03, REASON-02, D-08 / D-19a).

This is the thin, GPU/vLLM-free seam every Phase-3 loop/replay test talks to.
It deliberately mirrors the house injectable-seam idiom from
``alphaapollo/verifiers/weak.py`` (the ``Scorer`` Protocol + lazy-import
``RayScorerAdapter``): a narrow synchronous interface, a prod adapter that does
the heavy round-trip with a **lazy** import, and a deterministic CPU fake for
tests.

Three surfaces:

  - ``SessionLLM`` — a ``typing.Protocol`` with ``propose(messages) -> str``.
    Any object with that method satisfies the seam (structural typing).
  - ``OpenAISessionLLM`` — the prod adapter. It reuses the OpenAI-compatible
    ``chat.completions.create`` *pattern* from
    ``core/generation/api_generation.py`` (D-08 — the call pattern, NOT the
    CLI/env harness) and **disables Qwen3 thinking by default** via
    ``extra_body={"chat_template_kwargs": {"enable_thinking": False}}`` (D-19a)
    so the model emits the bare answer (no ``<think>...</think>``) within the
    per-round 4k token budget. ``enable_thinking`` is a constructor default that
    a caller may flip to ``True`` per-instance. ``openai`` is imported LAZILY
    inside ``__init__`` so importing this module (and the whole ``reasoning``
    package) never pulls ``openai``/vLLM — the unit suite runs GPU/vLLM-free.
  - ``RecordedSessionLLM`` — a deterministic fake that replays a pre-recorded
    list of completions by call index and fails loud when exhausted. This IS the
    D-05 record/replay source: the loop replay re-feeds recorded completions
    rather than calling the model. It is pure (no I/O, no ``openai`` import, no
    chat template — thinking-off is a prod-adapter concern only).

The SAME pinned model (Qwen3-4B-Instruct-2507, D-19) serves propose, revise, AND the 03-08
weak-judge: the JudgeClient adapter (03-06 wiring) consumes this exact seam, so
the judge call inherits the thinking-off default (D-17e / D-19a).

NO verl import (XCUT-02). NO ``openai`` at module top (acceptance criterion).
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

# Mirrors api_generation.py's OpenAI client hardening (T-03-03-01): a slow or
# hostile vLLM endpoint must fail, not hang the run.
_MAX_RETRIES = 3
_TIMEOUT_SECONDS = 300.0


class SessionLLMError(Exception):
    """Raised when the model seam cannot produce a completion.

    Covers the fail-loud paths: a ``RecordedSessionLLM`` exhausting its recorded
    completions, or a malformed prod response.
    """


@runtime_checkable
class SessionLLM(Protocol):
    """The narrow model seam: turn a chat ``messages`` list into a completion.

    Structural (``Protocol``) — any object exposing ``propose(messages) -> str``
    satisfies it, so the prod adapter and the recorded fake are interchangeable
    everywhere the loop injects a ``SessionLLM`` (the D-05 record/replay seam).
    """

    def propose(self, messages: list[dict[str, str]]) -> str:
        """Return the model completion text for ``messages`` (chat turns)."""
        ...


class OpenAISessionLLM:
    """Prod ``SessionLLM`` over an OpenAI-compatible (vLLM) endpoint (D-08).

    Reuses the ``chat.completions.create`` call pattern from
    ``core/generation/api_generation.py`` behind this new seam (NOT the
    CLI/env-runner harness). ``openai`` is imported LAZILY inside ``__init__``
    (mirror ``RayScorerAdapter``'s lazy ``import ray``) so importing the
    ``reasoning`` package never pulls ``openai``/vLLM.

    THINKING OFF BY DEFAULT (D-19a): every ``propose`` call passes
    ``extra_body={"chat_template_kwargs": {"enable_thinking": <self._enable_thinking>}}``
    with ``enable_thinking`` defaulting to ``False`` so vLLM renders the Qwen3
    chat template with thinking disabled and the completion is the bare answer
    (no ``<think>...</think>``), staying inside the per-round 4k token budget
    (T-03-03-04). Pass ``enable_thinking=True`` to override per-instance.

    The ``api_key`` defaults to ``"EMPTY"`` (the local vLLM convention) and is
    NEVER logged (T-03-03-03).
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        enable_thinking: bool = False,
    ) -> None:
        try:
            from openai import OpenAI  # lazy: keep the module import path openai-free (D-08)
        except ImportError as exc:  # pragma: no cover - exercised only without openai
            raise ImportError(
                "openai package required for OpenAISessionLLM: pip install openai"
            ) from exc

        # Reuse api_generation.py's hardened client construction (T-03-03-01).
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=_MAX_RETRIES,
            timeout=_TIMEOUT_SECONDS,
        )
        self._model = model
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._enable_thinking = bool(enable_thinking)
        # NB: api_key is intentionally NOT stored/logged (T-03-03-03).
        logger.debug(
            "OpenAISessionLLM ready: model=%s enable_thinking=%s",
            model,
            self._enable_thinking,
        )

    def propose(self, messages: list[dict[str, str]]) -> str:
        """Call ``chat.completions.create`` and return the stripped completion.

        Reuses the api_generation.py pattern PLUS the D-19a ``extra_body``
        thinking-off kwarg. Returns ``choices[0].message.content.strip()``.
        """
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            n=1,
            # D-19a: render the Qwen3 chat template with thinking off by default
            # so the completion is the bare answer (no <think>...</think>).
            extra_body={"chat_template_kwargs": {"enable_thinking": self._enable_thinking}},
        )
        content = response.choices[0].message.content
        if content is None:  # defensive: a content-less choice is a hard error
            raise SessionLLMError(
                "OpenAISessionLLM: model returned a choice with no content"
            )
        return content.strip()


class RecordedSessionLLM:
    """Deterministic ``SessionLLM`` fake replaying recorded completions (D-05).

    ``propose`` returns ``completions[call_index]`` in order, advancing an
    internal cursor, and raises ``SessionLLMError`` once the recording is
    exhausted (fail loud — a replay that runs past its recording is a bug, never
    a silent empty string). This is the record/replay source the loop re-feeds
    instead of calling the real model, keeping every replay test GPU/vLLM-free.

    Pure: no network, no ``openai`` import, no chat template (thinking-off is a
    prod-adapter concern only). The ``messages`` argument is accepted (to satisfy
    the seam) but ignored — a recording is keyed purely by call order.
    """

    def __init__(self, completions: list[str]) -> None:
        self._completions = list(completions)
        self._index = 0

    def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002 - seam shape
        """Return the next recorded completion or fail loud when exhausted."""
        if self._index >= len(self._completions):
            raise SessionLLMError(
                f"RecordedSessionLLM exhausted: {len(self._completions)} completion(s) "
                f"recorded, requested call #{self._index + 1}"
            )
        completion = self._completions[self._index]
        self._index += 1
        return completion


__all__ = [
    "SessionLLM",
    "OpenAISessionLLM",
    "RecordedSessionLLM",
    "SessionLLMError",
]
