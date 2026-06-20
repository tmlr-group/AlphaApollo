"""Shared GPU/vLLM-free fakes + fixtures for tests/reasoning.

The reasoning model seam keeps every heavy collaborator behind an injectable
seam (the house GPU-free idiom — mirrors ``tests/verifiers/conftest.py``): a
narrow synchronous interface, a prod adapter that lazy-imports the heavy lib,
and an in-process fake for tests. This conftest defines the fakes the Phase-3
loop suite (03-04/03-06) will inject so the whole ``tests/reasoning`` suite runs
without a GPU, a vLLM server, or an ``openai`` install:

  - ``FakeSessionLLM`` — a recording ``SessionLLM`` fake. It wraps
    ``RecordedSessionLLM`` for the ordered-replay completions (the D-05
    record/replay source) AND additionally CAPTURES every ``messages`` list it
    was called with, so the loop suite can assert the accumulating-transcript
    D-02 behavior (each round appends to the running chat history).
  - ``fake_router`` fixture — a ``ModelRouter`` with the default pinned config.

No torch/ray/openai/docker imports at module top level (acceptance criterion).
"""

from __future__ import annotations

import logging

import pytest

from alphaapollo.reasoning.model_router import ModelRouter
from alphaapollo.reasoning.session_llm import RecordedSessionLLM, SessionLLMError

logger = logging.getLogger(__name__)


class FakeSessionLLM:
    """Recording ``SessionLLM`` fake: ordered replay + captured call transcripts.

    Behaves like ``RecordedSessionLLM`` (returns the recorded completions in
    order, fails loud on exhaustion — the D-05 record/replay source) but ALSO
    records each ``messages`` argument in ``self.calls`` so a loop test can assert
    the accumulating-transcript D-02 behavior (the chat history grows each round).

    Construct with the list of completions to replay::

        llm = FakeSessionLLM(["round-1 answer", "round-2 answer"])
        llm.propose([{"role": "user", "content": "..."}])  # -> "round-1 answer"
        assert llm.calls[-1] == [{"role": "user", "content": "..."}]
    """

    def __init__(self, completions: list[str] | None = None) -> None:
        self._recorded = RecordedSessionLLM(list(completions or []))
        # Append-only log of the `messages` each propose() saw (transcript checks).
        self.calls: list[list[dict[str, str]]] = []

    def propose(self, messages: list[dict[str, str]]) -> str:
        """Capture ``messages`` then return the next recorded completion."""
        # Snapshot the messages so later mutation of the caller's list can't alter
        # what we recorded (transcript assertions stay honest).
        self.calls.append([dict(m) for m in messages])
        return self._recorded.propose(messages)

    @property
    def call_count(self) -> int:
        """Number of ``propose`` calls observed so far."""
        return len(self.calls)


@pytest.fixture
def fake_session_llm():
    """Factory fixture building a ``FakeSessionLLM`` from a completions list.

    Usage::

        def test_x(fake_session_llm):
            llm = fake_session_llm(["a", "b"])
    """

    def _make(completions: list[str] | None = None) -> FakeSessionLLM:
        return FakeSessionLLM(completions)

    return _make


@pytest.fixture
def fake_router() -> ModelRouter:
    """A ``ModelRouter`` with the default pinned Qwen3-4B-Instruct-2507 harness config (D-19)."""
    return ModelRouter()


# Re-export for direct import by sibling test modules.
__all__ = ["FakeSessionLLM", "SessionLLMError", "fake_session_llm", "fake_router"]
