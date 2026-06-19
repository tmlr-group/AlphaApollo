"""Unit suite for the SessionLLM seam (03-03 Task 1, D-08 / D-19a).

GPU/vLLM-free: the only prod-adapter path is exercised through a mock OpenAI
client (no network, no `openai` import at module top). Asserts:

  - the module imports with NO top-level `openai` (CI GPU/vLLM-free, D-08);
  - ``OpenAISessionLLM.propose`` reuses the ``chat.completions.create`` pattern
    AND passes ``extra_body={"chat_template_kwargs": {"enable_thinking": False}}``
    by DEFAULT (Qwen3 thinking off, D-19a), overridable per-instance;
  - ``RecordedSessionLLM`` replays completions in order and fails loud on
    exhaustion (the D-05 record/replay source).
"""

from __future__ import annotations

import pathlib
import re
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.session_llm import (
    OpenAISessionLLM,
    RecordedSessionLLM,
    SessionLLM,
    SessionLLMError,
)

_SESSION_LLM_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "alphaapollo"
    / "reasoning"
    / "session_llm.py"
)


class _FakeCompletions:
    """Captures the kwargs of the last ``chat.completions.create`` call."""

    def __init__(self, content: str = "  bare answer  ") -> None:
        self.content = content
        self.last_kwargs: dict | None = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        message = SimpleNamespace(content=self.content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class _FakeOpenAIClient:
    """Mock OpenAI client exposing only ``.chat.completions.create``."""

    def __init__(self, content: str = "  bare answer  ") -> None:
        self.completions = _FakeCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


def _make_adapter(client: _FakeOpenAIClient, **overrides) -> OpenAISessionLLM:
    """Build an OpenAISessionLLM with its OpenAI client swapped for ``client``."""
    kwargs = {"model": "Qwen/Qwen3-8B", "base_url": "http://localhost:8000/v1"}
    kwargs.update(overrides)
    adapter = OpenAISessionLLM(**kwargs)
    adapter._client = client  # inject the mock (lazy-built real one is discarded)
    return adapter


# ---------------------------------------------------------------------------
# Module-import hygiene: no top-level openai (D-08, CI GPU/vLLM-free)
# ---------------------------------------------------------------------------


def test_module_top_has_no_openai_import():
    """The import region must not pull `openai` (only methods reference it)."""
    source = _SESSION_LLM_PATH.read_text(encoding="utf-8")
    import_region: list[str] = []
    for raw in source.splitlines():
        line = raw.strip()
        if line.startswith("class ") or line.startswith("def "):
            break  # end of the module-top import region
        if line.startswith("#") or not line:
            continue
        import_region.append(line)
    region_text = "\n".join(import_region)
    assert "openai" not in region_text, (
        "module top must not import openai (lazy-import only): " + region_text
    )


def test_import_succeeds_without_touching_openai():
    """Re-importing the module must not raise even if openai is absent."""
    import importlib

    import alphaapollo.reasoning.session_llm as mod

    importlib.reload(mod)
    assert hasattr(mod, "OpenAISessionLLM")


# ---------------------------------------------------------------------------
# OpenAISessionLLM: chat.completions pattern + thinking-off default (D-19a)
# ---------------------------------------------------------------------------


def test_propose_returns_stripped_content():
    client = _FakeOpenAIClient(content="  hello world  ")
    adapter = _make_adapter(client)
    out = adapter.propose([{"role": "user", "content": "hi"}])
    assert out == "hello world"  # choices[0].message.content.strip()


def test_propose_uses_chat_completions_pattern():
    client = _FakeOpenAIClient()
    adapter = _make_adapter(
        client, model="Qwen/Qwen3-8B", temperature=0.2, max_tokens=1234
    )
    msgs = [{"role": "user", "content": "solve"}]
    adapter.propose(msgs)
    kw = client.completions.last_kwargs
    assert kw["model"] == "Qwen/Qwen3-8B"
    assert kw["messages"] == msgs
    assert kw["temperature"] == 0.2
    assert kw["max_tokens"] == 1234
    assert kw["n"] == 1


def test_thinking_off_by_default_d19a():
    """Default propose passes enable_thinking=False via extra_body (D-19a)."""
    client = _FakeOpenAIClient()
    adapter = _make_adapter(client)
    adapter.propose([{"role": "user", "content": "x"}])
    kw = client.completions.last_kwargs
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_thinking_can_be_enabled_per_instance():
    """enable_thinking=True flips the extra_body chat_template_kwargs flag."""
    client = _FakeOpenAIClient()
    adapter = _make_adapter(client, enable_thinking=True)
    adapter.propose([{"role": "user", "content": "x"}])
    kw = client.completions.last_kwargs
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}


def test_openai_adapter_satisfies_session_llm_protocol():
    client = _FakeOpenAIClient()
    adapter = _make_adapter(client)
    assert isinstance(adapter, SessionLLM)


# ---------------------------------------------------------------------------
# RecordedSessionLLM: ordered replay + fail-loud exhaustion (D-05)
# ---------------------------------------------------------------------------


def test_recorded_replays_in_order_then_fails_loud():
    fake = RecordedSessionLLM(["a", "b"])
    assert fake.propose([]) == "a"
    assert fake.propose([]) == "b"
    with pytest.raises(SessionLLMError):
        fake.propose([])


def test_recorded_satisfies_session_llm_protocol():
    fake = RecordedSessionLLM(["only"])
    assert isinstance(fake, SessionLLM)


def test_recorded_empty_fails_loud_immediately():
    fake = RecordedSessionLLM([])
    with pytest.raises(SessionLLMError):
        fake.propose([])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
