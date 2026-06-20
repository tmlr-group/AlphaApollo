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

    last_init_kwargs: dict | None = None

    def __init__(self, content: str = "  bare answer  ", **init_kwargs) -> None:
        self.completions = _FakeCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)
        # record construction kwargs (used to assert hardened client config)
        type(self).last_init_kwargs = init_kwargs


def _make_adapter(client: _FakeOpenAIClient, **overrides) -> OpenAISessionLLM:
    """Build an OpenAISessionLLM whose lazy ``from openai import OpenAI`` yields ``client``.

    Patches ``openai.OpenAI`` so the real (network-touching) client is never
    constructed — the adapter's lazy import resolves to a factory returning the
    in-process fake. The adapter code is exercised unchanged.
    """
    import openai

    kwargs = {"model": "Qwen/Qwen3-4B-Instruct-2507", "base_url": "http://localhost:8000/v1"}
    kwargs.update(overrides)

    original = openai.OpenAI
    try:
        openai.OpenAI = lambda **kw: client  # the lazy `from openai import OpenAI` factory
        adapter = OpenAISessionLLM(**kwargs)
    finally:
        openai.OpenAI = original
    return adapter


# ---------------------------------------------------------------------------
# Module-import hygiene: no top-level openai (D-08, CI GPU/vLLM-free)
# ---------------------------------------------------------------------------


def test_module_top_has_no_openai_import():
    """No top-level `import openai` / `from openai` (lazy-import only, D-08).

    Scans only actual top-level import statements (depth 0), so neither the
    module docstring nor in-method lazy imports trip the guard.
    """
    source = _SESSION_LLM_PATH.read_text(encoding="utf-8")
    top_level_imports = [
        line
        for line in source.splitlines()
        if re.match(r"^(import|from)\s", line)  # column 0 -> module-top only
    ]
    offending = [ln for ln in top_level_imports if "openai" in ln]
    assert not offending, (
        "module top must not import openai (lazy-import only): " + repr(offending)
    )


def test_import_succeeds_without_touching_openai():
    """Importing the module in a fresh interpreter must not raise / pull openai.

    Run in a subprocess that pre-poisons ``sys.modules['openai']`` to ``None`` so
    that ANY import of ``openai`` at module-load time would raise ``ImportError``.
    A clean exit proves the module top is openai-free (D-08) without mutating the
    in-process module registry of the running suite.
    """
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import sys
        sys.modules["openai"] = None  # any `import openai` now raises ImportError
        import alphaapollo.reasoning.session_llm as mod
        assert hasattr(mod, "OpenAISessionLLM")
        assert hasattr(mod, "RecordedSessionLLM")
        print("OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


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
        client, model="Qwen/Qwen3-4B-Instruct-2507", temperature=0.2, max_tokens=1234
    )
    msgs = [{"role": "user", "content": "solve"}]
    adapter.propose(msgs)
    kw = client.completions.last_kwargs
    assert kw["model"] == "Qwen/Qwen3-4B-Instruct-2507"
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
