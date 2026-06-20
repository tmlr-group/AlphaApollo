"""Unit suite for the static single-model ModelRouter seam (03-03 Task 2, D-09).

The MVP router is a pure passthrough: every ``route(context)`` returns the one
pinned harness model config (Qwen/Qwen3-4B-Instruct-2507 from its local snapshot,
the PHASES.md-sanctioned fallback, D-19), regardless of context, behind a stable
``route()`` signature a Phase-8 learned router drops in behind. Fail-loud when
unconfigured (mirrors ToolRegistry.get: never returns None).
"""

from __future__ import annotations

import pytest

from alphaapollo.reasoning.model_router import ModelRouter, ModelRouterError

_PINNED_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
_PINNED_PATH = "/data0/models/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"


def test_route_returns_pinned_config_for_any_context():
    router = ModelRouter()
    cfg = router.route({"any": "context"})
    assert cfg["model"] == _PINNED_MODEL
    assert cfg["model_path"] == _PINNED_PATH


def test_route_returns_pinned_config_for_none_context():
    router = ModelRouter()
    cfg = router.route(None)
    assert cfg["model"] == _PINNED_MODEL
    assert cfg["model_path"] == _PINNED_PATH


def test_route_is_static_same_config_every_call():
    router = ModelRouter()
    a = router.route({"ctx": 1})
    b = router.route({"ctx": 2})
    c = router.route(None)
    assert a == b == c


def test_route_never_returns_none():
    router = ModelRouter()
    assert router.route(None) is not None
    assert router.route({}) is not None


def test_route_returns_a_mapping_with_generation_knobs():
    """Config is shaped for the SessionLLM seam (propose/revise/judge share it)."""
    cfg = ModelRouter().route(None)
    assert isinstance(cfg, dict)
    assert "temperature" in cfg
    assert "max_tokens" in cfg


def test_custom_config_is_returned_verbatim():
    custom = {
        "model": "Qwen/Qwen3-4B",
        "model_path": "/data0/models/hub/Qwen3-4B",
        "temperature": 0.0,
        "max_tokens": 4096,
    }
    router = ModelRouter(model_config=custom)
    assert router.route(None) == custom


def test_unconfigured_router_fails_loud():
    """A router with no pinned model raises ModelRouterError (never None)."""
    router = ModelRouter(model_config={})  # empty -> no usable model
    with pytest.raises(ModelRouterError):
        router.route(None)


def test_unconfigured_router_via_explicit_falsy_fails_loud():
    router = ModelRouter()
    router._model_config = None  # simulate a cleared/unconfigured router
    with pytest.raises(ModelRouterError):
        router.route({"ctx": "x"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
