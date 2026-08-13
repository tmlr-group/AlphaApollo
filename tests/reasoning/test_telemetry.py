"""Phase-0 telemetry seam: solver emits token usage, loop drains it to cost_delta."""

from __future__ import annotations

import pytest

from alphaapollo.reasoning.eval.telemetry import (
    GenerationTelemetry,
    InMemoryTelemetrySink,
    TelemetrySink,
    to_cost_delta,
)
from alphaapollo.schema import CostProgressRecord


def test_from_usage_parses_nested_reasoning_shape() -> None:
    usage = {
        "prompt_tokens": 120,
        "completion_tokens": 800,
        "total_tokens": 920,
        "completion_tokens_details": {"reasoning_tokens": 512},
    }
    t = GenerationTelemetry.from_usage(usage)
    assert (t.prompt_tokens, t.completion_tokens, t.reasoning_tokens) == (120, 800, 512)
    assert t.total_tokens == 920  # provider total, reasoning not double-counted


def test_from_usage_handles_real_vllm_none_details_shape() -> None:
    # Exact shape observed live from vLLM: details is None, not a dict.
    usage = {
        "completion_tokens": 128,
        "prompt_tokens": 18,
        "total_tokens": 146,
        "completion_tokens_details": None,
        "prompt_tokens_details": None,
    }
    t = GenerationTelemetry.from_usage(usage)
    assert t.reasoning_tokens == 0
    assert t.total_tokens == 146


def test_from_usage_prefers_provider_total_and_supports_total_only() -> None:
    # Provider total disagreeing with prompt+completion: prefer the provider total.
    disagree = GenerationTelemetry.from_usage(
        {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 25}
    )
    assert disagree.total_tokens == 25
    # Total-only response must not collapse to zero.
    total_only = GenerationTelemetry.from_usage({"total_tokens": 77})
    assert total_only.total_tokens == 77


def test_from_usage_reads_top_level_reasoning_tokens() -> None:
    t = GenerationTelemetry.from_usage({"completion_tokens": 50, "reasoning_tokens": 30})
    assert t.reasoning_tokens == 30


def test_from_usage_degrades_on_missing_or_bad_fields() -> None:
    assert GenerationTelemetry.from_usage(None).total_tokens == 0
    assert GenerationTelemetry.from_usage({}).total_tokens == 0
    # bools, strings, non-integral / non-finite floats must not slip through
    t = GenerationTelemetry.from_usage(
        {"prompt_tokens": True, "completion_tokens": "x", "total_tokens": 1.9}
    )
    assert (t.prompt_tokens, t.completion_tokens, t.provider_total_tokens) == (0, 0, 0)
    nan = GenerationTelemetry.from_usage({"prompt_tokens": float("nan")})
    assert nan.prompt_tokens == 0


def test_direct_construction_rejects_invalid_values() -> None:
    for bad in ({"prompt_tokens": -1}, {"completion_tokens": 1.5}, {"reasoning_tokens": True}):
        with pytest.raises(ValueError):
            GenerationTelemetry(**bad)  # type: ignore[arg-type]


def test_sink_emit_drain_is_ordered_and_clears() -> None:
    sink = InMemoryTelemetrySink()
    assert isinstance(sink, TelemetrySink)
    sink.emit(GenerationTelemetry(prompt_tokens=1, completion_tokens=2))
    sink.emit(GenerationTelemetry(prompt_tokens=3, completion_tokens=4))
    drained = sink.drain()
    assert [r.prompt_tokens for r in drained] == [1, 3]  # preserves order
    assert sink.drain() == []  # drain clears


def test_drain_result_not_mutated_by_later_emit() -> None:
    sink = InMemoryTelemetrySink()
    sink.emit(GenerationTelemetry(prompt_tokens=1))
    drained = sink.drain()
    sink.emit(GenerationTelemetry(prompt_tokens=2))  # must not touch `drained`
    assert [r.prompt_tokens for r in drained] == [1]


def test_emit_rejects_non_telemetry() -> None:
    with pytest.raises(TypeError):
        InMemoryTelemetrySink().emit({"prompt_tokens": 1})  # type: ignore[arg-type]


def test_to_cost_delta_folds_tokens() -> None:
    records = [
        GenerationTelemetry(prompt_tokens=10, completion_tokens=90, reasoning_tokens=40),
        GenerationTelemetry(prompt_tokens=5, completion_tokens=15, reasoning_tokens=5),
    ]
    cost = to_cost_delta(records)
    assert isinstance(cost, CostProgressRecord)
    assert cost.tokens == 120  # (10+90) + (5+15)
    assert cost.reasoning_tokens == 45
    assert to_cost_delta([]).tokens == 0
