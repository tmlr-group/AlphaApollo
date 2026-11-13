# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Contract tests for excluding model-call time from a wall-clock budget."""

from __future__ import annotations

import pytest

from alphaapollo.reasoning.model_call_clock import (
    ModelCallClock,
    ModelCallStderrScanner,
    activate_model_call_clock,
    active_model_call_clock,
    model_call,
)


class _Time:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_clock_pauses_once_for_overlapping_calls_and_notifies_transitions() -> None:
    now = _Time()
    events: list[str] = []
    clock = ModelCallClock(
        on_pause=lambda: events.append("pause"),
        on_resume=lambda: events.append("resume"),
        monotonic=now,
    )
    clock.end()  # An end without an open call is ignored.
    clock.begin()
    now.now += 2
    clock.begin()  # An overlapping call does not restart the interval.
    assert clock.paused and clock.excluded_s() == 2
    now.now += 1
    clock.end()
    assert clock.paused  # One call is still in flight.
    now.now += 1
    clock.end()
    clock.end()
    now.now += 5
    assert not clock.paused and clock.excluded_s() == 4 and clock.calls == 2
    clock.begin()
    clock.begin()
    now.now += 0.5
    clock.end_all()
    assert not clock.paused and clock.excluded_s() == 4.5 and clock.calls == 4
    assert events == ["pause", "resume", "pause", "resume"]


def test_model_call_brackets_the_active_clock_only() -> None:
    with model_call():  # No active clock: a no-op.
        pass
    clock = ModelCallClock()
    with activate_model_call_clock(clock):
        with pytest.raises(RuntimeError):
            with model_call():
                assert clock.paused
                raise RuntimeError("generation failed")
        assert not clock.paused and clock.calls == 1


def test_activation_is_exclusive_and_closes_an_open_call() -> None:
    resumed: list[bool] = []
    clock = ModelCallClock(on_resume=lambda: resumed.append(True))
    assert active_model_call_clock() is None
    with activate_model_call_clock(clock):
        assert active_model_call_clock() is clock
        with pytest.raises(RuntimeError, match="already active"):
            with activate_model_call_clock(ModelCallClock()):
                pass
        assert active_model_call_clock() is clock
        clock.begin()
    assert active_model_call_clock() is None
    assert resumed == [True] and not clock.paused
    with pytest.raises(TypeError):
        with activate_model_call_clock(object()):  # type: ignore[arg-type]
            pass


def test_scanner_applies_only_complete_marker_lines() -> None:
    clock = ModelCallClock()
    scanner = ModelCallStderrScanner(clock)
    buffer = bytearray(b"noise\nALPHAAPOLLO_MODEL_CALL:beg")
    scanner.scan(buffer)
    assert not clock.paused
    buffer.extend(b"in\nother: ALPHAAPOLLO_MODEL_CALL:end\n")
    scanner.scan(buffer)
    assert clock.paused  # A marker must start its line.
    buffer.extend(b"ALPHAAPOLLO_MODEL_CALL:unknown\nALPHAAPOLLO_MODEL_CALL:end\n")
    scanner.scan(buffer)
    scanner.scan(buffer)
    assert not clock.paused and clock.calls == 1
    # A stream cannot end calls it did not open, and closes its own on exit.
    clock.begin()
    buffer.extend(b"ALPHAAPOLLO_MODEL_CALL:end\nALPHAAPOLLO_MODEL_CALL:begin\n")
    scanner.scan(buffer)
    scanner.close()
    assert clock.paused
    clock.end()
    assert not clock.paused
