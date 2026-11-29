"""Deterministic clock tests for ServedExternalSession deadline and drain handling."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.agents import served as served_module
from alphaapollo.reasoning.agents.external.agents.served import (
    DONE_FILE,
    EVENTS_FILE,
    SERVED_AGENT_DIR_ENV,
    SERVED_SCHEMA,
    ServedExternalSession,
)


class _FakeClock:
    """Deterministic clock replacing ``served.time`` without real sleeps."""

    def __init__(
        self,
        start: float = 100.0,
        *,
        on_sleep: Callable[[float], None] | None = None,
        sleep_step: Callable[[float], float] | None = None,
    ) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self._on_sleep = on_sleep
        self._sleep_step = sleep_step

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return 1_700_000_000.0 + self.now

    def sleep(self, seconds: float) -> None:
        assert seconds > 0
        self.sleeps.append(seconds)
        advance = seconds if self._sleep_step is None else self._sleep_step(seconds)
        self.now += advance
        if self._on_sleep is not None:
            self._on_sleep(self.now)


def _served_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "served"
    directory.mkdir(mode=0o700)
    monkeypatch.setenv(SERVED_AGENT_DIR_ENV, str(directory))
    return directory


def _task(prompt: str = "Put the cup away.") -> AgentTask:
    return AgentTask(
        task_id="t1",
        system="",
        prompt=prompt,
        tools=("view_env_state", "vla_act", "finish"),
    )


def _append_event(
    directory: Path,
    *,
    call_id: str,
    name: str,
    arguments: dict | None = None,
    payload: dict | None = None,
) -> None:
    record = {
        "id": call_id,
        "name": name,
        "arguments": arguments or {},
        "payload": payload or {"ok": True},
    }
    with (directory / EVENTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _write_done(
    directory: Path,
    *,
    reason: str = "final",
    final_text: str = "completed",
    usage: dict | None = None,
    agent: dict | None = None,
) -> None:
    (directory / DONE_FILE).write_text(
        json.dumps(
            {
                "schema": SERVED_SCHEMA,
                "termination_reason": reason,
                "final_text": final_text,
                "usage": usage or {},
                "agent": agent or {"model": "outside-model"},
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("failure", ["partial-write", "chmod", "replace"])
def test_failed_endpoint_publication_cleans_up_and_allows_retry(tmp_path, monkeypatch, failure):
    directory = _served_dir(tmp_path, monkeypatch)
    endpoint = directory / served_module.ENDPOINT_FILE
    other_staging = directory / f".{endpoint.name}.{served_module.os.getpid()}.tmp"
    other_staging.write_bytes(b"another attempt's staging evidence")
    session = ServedExternalSession(model="outside-model", timeout_s=10.0, poll_s=1.0)
    original_write = Path.write_text

    def fail_write(path, text, *args, **kwargs):
        original_write(path, text[:5], *args, **kwargs)
        raise OSError("injected endpoint write failure")

    def fail_publication(*args, **kwargs):
        raise OSError("injected endpoint publication failure")

    with monkeypatch.context() as scoped:
        if failure == "partial-write":
            scoped.setattr(Path, "write_text", fail_write)
        else:
            scoped.setattr(served_module.os, failure, fail_publication)
        with pytest.raises(OSError, match="injected endpoint"):
            session.run(_task(), workspace=tmp_path)

    assert not endpoint.exists()
    assert other_staging.read_bytes() == b"another attempt's staging evidence"
    assert set(directory.iterdir()) == {other_staging}
    monkeypatch.setattr(
        served_module, "time", _FakeClock(on_sleep=lambda _: _write_done(directory))
    )
    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "final"
    assert outcome.final_text == "completed"
    assert endpoint.stat().st_mode & 0o777 == 0o600
    assert set(directory.iterdir()) == {endpoint, directory / DONE_FILE, other_staging}
    session.close()


def test_endpoint_writer_preserves_wire_bytes_and_private_mode(tmp_path):
    endpoint = tmp_path / "endpoint.json"
    endpoint.write_bytes(b'{"previous": true}')
    served_module._write_json(endpoint, {"prompt": "µ"})
    assert endpoint.read_bytes() == b'{"prompt": "\\u00b5"}'
    assert endpoint.stat().st_mode & 0o777 == 0o600
    assert set(tmp_path.iterdir()) == {endpoint}


def test_endpoint_replacement_failure_preserves_committed_record(tmp_path, monkeypatch):
    endpoint = tmp_path / "endpoint.json"
    committed = b'{"previous": true}'
    endpoint.write_bytes(committed)

    def fail_replace(*args, **kwargs):
        raise OSError("injected replacement failure")

    monkeypatch.setattr(served_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected replacement"):
        served_module._write_json(endpoint, {"prompt": "new"})
    assert endpoint.read_bytes() == committed
    assert set(tmp_path.iterdir()) == {endpoint}


def test_environment_deadline_expires_before_own_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served_dir(tmp_path, monkeypatch)
    clock = _FakeClock(start=100.0)
    monkeypatch.setattr(served_module, "time", clock)

    session = ServedExternalSession(
        model="outside-model", timeout_s=600.0, poll_s=1.0, drain_s=60.0
    )
    session.prepare_initial_observation(
        "Put the cup away.",
        prompt="unused",
        workspace=tmp_path,
        environment_metadata={"deadline_monotonic": 105.0},
    )

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "timeout"
    assert outcome.final_text == ""
    assert clock.now == pytest.approx(105.0)
    assert sum(clock.sleeps) == pytest.approx(5.0)


def test_own_deadline_expires_before_environment_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served_dir(tmp_path, monkeypatch)
    clock = _FakeClock(start=100.0)
    monkeypatch.setattr(served_module, "time", clock)

    session = ServedExternalSession(model="outside-model", timeout_s=8.0, poll_s=1.5, drain_s=60.0)
    session.prepare_initial_observation(
        "Put the cup away.",
        prompt="unused",
        workspace=tmp_path,
        environment_metadata={"deadline_monotonic": 500.0},
    )

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "timeout"
    assert outcome.final_text == ""
    assert clock.now == pytest.approx(108.0)
    assert sum(clock.sleeps) == pytest.approx(8.0)


def test_no_report_ever_written_times_out_with_recorded_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _served_dir(tmp_path, monkeypatch)
    recorded = False

    def on_sleep(now: float) -> None:
        nonlocal recorded
        if not recorded and now >= 102.0:
            _append_event(directory, call_id="c1", name="view_env_state")
            _append_event(
                directory,
                call_id="c2",
                name="vla_act",
                arguments={"instruction": "reach"},
                payload={"moved": True},
            )
            recorded = True

    clock = _FakeClock(start=100.0, on_sleep=on_sleep)
    monkeypatch.setattr(served_module, "time", clock)

    session = ServedExternalSession(model="outside-model", timeout_s=100.0, poll_s=1.0)
    session.prepare_initial_observation(
        "Put the cup away.",
        prompt="unused",
        workspace=tmp_path,
        environment_metadata={"deadline_monotonic": 104.0},
    )

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "timeout"
    assert outcome.final_text == ""
    assert [event.kind for event in outcome.events] == [
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
    ]
    assert [event.tool_id for event in outcome.events if event.kind == "tool_result"] == [
        "view_env_state",
        "vla_act",
    ]
    assert clock.now == pytest.approx(104.0)


@pytest.mark.parametrize(
    ("sleep_step", "expected_now"),
    [
        (None, 105.0),  # report arrives right at the effective deadline
        (lambda _s: 7.5, 107.5),  # report already exists when loop wakes past deadline
    ],
)
def test_late_report_at_or_after_deadline_returns_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sleep_step: Callable[[float], float] | None,
    expected_now: float,
) -> None:
    directory = _served_dir(tmp_path, monkeypatch)
    wrote_event = False

    def on_sleep(now: float) -> None:
        nonlocal wrote_event
        if not wrote_event:
            _append_event(directory, call_id="c1", name="view_env_state")
            wrote_event = True
        if now >= 105.0 and not (directory / DONE_FILE).exists():
            _write_done(directory, reason="final", final_text="late success")

    clock = _FakeClock(start=100.0, on_sleep=on_sleep, sleep_step=sleep_step)
    monkeypatch.setattr(served_module, "time", clock)

    session = ServedExternalSession(model="outside-model", timeout_s=600.0, poll_s=1.0)
    session.prepare_initial_observation(
        "Put the cup away.",
        prompt="unused",
        workspace=tmp_path,
        environment_metadata={"deadline_monotonic": 105.0},
    )

    outcome = session.run(_task(), workspace=tmp_path)

    assert (directory / DONE_FILE).exists()
    assert outcome.termination_reason == "timeout"
    assert outcome.final_text == ""
    assert [event.kind for event in outcome.events] == ["tool_call", "tool_result"]
    assert clock.now == pytest.approx(expected_now)


def test_report_before_deadline_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _served_dir(tmp_path, monkeypatch)

    def on_sleep(now: float) -> None:
        if now >= 103.0 and not (directory / DONE_FILE).exists():
            _write_done(directory, reason="final", final_text="done on time")

    clock = _FakeClock(start=100.0, on_sleep=on_sleep)
    monkeypatch.setattr(served_module, "time", clock)

    session = ServedExternalSession(model="outside-model", timeout_s=600.0, poll_s=1.0)
    session.prepare_initial_observation(
        "Put the cup away.",
        prompt="unused",
        workspace=tmp_path,
        environment_metadata={"deadline_monotonic": 105.0},
    )

    outcome = session.run(_task(), workspace=tmp_path)

    assert outcome.termination_reason == "final"
    assert outcome.final_text == "done on time"
    assert clock.now == pytest.approx(103.0)


def test_cancel_before_deadline_accepts_report_within_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _served_dir(tmp_path, monkeypatch)
    cancel = threading.Event()
    recorded = False

    def on_sleep(now: float) -> None:
        nonlocal recorded
        if now >= 102.0 and not cancel.is_set():
            cancel.set()
        if now >= 106.0 and not recorded:
            # Stepping call finishes flushing during post-cancel drain (even past deadline=105).
            _append_event(directory, call_id="c1", name="finish")
            recorded = True
        if now >= 107.0 and not (directory / DONE_FILE).exists():
            _write_done(
                directory,
                reason="final",
                final_text="stopped cleanly",
                usage={"input_tokens": 7},
            )

    clock = _FakeClock(start=100.0, on_sleep=on_sleep)
    monkeypatch.setattr(served_module, "time", clock)

    session = ServedExternalSession(
        model="outside-model", timeout_s=600.0, poll_s=1.0, drain_s=10.0
    )
    session.prepare_initial_observation(
        "Put the cup away.",
        prompt="unused",
        workspace=tmp_path,
        environment_metadata={"deadline_monotonic": 105.0},
    )

    outcome = session.run(_task(), workspace=tmp_path, cancel=cancel)

    assert outcome.termination_reason == "final"
    assert outcome.final_text == "stopped cleanly"
    assert outcome.usage == {"input_tokens": 7}
    assert [event.kind for event in outcome.events] == ["tool_call", "tool_result", "message"]
    assert clock.now == pytest.approx(107.0)


def test_cancel_before_deadline_without_report_returns_cancelled_after_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _served_dir(tmp_path, monkeypatch)
    cancel = threading.Event()
    recorded = False

    def on_sleep(now: float) -> None:
        nonlocal recorded
        if now >= 102.0 and not cancel.is_set():
            cancel.set()
        if now >= 106.0 and not recorded:
            _append_event(directory, call_id="c1", name="vla_act")
            recorded = True

    clock = _FakeClock(start=100.0, on_sleep=on_sleep)
    monkeypatch.setattr(served_module, "time", clock)

    session = ServedExternalSession(
        model="outside-model", timeout_s=600.0, poll_s=1.0, drain_s=10.0
    )
    session.prepare_initial_observation(
        "Put the cup away.",
        prompt="unused",
        workspace=tmp_path,
        environment_metadata={"deadline_monotonic": 105.0},
    )

    outcome = session.run(_task(), workspace=tmp_path, cancel=cancel)

    assert outcome.termination_reason == "cancelled"
    assert outcome.final_text == ""
    assert [event.kind for event in outcome.events] == ["tool_call", "tool_result"]
    assert clock.now == pytest.approx(112.0)


def test_cancel_after_deadline_already_expired_still_returns_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _served_dir(tmp_path, monkeypatch)
    cancel = threading.Event()

    def on_sleep(now: float) -> None:
        if now >= 105.0:
            cancel.set()
            _write_done(directory, reason="final", final_text="late after cancel")

    clock = _FakeClock(start=100.0, on_sleep=on_sleep)
    monkeypatch.setattr(served_module, "time", clock)

    session = ServedExternalSession(
        model="outside-model", timeout_s=600.0, poll_s=1.0, drain_s=10.0
    )
    session.prepare_initial_observation(
        "Put the cup away.",
        prompt="unused",
        workspace=tmp_path,
        environment_metadata={"deadline_monotonic": 105.0},
    )

    outcome = session.run(_task(), workspace=tmp_path, cancel=cancel)

    assert outcome.termination_reason == "timeout"
    assert outcome.final_text == ""
    assert clock.now == pytest.approx(105.0)
