# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Contract tests for the shared external-agent CLI runner seam."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external import cli as cli_module
from alphaapollo.reasoning.runtime.external.cli import (
    CliRun,
    CliSettings,
    finalize_outcome,
    host_cli_runner,
    run_cli,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalRunOutcome


def test_cli_settings_rejects_a_non_callable_runner() -> None:
    with pytest.raises(TypeError, match="runner must be callable"):
        CliSettings(runner="host")  # type: ignore[arg-type]


def test_run_cli_keeps_the_legacy_runner_signature_when_cancel_is_supplied(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def legacy_runner(
        argv: list[str],
        *,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        env: dict[str, str] | None,
    ) -> CliRun:
        calls.append(
            {
                "argv": argv,
                "prompt": prompt,
                "workspace": workspace,
                "timeout_s": timeout_s,
                "env": env,
            }
        )
        return CliRun("done\n", "", 0, timed_out=False)

    result = run_cli(
        ["agent", "--json"],
        prompt="solve",
        workspace=tmp_path,
        settings=CliSettings(timeout_s=3, env={"KEY": "value"}, runner=legacy_runner),
        cancel=threading.Event(),
    )

    assert result.stdout == "done\n"
    assert calls == [
        {
            "argv": ["agent", "--json"],
            "prompt": "solve",
            "workspace": tmp_path,
            "timeout_s": 3.0,
            "env": {"KEY": "value"},
        }
    ]


def test_run_cli_forwards_cancel_to_a_capable_runner_and_trims_its_partial_record(
    tmp_path: Path,
) -> None:
    stop = threading.Event()
    stop.set()
    received: list[threading.Event | None] = []

    def cancellable_runner(
        argv: list[str],
        *,
        prompt: str,
        workspace: Path,
        timeout_s: float,
        env: dict[str, str] | None,
        cancel: threading.Event | None = None,
    ) -> CliRun:
        del argv, prompt, workspace, timeout_s, env
        received.append(cancel)
        return CliRun('{"complete":true}\n{"partial"', "", -1, timed_out=False, cancelled=True)

    result = run_cli(
        ["agent"],
        prompt="solve",
        workspace=tmp_path,
        settings=CliSettings(runner=cancellable_runner),
        cancel=stop,
    )

    assert received == [stop]
    assert result.stdout == '{"complete":true}\n'
    assert result.cancelled is True
    assert result.timed_out is False
    assert result.dropped_partial_record is True


def test_host_runner_returns_cancelled_without_spawning_when_signal_is_pre_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_spawn(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a pre-cancelled invocation must not spawn")

    monkeypatch.setattr(cli_module.subprocess, "Popen", unexpected_spawn)
    stop = threading.Event()
    stop.set()

    result = host_cli_runner(
        ["agent"],
        prompt="solve",
        workspace=tmp_path,
        timeout_s=1,
        env=None,
        cancel=stop,
    )

    assert result == CliRun("", "", -1, timed_out=False, cancelled=True)


def test_host_runner_kills_an_in_flight_process_when_cancel_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = threading.Event()
    inputs: list[str | None] = []
    killed: list[object] = []

    class BlockingProcess:
        pid = 123
        returncode = None

        def communicate(
            self, input: str | None = None, timeout: float | None = None
        ) -> tuple[str, str]:
            inputs.append(input)
            if len(inputs) == 1:
                stop.set()
                raise subprocess.TimeoutExpired(["agent"], timeout)
            return "complete\npartial", ""

    process = BlockingProcess()
    monkeypatch.setattr(cli_module.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(cli_module, "_kill_process_group", killed.append)

    result = host_cli_runner(
        ["agent"],
        prompt="solve",
        workspace=tmp_path,
        timeout_s=1,
        env=None,
        cancel=stop,
    )

    assert result.cancelled is True
    assert result.timed_out is False
    assert result.stdout == "complete\npartial"
    assert inputs == ["solve", None]
    assert killed == [process]


def test_cancelled_run_is_not_reported_as_an_external_error() -> None:
    outcome = finalize_outcome(
        ExternalRunOutcome(final_text="partial"),
        CliRun("", "", -1, timed_out=False, cancelled=True),
        timeout_s=10,
    )

    assert outcome.termination_reason == "cancelled"
    assert outcome.provider_metadata == {
        "cancelled_by_runtime": True,
        "partial_stream": True,
    }
