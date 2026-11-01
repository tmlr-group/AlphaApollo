# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Offline compatibility coverage joining external sessions to Verifier feedback."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external import available_agents
from alphaapollo.reasoning.runtime.external.cli import CliRun
from alphaapollo.reasoning.verification import (
    VerificationRequest,
    VerificationResult,
    Verifier,
    register_custom_verifier,
)
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.run import run

_PRIVATE_ANSWER = "private-answer-42"
_FEEDBACK = "The arithmetic result is incorrect; recompute the sum."


class _ExactAnswerVerifier(Verifier):
    """Independently grade candidates while exposing only corrective feedback."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self._answer = str(config["answer"])

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        return [
            VerificationResult(
                request_id=request.request_id,
                verdict="pass" if request.candidate == self._answer else "fail",
                candidate=request.candidate,
                candidate_ref=request.candidate_ref,
                feedback="Accepted." if request.candidate == self._answer else _FEEDBACK,
                details={"private_grade": request.candidate == self._answer},
            )
            for request in requests
        ]

    def close(self) -> None:
        return None


def _stream(agent: str, answer: str) -> str:
    if agent == "codex":
        return "\n".join(
            (
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {"id": "answer", "type": "agent_message", "text": answer},
                    }
                ),
                json.dumps({"type": "turn.completed", "usage": {}}),
            )
        )
    if agent == "claude_code":
        return json.dumps({"type": "result", "subtype": "success", "result": answer})
    if agent == "pi":
        return "\n".join(
            (
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": answer}],
                        },
                    }
                ),
                json.dumps({"type": "agent_settled"}),
            )
        )
    raise AssertionError(f"no deterministic stream fixture for {agent!r}")


def _mapping(tmp_path: Path, agent: str, verifier_name: str) -> dict[str, Any]:
    (tmp_path / "prepared.jsonl").write_text(
        json.dumps({"task_id": "sum", "question": "Compute 19 + 23."}) + "\n",
        encoding="utf-8",
    )
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "external-verifier-compatibility",
            "roles": [
                {"id": "solver", "target": "solver", "system_prompt": "Solve exactly."},
                {"id": "verifier", "target": "verifier"},
            ],
            "steps": [
                {"id": "solve", "kind": "agent", "role": "solver"},
                {"id": "verify", "kind": "verifier", "role": "verifier"},
                {
                    "id": "revise",
                    "kind": "agent",
                    "role": "solver",
                    "input_template": (
                        "Previous candidate: {candidate}\nVerifier feedback: {feedback}"
                    ),
                },
                {
                    "id": "accepted",
                    "kind": "agent",
                    "role": "solver",
                    "input_template": "Return the accepted candidate unchanged: {candidate}",
                    "output": True,
                },
            ],
            "entry_step": "solve",
            "transitions": [
                {"source": "solve", "target": "verify"},
                {"source": "verify", "target": "accepted", "condition": "passed"},
                {
                    "source": "verify",
                    "target": "revise",
                    "condition": "not_passed",
                    "max_iterations": 1,
                },
                {"source": "verify", "target": None, "condition": "not_passed"},
                {"source": "revise", "target": "verify"},
            ],
        },
        "dataset": {
            "path": "prepared.jsonl",
            "format": "jsonl",
            "input_key": "question",
            "id_key": "task_id",
        },
        "runtimes": {
            "solver": {
                "type": "external",
                "options": {"agent": agent, "model": "offline-model", "session": {}},
            }
        },
        "verifiers": {
            "verifier": {
                "type": "custom",
                "options": {
                    "name": verifier_name,
                    "config": {"answer": "42", "private_token": _PRIVATE_ANSWER},
                },
            }
        },
        "environment": {"type": "none"},
        "output": {"directory": "output", "format": "jsonl"},
    }


@pytest.mark.parametrize("agent", ("codex", "claude_code", "pi"))
def test_registered_external_session_revises_from_independent_verifier_feedback(
    agent: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert agent in available_agents()
    prompts: list[str] = []

    def spawn(argv: list[str], *, prompt: str, workspace: Path, **_: object) -> CliRun:
        del argv, workspace
        prompts.append(prompt)
        answer = "41" if len(prompts) == 1 else "42"
        return CliRun(_stream(agent, answer), "", 0, timed_out=False)

    monkeypatch.setattr("alphaapollo.reasoning.runtime.external.cli.host_cli_runner", spawn)
    verifier_name = f"tests.compatibility.{agent}"
    register_custom_verifier(verifier_name, _ExactAnswerVerifier, replace=True)
    config = parse_run_config(_mapping(tmp_path, agent, verifier_name), base_dir=tmp_path)

    (result,) = run(config)

    assert len(prompts) == 3
    assert _FEEDBACK in prompts[1]
    assert "Previous candidate: 41" in prompts[1]
    assert all(_PRIVATE_ANSWER not in prompt for prompt in prompts)
    assert [step.step_id for step in result.steps] == [
        "solve",
        "verify",
        "revise",
        "verify",
        "accepted",
    ]
    assert result.steps[0].output.final_text == "41"
    first_verification = result.steps[1].output
    assert isinstance(first_verification, VerificationResult)
    assert first_verification.verdict == "fail"
    assert first_verification.candidate == "41"
    assert first_verification.feedback == _FEEDBACK
    assert result.steps[2].output.final_text == "42"
    final_verification = result.steps[3].output
    assert isinstance(final_verification, VerificationResult)
    assert final_verification.verdict == "pass"
    assert final_verification.candidate == "42"
    assert final_verification.details == {"private_grade": True}
    assert result.output.final_text == "42"


@pytest.mark.parametrize("agent", ("opencode", "deepseek_harness"))
def test_unregistered_shortlist_agent_is_rejected_before_process_spawn(
    agent: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_spawn(*_args: object, **_kwargs: object) -> CliRun:
        raise AssertionError("an unregistered agent must be rejected before process spawn")

    monkeypatch.setattr(
        "alphaapollo.reasoning.runtime.external.cli.host_cli_runner", must_not_spawn
    )
    verifier_name = f"tests.compatibility.unregistered.{agent}"
    register_custom_verifier(verifier_name, _ExactAnswerVerifier, replace=True)
    config = parse_run_config(_mapping(tmp_path, agent, verifier_name), base_dir=tmp_path)

    with pytest.raises(ConfigError, match="options.agent must be one of"):
        validate_composition_config(config)
