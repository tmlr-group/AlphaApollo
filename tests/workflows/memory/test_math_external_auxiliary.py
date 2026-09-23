# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Force pinned AdaEvolve's planning branch through a registered external harness."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.workflows.config import ResourceConfig, load_run_config
from alphaapollo.workflows.run import run_workflow


@pytest.mark.parametrize("failure", [None, "malformed", "schema", "timeout", "launch_error"])
@pytest.mark.parametrize("agent", ["codex", "claude_code", "pi", "codex_via_pi"])
def test_pinned_ada_stagnation_uses_same_native_harness_and_journals_evidence(
    agent: str,
    failure: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("skydiscover")
    from skydiscover.search.adaevolve.database import AdaEvolveDatabase
    from skydiscover.search.adaevolve.paradigm import generator as paradigm_generator

    monkeypatch.setattr(paradigm_generator, "INITIAL_BACKOFF_SECONDS", 0)

    from alphaapollo.common.environment import circle_packing
    from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
        ENVIRONMENT_SOCKET_NAME,
    )
    from alphaapollo.reasoning.runtime.external.cli import CliRun

    config = load_run_config(
        Path(__file__).parents[3] / "examples/circle_packing/configs/adaevolve.yaml"
    )
    assert config.memory is not None
    config = replace(
        config,
        runtimes={
            "solver": ResourceConfig(
                type="external",
                options={
                    "agent": agent,
                    "model": "planning-model",
                    "environment_mode": "final_response",
                },
            )
        },
        memory=replace(config.memory, options={**config.memory.options, "candidate_budget": 1}),
        output=replace(config.output, directory=tmp_path / "output"),
    )
    stagnation_checks = []

    def force_stagnation(self: object) -> bool:
        stagnation_checks.append(True)
        return True

    monkeypatch.setattr(AdaEvolveDatabase, "is_paradigm_stagnating", force_stagnation)

    evaluated = []

    class Runner:
        def run(self, program: str, context: object) -> circle_packing.CandidateRun:
            evaluated.append(program)
            return circle_packing.CandidateRun(
                payload={
                    "centers": [[0.1 + 0.2 * x, 0.1 + 0.2 * y] for x in range(5) for y in range(5)]
                    + [[0.0, 0.0]],
                    "radii": [0.08] * 25 + [0.0],
                    "reported_sum": 2.0,
                }
            )

    original = circle_packing.CirclePackingEnvironment
    monkeypatch.setattr(
        circle_packing,
        "CirclePackingEnvironment",
        lambda **options: original(runner=Runner(), **options),
    )

    invocations = []

    def spawn(argv: list[str], *, prompt: str, workspace: Path, **kwargs: object) -> CliRun:
        invocations.append((prompt, workspace))
        assert "planning-model" in argv
        assert "--system-prompt" not in argv
        assert not (workspace / ENVIRONMENT_SOCKET_NAME).exists()
        is_failed_attempt = failure is not None and len(invocations) == 1
        if is_failed_attempt and failure == "launch_error":
            raise OSError("native process unavailable")
        if '"json_schema"' in prompt:
            assert '"json_schema"' in prompt
            assert '"strict": true' in prompt
            response = json.dumps(
                {
                    "ideas": [
                        {
                            "idea": "new geometry",
                            "description": "rearrange the rows",
                            "what_to_optimize": "sum of radii",
                            "cautions": "avoid overlaps",
                            "approach_type": "numpy.array",
                        }
                    ]
                }
            )
        else:
            assert "new geometry" in prompt
            response = (
                "<<<<<<< SEARCH\n# EVOLVE-BLOCK-START\n=======\n"
                "# EVOLVE-BLOCK-START\n# candidate\n>>>>>>> REPLACE"
            )
        if is_failed_attempt and failure == "malformed":
            response = "malformed planning JSON"
        elif is_failed_attempt and failure == "schema":
            response = '{"unexpected": "not ideas"}'
        usage = {"input_tokens": 31 if is_failed_attempt else 12, "output_tokens": 7}
        if agent == "codex":
            records = [
                {"type": "item.completed", "item": {"type": "agent_message", "text": response}},
                {"type": "turn.completed", "usage": usage},
            ]
        elif agent == "claude_code":
            records = [
                {"type": "assistant", "message": {"content": [{"type": "text", "text": response}]}},
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": response,
                    "usage": usage,
                },
            ]
        else:
            records = [
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": response}],
                        "usage": usage,
                    },
                },
                {"type": "agent_settled"},
            ]
        return CliRun(
            "\n".join(json.dumps(row) for row in records) + "\n",
            "",
            0,
            timed_out=is_failed_attempt and failure == "timeout",
        )

    monkeypatch.setattr("alphaapollo.reasoning.runtime.external.cli.host_cli_runner", spawn)
    (result,) = run_workflow(config)
    assert result.status == "completed"
    assert stagnation_checks
    assert len(invocations) == (2 if failure is None else 3)
    # Auxiliary retries do not consume the candidate budget.
    assert len(evaluated) == 2  # initial program plus candidate; never planning JSON
    assert invocations[0][1] != invocations[1][1]
    assert all(not workspace.exists() for _, workspace in invocations)
    records = [
        json.loads(line)
        for line in (config.output.directory / "workflow-memory.jsonl").read_text().splitlines()
    ]
    auxiliary_records = [row for row in records if row["kind"] == "math_ada_paradigm_generation"]
    assert len(auxiliary_records) == (1 if failure is None else 2)
    auxiliary = auxiliary_records[-1]
    assert "error" not in auxiliary  # preserve the existing successful journal shape
    if failure is not None:
        failed = auxiliary_records[0]
        assert failed["request_id"].endswith("call-0")
        assert auxiliary["request_id"].endswith("call-1")
        assert failed["error"]["message"]
        assert failed["backend_metadata"]["runtime_seconds"] >= 0
        failed_external = failed["backend_metadata"]["external"]
        assert failed_external["agent"] == agent
        assert failed_external["model"] == "planning-model"
        if failure == "launch_error":
            assert failed["response"] is None
            assert failed["usage"] == {}  # no provider outcome means usage is unknown
            assert failed_external["events"] == []
            assert failed["error"] == {"type": "OSError", "message": "native process unavailable"}
        else:
            assert failed["usage"]["input_tokens"] == 31
            assert failed_external["events"][0]["raw"]
            if failure == "timeout":
                assert "timeout" in failed["error"]["message"]
                assert failed_external["termination_reason"] == "timeout"
            elif failure == "malformed":
                assert failed["response"] == "malformed planning JSON"
            else:
                assert failed["response"] == '{"unexpected": "not ideas"}'
                assert "schema" in failed["error"]["message"]
    metadata = auxiliary["backend_metadata"]
    assert metadata["runtime_seconds"] >= 0
    assert metadata["external"]["agent"] == agent
    assert metadata["external"]["model"] == "planning-model"
    assert metadata["external"]["events"][0]["raw"]
    assert metadata["external"]["response_format"]["enforcement"] == "local_json_schema"
    assert metadata["external"]["response_format"]["provider_native"] is False
    assert auxiliary["usage"]["input_tokens"] == 12
    assert json.loads(auxiliary["response"])["ideas"][0]["idea"] == "new geometry"
    assert len([row for row in records if row["kind"] == "math_candidate_observed"]) == 1
