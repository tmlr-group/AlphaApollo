# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Provider-neutral continuation decisions retain Environment authority and evidence."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

from alphaapollo.reasoning.runtime.environment_episode import (
    EnvironmentEpisode,
    EnvironmentEpisodeOptions,
)


def _episode(tmp_path: Path, **options: int) -> EnvironmentEpisode:
    return EnvironmentEpisode(tmp_path, ("inspect_document",), EnvironmentEpisodeOptions(**options))


def _feedback(episode: EnvironmentEpisode, **content: object) -> None:
    payload = {"ok": True, "content": content}
    episode.record_tool_result(payload, [{"type": "text", "text": json.dumps(payload)}])


def test_plain_external_runtime_does_not_import_posix_observation_storage() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sys

for name in ("O_DIRECTORY", "O_NOFOLLOW"):
    if hasattr(os, name):
        delattr(os, name)

from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime
from alphaapollo.reasoning.runtime.environment_episode import EnvironmentEpisode

assert "alphaapollo.reasoning.runtime.observation_history" not in sys.modules
""",
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["max_continuations", "network_retries"])
@pytest.mark.parametrize("value", [-1, 4, True, 1.5, "1"])
def test_invalid_budgets_fail_at_option_construction(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        EnvironmentEpisodeOptions(**{name: value})


@pytest.mark.parametrize("max_continuations", [0, 3])
@pytest.mark.parametrize("network_retries", [0, 3])
def test_network_and_early_finish_budgets_are_independent_and_bounded(
    tmp_path: Path, max_continuations: int, network_retries: int
) -> None:
    episode = _episode(
        tmp_path, max_continuations=max_continuations, network_retries=network_retries
    )
    episode.initial_content("Inspect this document")

    for count in range(max(max_continuations, network_retries)):
        if count < network_retries:
            retry = episode.failed_turn("temporary disconnect", retryable=True)
            assert retry is not None
            assert retry.delay_s == (5, 15, 30)[count]
            assert retry.prompt == (
                "Continue this same episode after the failed model network stream. "
                "Read the latest observations/history.jsonl. "
                "Do not reset or replay executed actions."
            )
        if count < max_continuations:
            continuation = episode.completed_turn()
            assert continuation is not None
            assert continuation.delay_s == 0
            assert continuation.prompt == (
                "The same Environment episode is unfinished. Continue from its latest "
                "recorded observation; do not reset or replay executed actions."
            )

    with pytest.raises(RuntimeError, match="temporary disconnect"):
        episode.failed_turn("temporary disconnect", retryable=True)
    with pytest.raises(RuntimeError, match="repeatedly ended"):
        episode.completed_turn()
    assert episode.metadata == {
        "network_retries": network_retries,
        "premature_turn_continuations": max_continuations,
    }
    # A host continuation is a request to the model, not a new Environment observation.
    assert len((tmp_path / "observations/history.jsonl").read_text().splitlines()) == 1


def test_tool_free_stage_returns_without_continuation_even_with_zero_budget(tmp_path: Path) -> None:
    episode = EnvironmentEpisode(
        tmp_path, (), EnvironmentEpisodeOptions(max_continuations=0, network_retries=1)
    )
    episode.initial_content("Read-only review")
    assert episode.completed_turn() is None
    assert episode.failed_turn("temporary disconnect", retryable=True) is not None
    assert episode.completed_turn() is None
    assert episode.metadata == {"network_retries": 1, "premature_turn_continuations": 0}


def test_metadata_snapshot_cannot_change_continuation_budgets(tmp_path: Path) -> None:
    episode = _episode(tmp_path, max_continuations=1, network_retries=1)
    snapshot = episode.metadata
    snapshot.update(
        network_retries=99, premature_turn_continuations=99, environment_terminated=True
    )

    assert episode.completed_turn() is not None
    retry = episode.failed_turn("temporary disconnect", retryable=True)
    assert retry is not None and retry.delay_s == 5
    expected = {"network_retries": 1, "premature_turn_continuations": 1}
    assert episode.metadata == expected
    assert snapshot == {
        "network_retries": 99,
        "premature_turn_continuations": 99,
        "environment_terminated": True,
    }

    snapshot = episode.metadata
    snapshot.clear()
    snapshot.update(network_retries=0, premature_turn_continuations=0)
    with pytest.raises(RuntimeError, match="repeatedly ended"):
        episode.completed_turn()
    with pytest.raises(RuntimeError, match="temporary disconnect"):
        episode.failed_turn("temporary disconnect", retryable=True)
    assert episode.metadata == expected


def test_permanent_failure_never_spends_retry_budget(tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    episode.initial_content("Inspect this document")
    with pytest.raises(RuntimeError, match="authentication failed"):
        episode.failed_turn("authentication failed", retryable=False)
    assert episode.metadata == {"network_retries": 0, "premature_turn_continuations": 0}


@pytest.mark.parametrize("terminal", [False, True])
def test_uncertain_action_blocks_all_continuation_even_when_terminal(
    tmp_path: Path, terminal: bool
) -> None:
    episode = _episode(tmp_path)
    episode.initial_content("Inspect this document")
    _feedback(
        episode,
        environment_terminated=terminal,
        tool={"progress_uncertain": True},
    )
    # The feedback survives so the caller can acknowledge and retain the partial action.
    assert len((tmp_path / "observations/history.jsonl").read_text().splitlines()) == 2
    with pytest.raises(RuntimeError, match="progress is uncertain"):
        episode.stop_after_tool_result()
    with pytest.raises(RuntimeError, match="progress is uncertain"):
        episode.completed_turn()
    with pytest.raises(RuntimeError, match="progress is uncertain"):
        episode.failed_turn("temporary disconnect", retryable=True)
    assert episode.metadata == {"network_retries": 0, "premature_turn_continuations": 0}


@pytest.mark.parametrize("success", [False, True])
def test_environment_terminal_prevents_continuation_regardless_of_success(
    tmp_path: Path, success: bool
) -> None:
    episode = _episode(tmp_path, max_continuations=0, network_retries=0)
    episode.initial_content("Inspect this document")
    snapshot = episode.metadata
    _feedback(episode, environment_terminated=True, success=success)
    # Recording precedes transport acknowledgement; reporting waits for the stop check.
    assert "environment_terminated" not in episode.metadata
    assert episode.stop_after_tool_result() is True
    assert "environment_terminated" not in snapshot
    assert episode.completed_turn() is None
    assert episode.failed_turn("temporary disconnect", retryable=True) is None
    episode.metadata.clear()
    assert episode.metadata == {
        "network_retries": 0,
        "premature_turn_continuations": 0,
        "environment_terminated": True,
    }


def test_rejected_action_and_model_success_text_do_not_finish_environment(tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    episode.initial_content("Inspect this document")
    payload = {
        "ok": False,
        "content": json.dumps(
            {
                "environment_terminated": False,
                "tool": {"progress_uncertain": False, "error": "invalid arguments"},
            }
        ),
    }
    episode.record_tool_result(payload, [{"type": "text", "text": "The model says success."}])
    assert episode.stop_after_tool_result() is False
    assert episode.completed_turn() is not None
    assert "environment_terminated" not in episode.metadata


@pytest.mark.parametrize(
    "payload",
    [
        {"ok": False, "error": {"code": "socket_failure"}},
        {"content": "not JSON"},
        {"content": "[]"},
        {"content": None},
    ],
)
def test_malformed_feedback_raises_without_recording_a_success_or_observation(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    episode = _episode(tmp_path)
    episode.initial_content("Inspect this document")
    index = tmp_path / "observations/history.jsonl"
    previous = index.read_bytes()
    with pytest.raises((RuntimeError, ValueError)):
        episode.record_tool_result(payload, [{"type": "text", "text": "Unusable feedback"}])
    assert index.read_bytes() == previous
    assert episode.stop_after_tool_result() is False
    assert "environment_terminated" not in episode.metadata


def test_history_contains_only_delivered_initial_prompt_images_and_feedback(tmp_path: Path) -> None:
    episode = _episode(tmp_path)
    prompt = "Inspect this document.\n\nRecall: verify the citations."
    image_bytes = b"public-image-bytes"
    image = {
        "type": "image",
        "mimeType": "image/png",
        "data": base64.b64encode(image_bytes).decode(),
    }
    initial = episode.initial_content(prompt, [image])
    assert initial[:-1] == [{"type": "text", "text": prompt}, image]
    blocks = [{"type": "text", "text": "Observed citation is missing"}]
    output = episode.record_tool_result(
        {"content": {"environment_terminated": False, "not_delivered": "UNSHOWN-CANARY"}},
        blocks,
    )
    assert output[:-1] == blocks
    assert episode.completed_turn() is not None
    with pytest.raises(RuntimeError, match="already recorded"):
        episode.initial_content("Do not replace the original observation")

    recalls = [
        json.loads(line)
        for line in (tmp_path / "observations/history.jsonl").read_text().splitlines()
    ]
    assert [item["observation_index"] for item in recalls] == [0, 1]
    records = [(tmp_path / item["record_path"]).read_text() for item in recalls]
    assert json.loads(records[0])["content"][0] == {"type": "text", "text": prompt}
    assert (tmp_path / recalls[0]["image_paths"][0]).read_bytes() == image_bytes
    assert json.loads(records[1])["content"] == blocks
    assert "UNSHOWN-CANARY" not in "".join(records)
