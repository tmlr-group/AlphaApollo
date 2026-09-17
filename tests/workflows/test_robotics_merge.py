"""CLI contracts using constructed episodes persisted by the canonical writer."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.reasoning.robotics.controller import DriverDecision, EpisodeSpec, run_robot_episode
from alphaapollo.reasoning.robotics.sharding import EpisodePlan
from alphaapollo.workflows._robotics import merge as robotics_merge
from alphaapollo.workflows.records import write_robot_episode_evidence


class _Driver:
    def decide(self, request: object) -> DriverDecision:
        return DriverDecision(actions=(RobotAction(kind="move"),))


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, list[Path]]:
    spec = EpisodeSpec(
        episode_id="run:suite:000:000",
        profile_id="profile",
        profile_digest="a" * 64,
        suite="suite",
        task_uid="suite:0",
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=7,
        simulator_seed_scope="episode",
        settling_action=RobotAction(kind="settle"),
        settling_steps=1,
        prediction_horizon=1,
        replan_steps=1,
        policy_horizon=1,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="b" * 64,
        driver_identity="fake-v1",
        task=RobotTask(
            task_id="task", benchmark="fake", instruction="move", environment_version="v1"
        ),
    )
    plan = EpisodePlan((spec, replace(spec, episode_id="run:suite:000:001", rollout_index=1)))
    paths = []
    for index, episode in enumerate(plan.episodes):
        backend = FakeBackend(
            initial_observation=RobotObservation(state={}),
            transitions=tuple(
                RobotTransition(
                    observation=RobotObservation(state={"step": step}),
                    steps_used=step,
                    terminated=False,
                    truncated=False,
                    success=None,
                )
                for step in (1, 2)
            ),
        )
        try:
            result = run_robot_episode(episode, _Driver(), backend)
        finally:
            backend.close()
        assert result.correct is False
        path = tmp_path / f"episode-{index}.json"
        write_robot_episode_evidence(path, result, evaluator_identity="evaluator-v1")
        paths.append(path)
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "digest": plan.digest,
                "evaluator_identity": "evaluator-v1",
                "episodes": [episode.to_dict() for episode in plan.episodes],
            }
        )
    )
    return path, paths


def test_cli_reads_persisted_controller_evidence_in_parent_order(files, tmp_path: Path) -> None:
    plan, evidence = files
    output = tmp_path / "merged.json"
    original = [path.read_bytes() for path in evidence]
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphaapollo.workflows._robotics.merge",
            "--plan",
            str(plan),
            "--evidence",
            *(str(path) for path in reversed(evidence)),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    index = json.loads(output.read_text())
    assert index["scope"] == "diagnostic"
    assert index["complete"] is True
    assert index["parent_digest"] == json.loads(plan.read_text())["digest"]
    assert [item["evidence_path"] for item in index["episodes"]] == [
        str(path.resolve()) for path in evidence
    ]
    assert [item["evidence_sha256"] for item in index["episodes"]] == [
        hashlib.sha256(raw).hexdigest() for raw in original
    ]
    assert all(item["projection"]["correct"] is False for item in index["episodes"])
    assert all(item["projection"]["policy_steps"] == 1 for item in index["episodes"])
    assert [path.read_bytes() for path in evidence] == original


@pytest.mark.parametrize("selection,message", [([0], "missing"), ([0, 0], "duplicate")])
def test_cli_rejects_incomplete_or_duplicate_results(
    files, tmp_path: Path, selection, message
) -> None:
    plan, evidence = files
    output = tmp_path / "merged.json"
    with pytest.raises(ValueError, match=message):
        robotics_merge.run(plan=plan, evidence=[evidence[i] for i in selection], output=output)
    assert not output.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("driver_identity", "other-method"),
        ("run_manifest_digest", "c" * 64),
        ("reset_seed", 99),
    ],
)
def test_cli_rejects_mismatched_conditions(files, tmp_path: Path, field, value) -> None:
    plan, evidence = files
    payload = json.loads(evidence[0].read_text())
    payload["episode"][field] = value
    evidence[0].write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="mismatched identity"):
        robotics_merge.run(plan=plan, evidence=evidence, output=tmp_path / "merged.json")


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("digest", "0" * 64, "parent plan digest"),
        ("evaluator_identity", "other-evaluator", "invalid evidence"),
        ("version", True, "unsupported"),
        ("unexpected", 1, "must contain"),
    ],
)
def test_cli_validates_parent_sidecar(files, tmp_path: Path, field, value, message) -> None:
    plan, evidence = files
    payload = json.loads(plan.read_text())
    payload[field] = value
    plan.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=message):
        robotics_merge.run(plan=plan, evidence=evidence, output=tmp_path / "merged.json")


def test_cli_refuses_unknown_spec_fields(files, tmp_path: Path) -> None:
    plan, evidence = files
    payload = json.loads(plan.read_text())
    payload["episodes"][0]["extra_seed"] = 1
    plan.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="invalid episode specification"):
        robotics_merge.run(plan=plan, evidence=evidence, output=tmp_path / "merged.json")


@pytest.mark.parametrize(
    "text,message",
    [
        ('{"version": 1, "version": 2}', "duplicate JSON"),
        ('{"value": NaN}', "non-finite"),
        ('{"value": Infinity}', "non-finite"),
    ],
)
def test_cli_refuses_ambiguous_json(files, tmp_path: Path, text, message) -> None:
    plan, evidence = files
    plan.write_text(text)
    with pytest.raises(ValueError, match=message):
        robotics_merge.run(plan=plan, evidence=evidence, output=tmp_path / "merged.json")


def test_cli_failure_exits_nonzero_without_output(files, tmp_path: Path, capsys) -> None:
    plan, evidence = files
    output = tmp_path / "merged.json"
    with pytest.raises(SystemExit) as error:
        robotics_merge.main(
            [
                "--plan",
                str(plan),
                "--evidence",
                str(evidence[0]),
                "--output",
                str(output),
            ]
        )
    assert error.value.code == 2
    assert "incomplete run" in capsys.readouterr().err
    assert not output.exists()


def test_cli_never_overwrites_existing_or_concurrently_created_output(
    files, tmp_path: Path, monkeypatch
) -> None:
    plan, evidence = files
    output = tmp_path / "merged.json"
    output.write_text("existing")
    with pytest.raises(FileExistsError):
        robotics_merge.run(plan=plan, evidence=evidence, output=output)
    assert output.read_text() == "existing"
    output.unlink()
    link = os.link

    def publish(source, destination):
        Path(destination).write_text("concurrent")
        link(source, destination)

    monkeypatch.setattr(robotics_merge.os, "link", publish)
    with pytest.raises(FileExistsError):
        robotics_merge.run(plan=plan, evidence=evidence, output=output)
    assert output.read_text() == "concurrent"
    assert not list(tmp_path.glob(".merged.json.*.tmp"))
