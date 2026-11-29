"""Full prepared task streams use the native planner and lifecycle contracts."""

import copy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from alphadiana.benchmarks.robotics.robodojo import RoboDojoBenchmark
from alphadiana.data_preprocess.robotics import prepare_robodojo
from alphadiana.data_preprocess.robotics.protocols import robodojo_official as official
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import ROBODOJO_REVISION

from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan, parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.jobs import plan_jobs
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config


@pytest.fixture
def official_config(tmp_path, monkeypatch):
    source = tmp_path / "source"
    modules = source / "task/RoboDojo/tasks"
    modules.mkdir(parents=True)
    cases = []
    for case in official.case_specs():
        (modules / (case["runtime_task"] + ".py")).write_text(
            "class Task:\n def reset(self):\n"
            f"  self.step_lim = {official.TASK_HORIZONS[case['task']]}\n"
        )
        cases.append(
            {
                **case,
                "layout": {"path": "opaque.json", "sha256": "b" * 64},
                "native_support_trajectories": [],
            }
        )
    panel = dict(
        panel_id=official.PROTOCOL,
        panel_sha256="a" * 64,
        eval_seed=0,
        native_source_commit=ROBODOJO_REVISION,
        cases=cases,
    )
    monkeypatch.setattr(prepare_robodojo, "native_panel", lambda **kwargs: copy.deepcopy(panel))
    dataset = prepare_robodojo.prepare(
        native_checkout=source,
        output_root=tmp_path / "data",
        dataset_name="robodojo_official",
        output_format="jsonl",
        official_full=True,
    )
    profile_path = Path("alphaapollo/configs/domains/robotics/profiles/robodojo/official_v1.yaml")
    profile = yaml.safe_load(profile_path.read_text())
    return dict(
        version=2,
        workflow=None,
        runtimes={},
        verifiers={},
        evaluation_profile=profile,
        dataset=dict(
            path=str(dataset.public_splits["test"]),
            format="jsonl",
            split="test",
            input_key="statement",
            id_key="task_uid",
            task_payload_path=str(dataset.private_splits["test"]),
            task_payload_key="env_payload",
            task_payload_envelope="robot_task",
        ),
        environment=dict(
            type="robotics",
            options=dict(
                artifact_root=str(tmp_path / "artifacts"),
                backend=dict(
                    type="robodojo",
                    options=dict(
                        native_checkout=str(source),
                        evaluation_panel=str(dataset.root / "private/robodojo_panel.json"),
                        host="127.0.0.1",
                        port=31000,
                        timeout_s=300,
                        startup_timeout_s=600,
                        worker_command=["/prepared/worker"],
                    ),
                ),
            ),
        ),
        deployment=dict(
            type="robodojo_native",
            options=dict(
                command=["/prepared/policy"],
                checkpoint="/prepared/checkpoint",
                checkpoint_sha256="a" * 64,
                port=32000,
                harness_port=32001,
                shared=True,
                reuse_for_task=True,
                max_batch=8,
                window_ms=10,
                max_pending=128,
            ),
        ),
        driver=dict(type="direct", options={}),
        execution=dict(
            scope="diagnostic",
            run_id="official-contract",
            concurrency=8,
            resume=False,
            engine="harness",
            harness_endpoint="ws://127.0.0.1:32001",
            parallel_unit="task",
            task_timeout_s=172800,
            coverage=dict(suites=["robodojo"], tasks="all", rollouts="all"),
        ),
        scoring=dict(type="robotics_episode", report_name="report.json"),
        output=dict(directory=str(tmp_path / "output"), format="jsonl"),
    )


def test_full_producer_consumer_plan_and_ordered_variant_boundary(official_config):
    config = parse_robotics_run_config(official_config)
    if os.name == "posix" and callable(getattr(os, "waitid", None)) and hasattr(os, "WNOWAIT"):
        validate_composition_config(config)
    else:
        with pytest.raises(ConfigError, match="require POSIX process groups and waitid/WNOWAIT"):
            validate_composition_config(config)
    plan = build_robotics_episode_plan(
        config, load_prepared_inputs(config), driver_identity="constructed"
    )
    tasks = RoboDojoBenchmark().load_tasks(dict(panel="official"))
    assert len(plan) == len(tasks) == 2100
    assert len({p.episode_id for p in plan}) == 2100
    assert [(p.task.backend_metadata["case"]["case_id"], p.policy_horizon) for p in plan] == [
        (t.metadata["robotics"]["case"]["case_id"], t.metadata["robotics"]["horizon"])
        for t in tasks
    ]
    jobs = plan_jobs(config, plan)
    assert len(jobs) == 42 and all(len(job.indices) == 50 for job in jobs)
    assert sorted(i for job in jobs for i in job.indices) == list(range(2100))
    assert (plan[24].initial_state_index, plan[25].initial_state_index) == (24, 0)
    assert plan[25].rollout_index == 25


@pytest.mark.parametrize(
    "change", ["policy_restart", "episode_sharding", "non_native", "changed_horizon"]
)
def test_protocol_changes_rejected_before_resources(official_config, change):
    raw = copy.deepcopy(official_config)
    if change == "policy_restart":
        raw["deployment"]["options"]["reuse_for_task"] = False
    elif change == "episode_sharding":
        raw["execution"]["parallel_unit"] = "episode"
    elif change == "non_native":
        raw["execution"].update(engine="alphaapollo", harness_endpoint=None)
        raw["deployment"]["options"].pop("harness_port")
    else:
        raw["evaluation_profile"]["replan_steps"] = 10
    with pytest.raises(ValueError):
        validate_composition_config(parse_robotics_run_config(raw))


@pytest.mark.parametrize(
    "panel_id,official_protocol",
    [
        (official.PROTOCOL, True),
        ("robodojo_fast5x50_officialloop_v1", True),
        ("apollo_robodojo_panel60_v2", False),
        ("robodojo_fast10_v1", False),
    ],
)
@pytest.mark.parametrize(
    "done,poisoned", [(True, False), (False, False), (True, True), (False, True)]
)
def test_native_unstable_exclusion_only_applies_to_official_protocol(
    tmp_path, panel_id, official_protocol, done, poisoned
):
    from alphaapollo.domains.robotics.runtime.backends.robodojo.worker import NativeWorker

    worker = object.__new__(NativeWorker)
    worker.panel = {"panel_id": panel_id}
    worker.benchmark = SimpleNamespace(
        _env=SimpleNamespace(unstable_envs={0}), _current_layout_id=3
    )
    worker.done, worker.poisoned = done, poisoned
    worker.steps, worker.horizon, worker.success, worker.score = 20, 1100, False, 0.2
    worker.output = tmp_path
    outcome = worker._finish("terminal")
    excluded = official_protocol and done and not poisoned
    assert outcome["valid_for_success_rate"] is (done and not poisoned and not excluded)
    assert outcome["status"] == (
        "native_unstable_excluded"
        if excluded
        else "native_completed"
        if done
        else "incomplete"
        if poisoned
        else "native_stopped"  # a clean stop keeps the native state read at that step
    )
    assert outcome["native_success"] is False and outcome["score"] == 0.2
    if official_protocol:
        assert outcome["native_unstable"] is excluded
    else:
        assert "native_unstable" not in outcome


def test_fast_official_loop_panel_name_matches_diana():
    from alphadiana.data_preprocess.robotics.protocols import robodojo_fast5x50

    from alphaapollo.domains.robotics.runtime.backends.robodojo.worker import (
        FAST_OFFICIAL_LOOP_PROTOCOL,
    )

    assert FAST_OFFICIAL_LOOP_PROTOCOL == robodojo_fast5x50.PROTOCOL


def test_official_harness_recipe_preserves_native_coverage(monkeypatch, tmp_path):
    from pathlib import Path

    from alphaapollo.workflows.robotics import load_configured_robotics

    values = {
        "ALPHAAPOLLO_ROBODOJO_DATASET": tmp_path / "prepared",
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": tmp_path / "artifacts",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": tmp_path / "run",
        "APOLLO_ROBODOJO_CHECKOUT": tmp_path / "checkout",
        "APOLLO_ROBODOJO_WORKER_LAUNCHER": tmp_path / "worker.sh",
        "APOLLO_ROBODOJO_POLICY_LAUNCHER": tmp_path / "policy.sh",
        "APOLLO_ROBODOJO_CHECKPOINT": tmp_path / "checkpoint",
        "APOLLO_ROBODOJO_CHECKPOINT_SHA256": "0" * 64,
    }
    for name, value in values.items():
        monkeypatch.setenv(name, str(value))
    root = Path(__file__).resolve().parents[5]
    config = load_configured_robotics(
        root / "examples/robotics/configs/runs/robodojo_official_harness.yaml"
    )
    assert config.evaluation_profile.profile_id == "robodojo_official_v1"
    assert config.evaluation_profile.rollouts_per_task == 50
    assert config.evaluation_profile.suites[0].task_count == 42
    assert config.execution.engine == "harness"
    assert config.execution.parallel_unit == "task"
    assert config.execution.coverage.rollouts == "all"
    assert config.deployment.options["max_batch"] == 8
    assert config.deployment.options["reuse_for_task"] is True
