"""Exercise the unmodified harness reset/step with a constructed native environment."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from alphadiana.data_preprocess.robotics.protocols.robodojo_panel import case_identity

from alphaapollo.domains.robotics.runtime.backends.robodojo.worker import NativeWorker


@pytest.fixture
def worker(tmp_path, monkeypatch):
    pytest.importorskip("vla_eval")
    from vla_eval.benchmarks.robodojo.benchmark import RoboDojoBenchmark

    events = []

    class Environment:
        step_lim = 1050
        seed_manager = SimpleNamespace(seed_list=list(range(4)))
        success = [False]
        robot_manager = SimpleNamespace(
            robot_list=[
                SimpleNamespace(type="target", arm_name=f"{a}_arm") for a in ("left", "right")
            ],
            get_end_effector_real_val=lambda r: {0: [0.01, 0.011]},
            get_real_endpose=lambda r: [[0, 0, 0, 1, 0, 0, 0]],
        )
        reward_manager = SimpleNamespace(
            get_score=lambda: [25],
            score_completed_count=[1],
            score_meta=[{"mode": "transition", "gradient": [25, 100]}],
        )
        failed_layouts = {0}
        motion_error = False

        def reset(self, seed):
            events.append(("reset", seed[0]))
            if seed[0] in self.failed_layouts:
                raise RuntimeError("constructed reset failure")

        def run_reward(self):
            events.append(("reward_registration",))

        def get_score(self):
            events.append(("score_registration",))

        def get_obs(self):
            events.append(("observe",))
            return dict(
                instruction="build the tower",
                vision={
                    name: {"color": np.zeros((4, 5, 3), np.uint8)}
                    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                },
                state={
                    "left_arm_joint_state": [0] * 6,
                    "left_ee_joint_state": [0.2],
                    "right_arm_joint_state": [0] * 6,
                    "right_ee_joint_state": [0.8],
                },
            )

        def take_action(self, action):
            events.append(("action", action))
            if self.motion_error:
                raise RuntimeError("physics failed after motion")

        def is_episode_end(self):
            events.append(("termination",))
            return True

    env = Environment()
    benchmark = RoboDojoBenchmark(root=str(tmp_path), tasks=["build_tower"])
    monkeypatch.setattr(benchmark, "_build_env", lambda task: env)
    cases = [
        dict(
            case_id=f"case-{i}",
            task="build_tower",
            runtime_task="build_tower",
            variant="standard",
            eval_seed=0,
            layout_id=i,
            reset_seed=i,
            rollout_index=i,
            simulator_initial_seed=0,
            policy_rng_seed=0,
            layout={"sha256": str(i) * 64},
        )
        for i in range(4)
    ]
    panel = dict(
        panel_id="test",
        panel_sha256="a" * 64,
        cases=cases,
        layout_candidates={"build_tower": cases},
    )
    first = tmp_path / "first"
    first.mkdir()
    case_file = first / "case.json"
    case_file.write_text(json.dumps(dict(case=cases[0], identity=case_identity(panel, cases[0]))))
    value = NativeWorker(benchmark, panel, case_file, first / "worker")
    value.test_env, value.test_events = env, events
    return value


def active(worker, op, **args):
    return worker.dispatch(op, dict(episode_id=worker.episode_id, step_id=worker.steps, **args))


def test_resume_starts_at_recorded_cursor_without_replaying_completed_layouts(worker, tmp_path):
    case = worker.panel["cases"][2]
    case_file = tmp_path / "resume.json"
    case_file.write_text(json.dumps(dict(case=case, identity=case_identity(worker.panel, case))))
    resumed = NativeWorker(worker.benchmark, worker.panel, case_file, tmp_path / "resumed", 3)
    reply = resumed.dispatch("reset", {"seed": 2})
    assert reply["metadata"]["layout_id"] == 3
    assert [event for event in worker.test_events if event[0] == "reset"] == [("reset", 3)]
    assert resumed.metadata["policy_stream_restarted"] is True


@pytest.mark.parametrize("cursor", [None, -1, 1, 4])
def test_resume_rejects_missing_or_out_of_reserve_cursor(worker, tmp_path, cursor):
    case = worker.panel["cases"][2]
    case_file = tmp_path / "invalid-resume.json"
    case_file.write_text(json.dumps(dict(case=case, identity=case_identity(worker.panel, case))))
    with pytest.raises(ValueError, match="layout zero|remaining native layout reserve"):
        NativeWorker(worker.benchmark, worker.panel, case_file, tmp_path / "invalid", cursor)
    assert not (tmp_path / "invalid").exists()


def test_reset_delegates_skip_reward_registration_and_observation(worker, monkeypatch):
    def refuse_diagnostic_read(robot):
        pytest.fail("RGB reset must not read internal finger positions")

    monkeypatch.setattr(
        worker.test_env.robot_manager, "get_end_effector_real_val", refuse_diagnostic_read
    )
    result = worker.dispatch("reset", {"seed": 0})
    assert worker.test_events == [
        ("reset", 0),
        ("reset", 1),
        ("reward_registration",),
        ("score_registration",),
        ("observe",),
    ]
    assert result["metadata"]["layout_id"] == 1
    assert result["metadata"]["evaluation_case"]["rollout_index"] == 0
    snapshot = active(worker, "teacher_observation")
    assert snapshot["states"].shape == (14,)
    assert "finger_joint_positions_m" not in snapshot
    assert len(worker.test_events) == 5  # fetching cached evidence does not step or render


def test_teacher_observation_projects_only_current_detail_instruction(worker, monkeypatch):
    get_obs = worker.test_env.get_obs
    monkeypatch.setattr(
        worker.test_env,
        "get_obs",
        lambda: {
            **get_obs(),
            "extra_info": {
                "detailed_instruction": "Current official variant.",
                "private_score": 42,
            },
        },
    )
    worker.dispatch("reset", {"seed": 0})
    snapshot = active(worker, "teacher_observation")
    assert snapshot["instruction"] == "build the tower"
    assert snapshot["detailed_instruction"] == "Current official variant."
    assert "extra_info" not in snapshot
    assert "private_score" not in snapshot


@pytest.mark.parametrize("metric_depth", [False, True])
def test_worker_exposes_physical_fingers_only_with_diagnostic_depth(
    worker, monkeypatch, metric_depth
):
    monkeypatch.setattr(
        worker.test_env, "capture_manager", SimpleNamespace(_apollo_projection={}), raising=False
    )
    monkeypatch.setattr(
        "alphaapollo.domains.robotics.runtime.backends.robodojo.depth.depth_frames",
        lambda env, vision: {"fixed_camera": (np.ones((4, 5)) if metric_depth else None, {})},
    )
    worker.dispatch("reset", {"seed": 0})
    snapshot = active(worker, "teacher_observation")
    if metric_depth:
        np.testing.assert_allclose(snapshot["finger_joint_positions_m"], [[0.01, 0.011]] * 2)
    else:
        assert "finger_joint_positions_m" not in snapshot


def test_native_termination_partial_score_and_task_cursor_preserved(worker, tmp_path):
    worker.dispatch("reset", {"seed": 0})
    # Outside Isaac there is no stage to probe: the initial state carries no bodies.
    initial = json.loads((worker.output / "initial_state.json").read_text())["observed_state"]
    assert initial["bodies"] is None and len(initial["states"]) == 14
    reply = active(worker, "chunk_step", actions=[[0] * 14])
    assert reply["steps"][0]["score"] == 0.25
    assert [e[0] for e in worker.test_events][-3:] == ["action", "termination", "observe"]
    outcome = active(worker, "finish_pilot", reason="terminal")
    assert outcome["valid_for_success_rate"] and outcome["score"] == 0.25
    assert outcome["native_score"] == 0.25 and outcome["native_score_raw"] == 25
    second = tmp_path / "second"
    second.mkdir()
    case = worker.panel["cases"][1]
    case_file = second / "case.json"
    case_file.write_text(json.dumps(dict(case=case, identity=case_identity(worker.panel, case))))
    original = worker.benchmark
    worker.dispatch("next_episode", dict(case_file=str(case_file), output=str(second / "worker")))
    result = worker.dispatch("reset", {"seed": 1})
    assert worker.benchmark is original
    assert result["metadata"]["layout_id"] == 2
    assert worker.steps == 0


def test_uncertain_motion_poisoned_and_never_replayed(worker):
    worker.dispatch("reset", {"seed": 0})
    worker.test_env.motion_error = True
    with pytest.raises(RuntimeError, match="physics failed"):
        active(worker, "chunk_step", actions=[[0] * 14])
    with pytest.raises(RuntimeError, match="uncertain"):
        active(worker, "chunk_step", actions=[[0] * 14])
    assert sum(e[0] == "action" for e in worker.test_events) == 1


def test_budget_stop_is_not_a_measured_failure(worker):
    worker.dispatch("reset", {"seed": 0})
    outcome = active(worker, "finish_pilot", reason="decision_budget")
    assert not outcome["complete"] and not outcome["valid_for_success_rate"]


_GRADED = ("native_score", "native_score_raw", "score_tiers_completed", "score_tiers")


def test_stop_before_native_end_records_graded_score_only_on_the_evaluation_side(worker):
    worker.test_env.is_episode_end = lambda: False
    worker.test_env.reward_manager = SimpleNamespace(
        get_score=lambda: [40.0],
        score_completed_count=[2],
        score_meta=[{"mode": "transition", "gradient": [15, 40, 100]}],
    )
    worker.dispatch("reset", {"seed": 0})
    reply = active(worker, "chunk_step", actions=[[0] * 14])
    # The harness scores only native termination; the step reply carries no tier state.
    assert reply["steps"][0]["score"] == 0.0
    trace = (worker.output / "actions.jsonl").read_text()
    assert not any(name in json.dumps(reply) or name in trace for name in _GRADED)
    outcome = active(worker, "finish_pilot", reason="stopped_before_native_terminal")
    assert outcome["status"] == "native_stopped" and outcome["score"] == 0.0
    expected = dict(
        native_score=0.4,
        native_score_raw=40.0,
        score_tiers_completed=2,
        score_tiers=[15.0, 40.0, 100.0],
        native_score_error=None,
    )
    assert {key: outcome[key] for key in expected} == expected
    stored = json.loads((worker.output / "evaluation_outcome.json").read_text())
    assert {key: stored[key] for key in expected} == expected


def test_native_success_scores_one(worker):
    worker.test_env.success = [True]
    worker.dispatch("reset", {"seed": 0})
    active(worker, "chunk_step", actions=[[0] * 14])
    assert active(worker, "finish_pilot", reason="terminal")["native_score"] == 1.0


def test_paired_score_counts_achieved_checks(worker):
    worker.test_env.reward_manager = SimpleNamespace(
        get_score=lambda: [20.0],
        score_completed_count=[0],
        score_achieved=[[20]],
        score_meta=[{"mode": "paired", "gradient": [20, 80]}],
    )
    worker.dispatch("reset", {"seed": 0})
    outcome = active(worker, "finish_pilot", reason="stopped_before_native_terminal")
    assert outcome["native_score"] == 0.2
    assert outcome["score_tiers_completed"] == 1


def test_v1_1_gated_reward_score_and_reported_count_are_respected(worker):
    calls = []

    def gated_get_score(reward_lst=None):
        calls.append(reward_lst)
        # Mirrors RoboDojo v1.1: ungated call returns 100, failed gate drops last tier to 50.
        if reward_lst is None or reward_lst[0] > 0.999:
            return [100.0]
        return [50.0]

    worker.test_env.reward_manager = SimpleNamespace(
        get_score=gated_get_score,
        score_completed_count=[3],
        score_meta=[{"mode": "transition", "gradient": [20, 50, 100], "reported_count": 2}],
    )
    worker.dispatch("reset", {"seed": 0})
    reply = active(worker, "chunk_step", actions=[[0] * 14])
    # Worker enforces reward_lst=[0.0] even if harness._partial_score calls get_score() ungated.
    assert reply["steps"][0]["score"] == 0.5
    outcome = active(worker, "finish_pilot", reason="terminal")
    assert outcome["score"] == 0.5
    assert outcome["native_score"] == 0.5
    assert outcome["native_score_raw"] == 50.0
    assert outcome["score_tiers_completed"] == 2
    assert [0.0] in calls


def test_early_stop_evaluates_final_score_checks_when_present(worker):
    final_checks = []
    worker.test_env.is_episode_end = lambda: False
    worker.test_env.reward_manager = SimpleNamespace(
        final_score_list=[[("check", {})]],
        final_score_meta=[{"mode": "cumulative", "gradient": [30, 100]}],
        final_score_achieved=[[]],
        final_score_completed_count=[0],
        score_meta=[{"mode": None, "gradient": []}],
        score_completed_count=[0],
        get_reward=lambda *, final_check=False, env_idx_list=None: (
            final_checks.append((final_check, env_idx_list)),
            worker.test_env.reward_manager.final_score_completed_count.__setitem__(0, 1),
            [0.0],
        )[-1],
        get_score=lambda reward_lst=None: [
            30.0 if worker.test_env.reward_manager.final_score_completed_count[0] == 1 else 0.0
        ],
    )
    worker.dispatch("reset", {"seed": 0})
    active(worker, "chunk_step", actions=[[0] * 14])
    outcome = active(worker, "finish_pilot", reason="stopped_before_native_terminal")
    assert final_checks == [(True, [0])]
    assert outcome["native_score"] == 0.3
    assert outcome["native_score_raw"] == 30.0
    assert outcome["score_tiers_completed"] == 1
    assert outcome["score_tiers"] == [30.0, 100.0]


def test_invalid_tier_metadata_keeps_the_measured_score(worker):
    worker.test_env.reward_manager = SimpleNamespace(
        get_score=lambda: [25.0],
        score_completed_count=[1],
        score_meta=[{"mode": "transition", "gradient": [float("nan"), 100]}],
    )
    worker.dispatch("reset", {"seed": 0})
    outcome = active(worker, "finish_pilot", reason="stopped_before_native_terminal")
    assert outcome["native_score"] == 0.25 and outcome["native_score_raw"] == 25
    assert outcome["score_tiers"] is None and outcome["native_score_error"]


def test_native_success_keeps_its_score_when_reward_manager_is_unavailable(worker):
    worker.test_env.success = [True]
    worker.dispatch("reset", {"seed": 0})
    active(worker, "chunk_step", actions=[[0] * 14])
    worker.test_env.reward_manager = None
    outcome = active(worker, "finish_pilot", reason="terminal")
    assert outcome["native_score"] == 1.0
    assert outcome["native_score_raw"] is None and outcome["native_score_error"]


def test_failed_score_read_is_missing_not_zero_and_never_fails_the_episode(worker):
    def broken():
        raise RuntimeError("reward manager unavailable")

    worker.test_env.reward_manager = SimpleNamespace(get_score=broken)
    worker.dispatch("reset", {"seed": 0})
    outcome = active(worker, "finish_pilot", reason="stopped_before_native_terminal")
    assert not worker.poisoned and outcome["status"] == "native_stopped"
    assert all(outcome[name] is None for name in _GRADED)
    assert outcome["native_score_error"] == "RuntimeError: reward manager unavailable"


def test_wrong_step_rejected_before_motion(worker):
    worker.dispatch("reset", {"seed": 0})
    with pytest.raises(ValueError, match="identity"):
        worker.dispatch(
            "chunk_step", dict(episode_id=worker.episode_id, step_id=7, actions=[[0] * 14])
        )
    assert not any(e[0] == "action" for e in worker.test_events)


def extended_worker(worker, tmp_path, extra):
    from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import PROTOCOL

    panel = {**worker.panel, "panel_id": PROTOCOL}
    case = panel["cases"][0]
    directory = tmp_path / "extended"
    directory.mkdir()
    path = directory / "case.json"
    path.write_text(
        json.dumps(
            dict(
                case=case,
                identity=case_identity(panel, case),
                extra_episode_steps=extra,
            )
        )
    )
    return NativeWorker(worker.benchmark, panel, path, directory / "worker")


def test_explicit_budget_reaches_native_terminator_and_keeps_full_failure_evidence(
    worker, tmp_path
):
    value = extended_worker(worker, tmp_path, 1000)
    worker.test_env.is_episode_end = lambda: (
        sum(e[0] == "action" for e in worker.test_events) >= worker.test_env.step_lim
    )
    value.dispatch("reset", {"seed": 0})
    assert worker.test_env.step_lim == value.metadata["max_episode_steps"] == 2050
    for _ in range(1051):
        reply = active(value, "chunk_step", actions=[[0] * 14])
    assert not reply["steps"][0]["terminated"] and not reply["steps"][0]["truncated"]
    for _ in range(999):
        reply = active(value, "chunk_step", actions=[[0] * 14])
    assert reply["steps"][0]["truncated"]
    result = active(value, "finish_pilot", reason="policy_horizon_exhausted")
    assert result["complete"] and result["valid_for_success_rate"]
    assert result["native_success"] is False
    assert result["native_control_steps"] == result["native_step_limit"] == 2050


@pytest.mark.parametrize("extra", [-1, True, "1000", 1.5])
def test_bad_extension_cannot_create_worker_output_or_reset(worker, tmp_path, extra):
    with pytest.raises(ValueError, match="extra_episode_steps"):
        extended_worker(worker, tmp_path, extra)
    assert not (tmp_path / "extended/worker").exists()
    assert worker.test_events == []


def test_extension_does_not_admit_a_changed_native_task_limit(worker, tmp_path):
    value = extended_worker(worker, tmp_path, 1000)
    worker.test_env.step_lim = 1051
    with pytest.raises(ValueError, match="Native horizon"):
        value.dispatch("reset", {"seed": 0})


def test_reused_worker_can_restore_native_budget_after_an_explicit_extension(worker, tmp_path):
    value = extended_worker(worker, tmp_path, 1000)
    value.dispatch("reset", {"seed": 0})
    active(value, "chunk_step", actions=[[0] * 14])
    active(value, "finish_pilot", reason="terminal")
    directory = tmp_path / "next"
    directory.mkdir()
    case = value.panel["cases"][1]
    path = directory / "case.json"
    path.write_text(json.dumps(dict(case=case, identity=case_identity(value.panel, case))))
    value.dispatch("next_episode", dict(case_file=str(path), output=str(directory / "worker")))
    value.dispatch("reset", {"seed": 1})
    assert worker.test_env.step_lim == value.metadata["max_episode_steps"] == 1050
    assert "extra_episode_steps" not in value.metadata


def test_depth_audit_keeps_the_measured_frame_on_the_evaluator_side_only(worker):
    worker.dispatch("reset", {"seed": 0})
    depth = np.full((24, 32), 0.8, dtype=np.float32)
    depth[8:12, 10:16] = 0.75
    calibration = dict(
        width=32,
        height=24,
        intrinsics=[[30.0, 0, 15.5], [0, 30.0, 11.5], [0, 0, 1]],
        extrinsics=[[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.8], [0, 0, 0, 1]],
    )
    worker.depth_frames = {"fixed_camera": (depth, calibration)}
    worker.observation["cam_high"] = np.zeros((24, 32, 3), dtype=np.uint8)
    plain = active(worker, "surface_objects", camera="fixed_camera")
    assert not (worker.output / "depth-audit").exists()
    worker.depth_audit = True
    audited = active(worker, "surface_objects", camera="fixed_camera")
    assert audited == plain  # the reply is unchanged
    (saved,) = (worker.output / "depth-audit").iterdir()
    frame = np.load(saved)
    np.testing.assert_array_equal(frame["depth"], depth)
    assert frame["rgb"].shape == (24, 32, 3) and frame["eef_positions"].shape == (2, 3)


def test_monocular_worker_measures_surfaces_on_estimated_depth(worker):
    worker.dispatch("reset", {"seed": 0})
    calibration = dict(
        width=32,
        height=24,
        intrinsics=[[30.0, 0, 15.5], [0, 30.0, 11.5], [0, 0, 1]],
        extrinsics=[[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.8], [0, 0, 0, 1]],
    )
    estimated = np.full((24, 32), 0.8)
    estimated[8:16, 10:20] = 0.75
    calls = []

    class Estimator:
        def depth(self, key, rgb, calibration, eef_positions):
            calls.append((key, rgb.shape, np.shape(eef_positions)))
            return estimated

    worker.depth_frames = {"fixed_camera": (None, calibration)}  # calibration-only capture
    worker.observation["cam_high"] = np.zeros((24, 32, 3), dtype=np.uint8)
    assert "error" in active(worker, "surface_objects", camera="fixed_camera")
    worker.monocular = Estimator()
    reply = active(worker, "surface_objects", camera="fixed_camera")
    (region,) = reply["regions"]
    assert abs(region["height_m"] - 0.05) < 0.005
    assert calls == [(("fixed_camera", worker.steps), (24, 32, 3), (2, 3))]
