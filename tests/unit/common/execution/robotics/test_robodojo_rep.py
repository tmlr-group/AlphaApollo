"""The representative-subset profile reaches any official case by its rollout slot."""

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from alphadiana.data_preprocess.robotics import prepare_robodojo
from alphadiana.data_preprocess.robotics.protocols import robodojo_official as official
from alphadiana.data_preprocess.robotics.protocols import robodojo_panel as panels

from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan, load_configured_robotics
from alphaapollo.workflows.setup.robotics import robodojo
from alphaapollo.workflows.setup.robotics.config import parse_robot_evaluation_profile

ROOT = Path(__file__).resolve().parents[5]
RUNS = ROOT / "examples/robotics/configs/runs"
PROFILE = ROOT / "alphaapollo/configs/domains/robotics/profiles/robodojo/rep_v1.yaml"
OFFICIAL_LOOP_PROFILE = (
    ROOT / "alphaapollo/configs/domains/robotics/profiles/robodojo/rep_officialloop_v1.yaml"
)
GROUP = 1
WORKER_COMMAND = "environment.options.backend.options.worker_command="


@pytest.fixture
def official_env(tmp_path, monkeypatch):
    """A prepared official dataset for layout group 1 over a stand-in native checkout."""
    native = tmp_path / "native"
    monkeypatch.setattr(panels, "git_output", lambda *a: panels.ROBODOJO_REVISION)
    layouts = native / f"Assets/Eval_Layout/RoboDojo/arx_x5/{GROUP}"
    modules = native / "task/RoboDojo/tasks"
    layouts.mkdir(parents=True)
    modules.mkdir(parents=True)
    for case in official.case_specs(GROUP):
        name = case["runtime_task"]
        for layout in (case["layout_id"], case["layout_id"] + 1):
            (layouts / f"{name}_{layout}.json").write_text("{}")
        horizon = official.TASK_HORIZONS[case["task"]]
        (modules / f"{name}.py").write_text(
            f"class Task:\n def reset(self):\n  self.step_lim = {horizon}\n"
        )
    # Three tasks carry support trajectories that the panel records beside each layout.
    traj = native / "Assets/Traj/RoboDojo"
    support = [traj / "make_kong" / f"{i}.pkl" for i in range(4)]
    support += [traj / "play_tic_tac_toe" / f"{i}_{j}.pkl" for i in range(4) for j in range(9)]
    support += [traj / "imitate_sorting_sequence" / str(GROUP) / f"{i}.pkl" for i in range(51)]
    for path in support:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    build = prepare_robodojo.prepare(
        native_checkout=native,
        eval_seed=GROUP,
        output_root=tmp_path / "prepared",
        dataset_name="prepared",
        official_full=True,
    )
    (tmp_path / "pi-audit").mkdir(mode=0o700)
    for name, value in {
        "ALPHAAPOLLO_ROBODOJO_DATASET": build.root,
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": tmp_path / "artifacts",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": tmp_path / "run",
        "APOLLO_ROBODOJO_CHECKOUT": native,
        "APOLLO_ROBODOJO_WORKER_LAUNCHER": tmp_path / "worker.sh",
        "APOLLO_ROBODOJO_POLICY_LAUNCHER": tmp_path / "policy.sh",
        "APOLLO_ROBODOJO_CHECKPOINT": tmp_path / "checkpoint",
        "APOLLO_ROBODOJO_CHECKPOINT_SHA256": "0" * 64,
        "ALPHAAPOLLO_AGENT_BASE_URL": "http://127.0.0.1:9/v1",
        "ALPHAAPOLLO_AGENT_MODEL": "constructed",
        "ALPHAAPOLLO_PI_AUDIT_DIR": tmp_path / "pi-audit",
    }.items():
        monkeypatch.setenv(name, str(value))
    return tmp_path


def _recipe(tmp_path, base, task, slots):
    """A run recipe that swaps only the evaluation profile and the coverage of ``base``."""
    recipe = tmp_path / f"rep_{base}.yaml"
    recipe.write_text(
        yaml.safe_dump(
            {
                "hydra": {"searchpath": [f"file://{RUNS}"]},
                "defaults": [
                    base,
                    {"override /domains/robotics/profiles@evaluation_profile": "robodojo/rep_v1"},
                    "_self_",
                ],
                "execution": {"coverage": {"tasks": [task], "rollouts": list(slots)}},
            },
            sort_keys=False,
        )
    )
    return recipe


def _plan(config):
    return build_robotics_episode_plan(
        config, load_prepared_inputs(config), driver_identity="constructed"
    )


def _profile(**changes):
    return {**yaml.safe_load(PROFILE.read_text()), **changes}


def test_rep_profile_pins_fifty_slots_fast_decoding_and_the_longest_horizon():
    profile = parse_robot_evaluation_profile(_profile())
    assert profile.profile_id == "robodojo_rep_v1"
    assert profile.simulator_seed == 1
    assert profile.rollouts_per_task == 50
    assert (profile.prediction_horizon, profile.replan_steps) == (50, 10)
    assert profile.suite("robodojo").policy_horizon == max(official.TASK_HORIZONS.values())


@pytest.mark.parametrize("recipe", ["robodojo_fast10_agentic", "robodojo_pi05_direct"])
@pytest.mark.parametrize(
    "task,slot,layout,case_id,runtime_task",
    [
        ("stack_bowls", 22, 22, "stack_bowls__standard__g1__l22", "stack_bowls"),
        ("stack_bowls", 41, 16, "stack_bowls__random__g1__l16", "stack_bowls_random"),
        ("fasten_screws", 22, 22, "fasten_screws__standard__g1__l22", "fasten_screws"),
        ("classify_objects", 41, 41, "classify_objects__standard__g1__l41", "classify_objects"),
    ],
)
def test_rep_profile_plans_one_fresh_episode_at_any_official_slot(
    official_env, recipe, task, slot, layout, case_id, runtime_task
):
    uid = f"robodojo:{official.TASK_NAMES.index(task)}:{task}"
    path = _recipe(official_env, recipe, uid, [slot])
    command = load_configured_robotics(path).environment.options["backend"]["options"][
        "worker_command"
    ]
    config = load_configured_robotics(
        path,
        # A fresh worker starts its layout stream at the case's layout, not at its slot.
        overrides=[WORKER_COMMAND + json.dumps([*command, "--resume-layout-cursor", str(layout)])],
    )
    robodojo.validate_config(config)
    (episode,) = _plan(config)
    case = episode.task.backend_metadata["case"]
    assert episode.profile_id == "robodojo_rep_v1"
    assert (episode.rollout_index, episode.initial_state_index) == (slot, layout)
    assert (case["case_id"], case["runtime_task"]) == (case_id, runtime_task)
    assert episode.reset_seed == case["eval_seed"] == GROUP
    assert (episode.prediction_horizon, episode.replan_steps) == (50, 10)
    # The native limit of the task, not the 1100-step ceiling of the Fast profiles.
    assert episode.policy_horizon == official.TASK_HORIZONS[task]


def test_rep_profile_keeps_the_agent_recipe_clock(official_env):
    path = _recipe(official_env, "robodojo_fast10_agentic", "robodojo:0:stack_bowls", [0])
    config = load_configured_robotics(path)
    robodojo.validate_config(config)
    (episode,) = _plan(config)
    assert episode.episode_timeout_s == 6000


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"simulator_seed": 0}, "layout group 1"),
        ({"replan_steps": 50}, "ten-step replanning"),
        ({"episode_timeout_s": 10800}, "6000 s"),
        ({"rollouts_per_task": 20}, "fifty rollout slots"),
        # Fifty slots stay tied to this profile: another custom id still gets six.
        ({"profile_id": "robodojo_rep_custom"}, "six panel cases"),
    ],
)
def test_rep_profile_rejects_other_decoding_clock_and_slot_counts(changes, message):
    with pytest.raises(ConfigError, match=message):
        parse_robot_evaluation_profile(_profile(**changes))


def test_rep_officialloop_profile_pins_fifty_step_direct_control(tmp_path, monkeypatch):
    profile = parse_robot_evaluation_profile(yaml.safe_load(OFFICIAL_LOOP_PROFILE.read_text()))
    assert profile.profile_id == "robodojo_rep_officialloop_v1"
    assert (profile.simulator_seed, profile.rollouts_per_task) == (1, 50)
    assert (profile.prediction_horizon, profile.replan_steps) == (50, 50)
    assert profile.suite("robodojo").policy_horizon == max(official.TASK_HORIZONS.values())
    with pytest.raises(ConfigError, match="official-loop"):
        parse_robot_evaluation_profile(
            {**yaml.safe_load(OFFICIAL_LOOP_PROFILE.read_text()), "replan_steps": 10}
        )
    # Agent recipes must be rejected on the official-loop Direct VLA control profile.
    for name, value in {
        "ALPHAAPOLLO_ROBODOJO_DATASET": tmp_path / "prepared",
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": tmp_path / "artifacts",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": tmp_path / "run",
        "APOLLO_ROBODOJO_CHECKOUT": tmp_path / "native",
        "APOLLO_ROBODOJO_WORKER_LAUNCHER": tmp_path / "worker.sh",
        "APOLLO_ROBODOJO_POLICY_LAUNCHER": tmp_path / "policy.sh",
        "APOLLO_ROBODOJO_CHECKPOINT": tmp_path / "checkpoint",
        "APOLLO_ROBODOJO_CHECKPOINT_SHA256": "0" * 64,
        "ALPHAAPOLLO_AGENT_BASE_URL": "http://127.0.0.1:9/v1",
        "ALPHAAPOLLO_AGENT_MODEL": "constructed",
        "ALPHAAPOLLO_PI_AUDIT_DIR": tmp_path / "pi-audit",
    }.items():
        monkeypatch.setenv(name, str(value))
    cell = {
        "task": "stack_bowls",
        "task_uid": "robodojo:0:stack_bowls",
        "layout": "22",
        "rollout_index": "22",
    }
    agent_cfg = tmp_path / "agent_officialloop.yaml"
    agent_cfg.write_text(
        _launcher().cell_config(
            RUNS / "robodojo_fast10_agentic.yaml",
            cell,
            19300,
            "rep-test",
            profile="robodojo/rep_officialloop_v1",
        )
    )
    with pytest.raises(ConfigError, match="Direct VLA check only"):
        robodojo.validate_config(load_configured_robotics(agent_cfg))


def _launcher():
    """The per-cell launcher of the representative subset, loaded from its example directory."""
    path = ROOT / "examples/robotics/robodojo_rep/run_cells.py"
    spec = importlib.util.spec_from_file_location("robodojo_rep_run_cells", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "task,slot,layout,case_id,cursor",
    [
        ("stack_bowls", 41, 16, "stack_bowls__random__g1__l16", ["--resume-layout-cursor", "16"]),
        # The first layout of a variant starts the worker's layout stream: no cursor.
        ("fold_clothes", 25, 0, "fold_clothes__random__g1__l0", []),
    ],
)
def test_run_cells_config_plans_exactly_its_cell(official_env, task, slot, layout, case_id, cursor):
    uid = f"robodojo:{official.TASK_NAMES.index(task)}:{task}"
    cell = {"task": task, "task_uid": uid, "layout": str(layout), "rollout_index": str(slot)}
    path = official_env / "cell.yaml"
    path.write_text(
        _launcher().cell_config(RUNS / "robodojo_pi05_direct.yaml", cell, 19300, "rep-test")
    )
    config = load_configured_robotics(path)
    robodojo.validate_config(config)
    options = config.environment.options["backend"]["options"]
    assert list(options["worker_command"]) == [str(official_env / "worker.sh"), *cursor]
    assert (options["port"], options["require_exact_layout"]) == (19300, True)
    (episode,) = _plan(config)
    assert episode.profile_id == "robodojo_rep_v1"
    assert (episode.rollout_index, episode.initial_state_index) == (slot, layout)
    assert episode.task.backend_metadata["case"]["case_id"] == case_id


def test_run_cells_passes_everything_after_the_double_dash_to_the_workflow(tmp_path, monkeypatch):
    launcher = _launcher()
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher, "gpu_identity", dict)
    cells = tmp_path / "cells.csv"
    cells.write_text(
        "task,task_uid,layout,rollout_index\ndeposit_coin,robodojo:31:deposit_coin,25,25\n"
    )
    argv = ["robodojo_pi05_direct", str(tmp_path / "runs"), "--cells", str(cells)]
    passthrough = ["--set", "deployment.options.port=18870"]
    assert launcher.main([*argv, "--worker-port", "19280", "--", *passthrough]) == 0
    (command,) = calls
    assert command[-2:] == passthrough and "--config" in command
    run_dir = tmp_path / "runs" / "robodojo_pi05_direct" / "deposit_coin-s25-p1"
    assert "port: 19280" in (run_dir / "config.yaml").read_text()
    assert json.loads((run_dir / "exit.json").read_text())["exit_code"] == 0


def _cells_module():
    path = ROOT / "examples" / "robotics" / "robodojo_rep" / "make_cells.py"
    spec = importlib.util.spec_from_file_location("robodojo_rep_make_cells", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_cells_are_the_four_per_task_design_of_the_draw():
    cells_module = _cells_module()
    cells_module.self_check()
    expected = cells_module.select(cells_module.draw(), 4, include_open=False)
    path = ROOT / "examples" / "robotics" / "robodojo_rep" / "cells-136.csv"
    with path.open(newline="") as handle:
        frozen = list(csv.DictReader(handle))
    assert [{key: str(value) for key, value in cell.items()} for cell in expected] == frozen
    assert len(frozen) == 136
    by_dimension = {}
    for cell in frozen:
        by_dimension[cell["dimension"]] = by_dimension.get(cell["dimension"], 0) + 1
        case = official.case_spec(int(cell["task_index"]), int(cell["rollout_index"]), 1)
        assert (cell["case_id"], cell["variant"]) == (case["case_id"], case["variant"])
        assert int(cell["rollout_index"]) >= 20
    assert by_dimension == {"generalization": 48, "precision": 32, "long_horizon": 32, "memory": 24}
    weights = {cell["task"]: float(cell["task_weight"]) for cell in frozen}
    assert abs(sum(weights.values()) - 1.0) < 1e-4


def test_frozen_default_cells_are_the_two_per_task_half_of_the_136():
    cells_module = _cells_module()
    expected = cells_module.select(cells_module.draw(), 2, include_open=False)
    folder = ROOT / "examples" / "robotics" / "robodojo_rep"
    with (folder / "cells-68.csv").open(newline="") as handle:
        small = list(csv.DictReader(handle))
    with (folder / "cells-136.csv").open(newline="") as handle:
        large = list(csv.DictReader(handle))
    assert [{key: str(value) for key, value in cell.items()} for cell in expected] == small
    assert len(small) == 68 and len({cell["task"] for cell in small}) == 34
    assert small == [cell for cell in large if int(cell["tier"]) <= 2]


def test_run_cells_defaults_to_the_68_cells(tmp_path):
    assert _launcher().main(["robodojo_pi05_direct", str(tmp_path), "--dry-run"]) == 0
    assert len(list((tmp_path / "robodojo_pi05_direct").glob("*/config.yaml"))) == 68


def test_run_cells_external_recipe_keeps_apollo_runs_on_searchpath(tmp_path, monkeypatch):
    """External baselines (such as Diana's general baselines) inherit AlphaApollo run recipes."""
    external_dir = tmp_path / "external_baselines"
    external_dir.mkdir()
    external_recipe = external_dir / "robodojo_general_pi_coding_gpt.yaml"
    external_recipe.write_text(
        "defaults:\n  - robodojo_default_toolset_gpt\n  - _self_\n"
        "driver:\n  options:\n    toolset: robodojo_general\n"
    )
    for name, value in {
        "ALPHAAPOLLO_ROBODOJO_DATASET": tmp_path / "prepared",
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": tmp_path / "artifacts",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": tmp_path / "run",
        "APOLLO_ROBODOJO_CHECKOUT": tmp_path / "native",
        "APOLLO_ROBODOJO_WORKER_LAUNCHER": tmp_path / "worker.sh",
        "ALPHAAPOLLO_WORKSPACE_NODE": "/usr/bin/node",
        "ALPHAAPOLLO_WORKSPACE_PI_PACKAGE": "/opt/pi",
    }.items():
        monkeypatch.setenv(name, str(value))
    cell = {
        "task": "deposit_coin",
        "task_uid": "robodojo:31:deposit_coin",
        "layout": "22",
        "rollout_index": "22",
    }
    cfg_path = tmp_path / "cell.yaml"
    cfg_path.write_text(_launcher().cell_config(external_recipe, cell, 19300, "rep-ext"))
    loaded = load_configured_robotics(cfg_path)
    assert loaded.evaluation_profile.profile_id == "robodojo_rep_v1"
    assert loaded.driver.options["toolset"] == "robodojo_general"


def test_run_cells_resumes_interrupted_cell_and_collect_records_stopped(tmp_path, monkeypatch):
    launcher = _launcher()
    collect_path = ROOT / "examples/robotics/robodojo_rep/collect.py"
    spec = importlib.util.spec_from_file_location("robodojo_rep_collect", collect_path)
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)

    cells = tmp_path / "cells.csv"
    cells.write_text(
        "task,task_uid,layout,rollout_index\n"
        "deposit_coin,robodojo:31:deposit_coin,22,22\n"
        "insert_key,robodojo:32:insert_key,41,41\n"
    )
    # First run: cell 0 finishes, cell 1 is interrupted by SIGTERM (exit 143) with stale output.
    codes = iter([0, 143, 0])
    seen_runs = []

    def fake_run(command, env, **kwargs):
        out_dir = Path(env["ALPHAAPOLLO_ROBOTICS_RUN_DIR"])
        seen_runs.append(out_dir.parent.name)
        code = next(codes)
        if code == 143:
            stale = out_dir / "episodes" / "0000-stale"
            stale.mkdir(parents=True, exist_ok=True)
            (stale / "result.json").write_text(json.dumps({"correct": True}))
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    monkeypatch.setattr(launcher, "gpu_identity", dict)
    argv = ["robodojo_pi05_direct", str(tmp_path / "runs"), "--cells", str(cells)]
    assert launcher.main(argv) == 143
    stopped_meta = tmp_path / "runs" / "robodojo_pi05_direct" / "insert_key-s41-p1" / "meta.json"
    row = collector.row_for(str(stopped_meta))
    assert row["stopped"] == "signal"
    assert "stopped" in collector.FIELDS

    # Resume: cell 0 is skipped, cell 1 cleans stale partial output and re-runs cleanly.
    assert launcher.main(argv) == 0
    assert seen_runs == ["deposit_coin-s22-p1", "insert_key-s41-p1", "insert_key-s41-p1"]
    resumed_dir = stopped_meta.parent
    assert not (resumed_dir / "out" / "episodes" / "0000-stale").exists()
    assert json.loads((resumed_dir / "exit.json").read_text()).get("stopped") is None


def test_run_cells_gpu_identity_uses_cuda_visible_devices_fallback(monkeypatch):
    launcher = _launcher()
    queries = []

    def fake_run(query, **kwargs):
        queries.append(query)
        return SimpleNamespace(stdout="NVIDIA GeForce RTX 3090, 570.207\n")

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    monkeypatch.delenv("ROBODOJO_GPU", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    info = launcher.gpu_identity()
    assert info == {"gpu": "1", "gpu_name": "NVIDIA GeForce RTX 3090", "driver": "570.207"}
    assert queries[-1][-2:] == ["-i", "1"]

    monkeypatch.setenv("ROBODOJO_GPU", "3")
    info2 = launcher.gpu_identity()
    assert info2["gpu"] == "3"
    assert queries[-1][-2:] == ["-i", "3"]


def test_run_cells_rejects_invalid_shard_spec(tmp_path):
    with pytest.raises(SystemExit):
        _launcher().main(["robodojo_pi05_direct", str(tmp_path), "--shard", "2/2", "--dry-run"])


def test_subset_stats_self_check():
    folder = ROOT / "docs/domains/robotics/evaluation/representative-subset"
    spec = importlib.util.spec_from_file_location(
        "robodojo_rep_subset_stats", folder / "subset_stats.py"
    )
    stats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stats)
    assert stats.self_check()


def test_evidence_manifest_is_the_whole_draw():
    """The study's cell list (tiers 1-10, Open included) is the draw that cells.csv comes from."""
    cells_module = _cells_module()
    path = ROOT / "docs/domains/robotics/evaluation/representative-subset/manifests"
    path = path / "cells-tier10.csv"
    with path.open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    expected = [{key: str(value) for key, value in cell.items()} for cell in cells_module.draw()]
    assert manifest == expected


def test_task_subset_draws_tasks_with_the_seed_of_the_cells():
    """The smaller subset of tasks orders each dimension's tasks by make_cells.py's keyed hash."""
    cells_module = _cells_module()
    folder = ROOT / "docs/domains/robotics/evaluation/representative-subset"
    spec = importlib.util.spec_from_file_location(
        "robodojo_rep_task_subset", folder / "task_subset.py"
    )
    task_subset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task_subset)
    assert task_subset.SEED == cells_module.SEED
    manifest = [{key: str(value) for key, value in cell.items()} for cell in cells_module.draw()]
    for dim in task_subset.SCORED:
        expected = sorted(
            cells_module.DIMENSIONS[dim],
            key=lambda task, dim=dim: cells_module.rank("task-order", dim, task),
        )
        assert task_subset.task_order(manifest, dim) == expected
    assert task_subset.self_check()
