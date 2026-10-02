"""Worker launcher seam with constructed native services; no Isaac simulation."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("vla_eval")
from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.robodojo import worker
from tests.common.execution.robotics.test_robodojo_protocol import Native


def test_worker_routes_native_motion_through_harness_and_restores_launcher(monkeypatch, tmp_path):
    configure_capture = Mock()
    monkeypatch.setattr(worker, "_reuse_capture_on_soft_reset", configure_capture)
    modules = {}
    for name in (
        "hybrid_rollout",
        "hybrid_rollout.robodojo",
        "hybrid_rollout.robodojo.robodojo_server",
    ):
        modules[name] = ModuleType(name)
        modules[name].__path__ = []
        monkeypatch.setitem(sys.modules, name, modules[name])
    package = modules["hybrid_rollout.robodojo.robodojo_server"]
    server = ModuleType(package.__name__ + ".server")
    server.__file__ = str(tmp_path / "hybrid_rollout/robodojo/robodojo_server/server.py")
    session_module = ModuleType(package.__name__ + ".session")
    monkeypatch.setattr(package, "server", server, raising=False)
    monkeypatch.setattr(package, "session", session_module, raising=False)

    class Session:
        def __init__(self, env, output, task, evaluation_identity=None):
            self.env = env
            self.metadata = {}
            self.identity = evaluation_identity
            self.evaluation_identity = evaluation_identity
            self.output = Path(output)
            self.output.mkdir(parents=True, exist_ok=True)
            self.finished = False
            self.poisoned = False

    session_module.RoboDojoSession = Session
    monkeypatch.setattr(
        worker,
        "git_output",
        lambda root, *args: worker.GPT_AS_POLICY_REVISION if args[0] == "rev-parse" else "",
    )
    native = Native()
    identity = {"eval_seed": 0, "layout_id": 1, "case_id": "next"}
    case = {"runtime_task": "build_tower", "eval_seed": 0, "layout_id": 1}
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"cases": [case]}))
    monkeypatch.setattr(sys, "argv", ["worker", "--eval-manifest", str(panel)])
    evaluation = ModuleType("hybrid_rollout.robodojo.evaluation")
    evaluation.read_panel = lambda path: json.loads(path.read_text())
    evaluation.case_identity = lambda panel, selected: identity
    evaluation.verify_assets = Mock()
    monkeypatch.setitem(sys.modules, evaluation.__name__, evaluation)
    configs = ModuleType("env.global_configs")
    configs.ROOT_DIR = tmp_path
    monkeypatch.setitem(sys.modules, configs.__name__, configs)
    layout = tmp_path / "layout.json"
    layout.write_text("{}")
    case["layout"] = {"path": "layout.json"}
    panel.write_text(json.dumps({"cases": [case]}))

    def serve():
        first = tmp_path / "run/first/worker"
        value = session_module.RoboDojoSession(
            native, first, "build_tower", {"eval_seed": 0, "layout_id": 0}
        )
        assert value.metadata["harness_revision"] == harness.REVISION
        assert value.metadata["capture_lifecycle"] == "task"
        configure_capture.assert_called_once_with(native)
        assert value.identity == {"eval_seed": 0, "layout_id": 0}
        value.env.reset(seed=[3])
        value.env.take_action(
            {
                "left_arm_joint_state": [0] * 6,
                "left_ee_joint_state": [0],
                "right_arm_joint_state": [0] * 6,
                "right_ee_joint_state": [1],
            }
        )
        assert native.resets == [[3]]
        assert len(native.actions) == 1
        second = tmp_path / "run/second"
        second.mkdir()
        selected = second / "case.json"
        selected.write_text(json.dumps({"case": case, "identity": identity}))
        args = {"case_file": str(selected), "output": str(second / "worker")}
        with pytest.raises(RuntimeError, match="must finish"):
            value.dispatch("next_episode", args)
        value.finished = True
        (first / "resolved_config.json").write_text('{"kept": true}')
        bad = {**args, "output": str(first)}
        with pytest.raises(ValueError, match="fresh sibling"):
            value.dispatch("next_episode", bad)
        altered = {**case, "layout_id": 0}
        selected.write_text(json.dumps({"case": altered, "identity": identity}))
        with pytest.raises(ValueError, match="same frozen task"):
            value.dispatch("next_episode", args)
        selected.write_text(json.dumps({"case": case, "identity": identity}))
        reply = value.dispatch("next_episode", args)
        assert reply == {"ready": True, "case_id": "next"}
        assert value._native_env is native
        assert value.identity == identity
        assert not value.finished and not value.poisoned
        assert (first / "resolved_config.json").read_text() == '{"kept": true}'
        assert (second / "worker/scene_layout.json").read_text() == "{}"
        value.env.reset(seed=[1])
        assert native.resets == [[3], [1]]
        evaluation.verify_assets.assert_called_once()
        raise RuntimeError("server stopped")

    server.main = serve
    with pytest.raises(RuntimeError, match="server stopped"):
        worker.main()
    assert session_module.RoboDojoSession is Session


@pytest.mark.parametrize("invalid", [None, "path", "missing_prim", "views", "products"])
def test_capture_soft_reset_reuses_views_and_rejects_changed_resources(monkeypatch, invalid):
    prims = ModuleType("isaacsim.core.utils.prims")
    prims.is_prim_path_valid = lambda path: invalid != "missing_prim"
    monkeypatch.setitem(sys.modules, prims.__name__, prims)
    cameras = [[SimpleNamespace(prim_path=f"/camera_{i}") for i in range(3)]]
    capture = SimpleNamespace(
        camera_manager=SimpleNamespace(cameras=cameras),
        camera_prim_paths=[],
        tiled_cameras=[],
        tiled_render_products=[],
        num_cams=3,
    )

    def initialize():
        capture.camera_prim_paths = [[c.prim_path for c in row] for row in cameras]
        capture.tiled_cameras = [object() for _ in range(3)]
        capture.tiled_render_products = [object() for _ in range(3)]

    capture.init_cameras = Mock(side_effect=initialize)
    env = SimpleNamespace(capture_manager=capture)
    worker._reuse_capture_on_soft_reset(env)
    capture.reset()
    original_views = tuple(capture.tiled_cameras)
    if invalid == "path":
        cameras[0][0].prim_path = "/different_camera"
    elif invalid == "views":
        capture.tiled_cameras.append(object())
    elif invalid == "products":
        capture.tiled_render_products.append(object())
    if invalid:
        with pytest.raises(RuntimeError, match="camera render resources"):
            capture.reset()
    else:
        for _ in range(15):
            worker._reuse_capture_on_soft_reset(env)
            capture.reset()
        assert tuple(capture.tiled_cameras) == original_views
    capture.init_cameras.assert_called_once_with()


@pytest.mark.parametrize("already_enabled", [False, True])
def test_conveyor_task_loads_required_extension(monkeypatch, already_enabled):
    extension = ModuleType("isaacsim.core.utils.extensions")
    extension.get_extension_id = Mock(
        side_effect=["conveyor-1.0.23"] if already_enabled else [None, "conveyor-1.0.23"]
    )
    extension.enable_extension = Mock(return_value=True)
    monkeypatch.setitem(sys.modules, extension.__name__, extension)
    worker._enable_task_extensions("match_and_pick_from_conveyor")
    assert extension.enable_extension.call_count == (0 if already_enabled else 1)


@pytest.mark.parametrize("enable_result", [False, True])
def test_conveyor_task_refuses_missing_extension(monkeypatch, enable_result):
    extension = ModuleType("isaacsim.core.utils.extensions")
    extension.get_extension_id = Mock(return_value=None)
    extension.enable_extension = Mock(return_value=enable_result)
    monkeypatch.setitem(sys.modules, extension.__name__, extension)
    with pytest.raises(RuntimeError, match="isaacsim.asset.gen.conveyor"):
        worker._enable_task_extensions("pick_from_conveyor_by_image")


@pytest.mark.parametrize("failure", ["unstable", "exhausted", "infrastructure"])
def test_memory_reset_skips_only_unstable_and_preserves_layout_evidence(
    monkeypatch, tmp_path, failure
):
    from alphaapollo.common.execution.robotics.backends.robodojo import memory_panel

    for name in (
        "hybrid_rollout",
        "hybrid_rollout.robodojo",
        "hybrid_rollout.robodojo.robodojo_server",
    ):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    package = sys.modules["hybrid_rollout.robodojo.robodojo_server"]
    server = ModuleType(package.__name__ + ".server")
    server.__file__ = str(tmp_path / "hybrid_rollout/robodojo/robodojo_server/server.py")
    session_module = ModuleType(package.__name__ + ".session")
    package.server, package.session = server, session_module
    evaluation = ModuleType("hybrid_rollout.robodojo.evaluation")
    monkeypatch.setitem(sys.modules, evaluation.__name__, evaluation)
    sys.modules["hybrid_rollout.robodojo"].evaluation = evaluation
    io = ModuleType("hybrid_rollout.robodojo.io")
    io.write_json = lambda path, value: Path(path).write_text(json.dumps(value))
    monkeypatch.setitem(sys.modules, io.__name__, io)
    configs = ModuleType("env.global_configs")
    configs.ROOT_DIR = tmp_path
    monkeypatch.setitem(sys.modules, configs.__name__, configs)
    monkeypatch.setattr(
        worker,
        "git_output",
        lambda root, *args: worker.GPT_AS_POLICY_REVISION if args[0] == "rev-parse" else "",
    )
    monkeypatch.setattr(worker, "_reuse_capture_on_soft_reset", Mock())
    monkeypatch.setattr(memory_panel, "verify_candidates", Mock())
    candidates = []
    for index in range(3):
        path = tmp_path / f"layout{index}.json"
        path.write_text(str(index))
        candidates.append(
            dict(
                layout_id=index,
                layout=dict(path=path.name, sha256=str(index) * 64),
                native_support_trajectories=[],
            )
        )
    panel = dict(panel_id=memory_panel.PROTOCOL, layout_candidates={"swap_T": candidates})
    manifest = tmp_path / "panel.json"
    manifest.write_text(json.dumps(panel))
    monkeypatch.setattr(sys, "argv", ["worker", "--eval-manifest", str(manifest)])
    evaluation.read_panel = lambda path: json.loads(path.read_text())
    evaluation.verify_assets = Mock()

    class UnStableError(Exception):
        pass

    native = Native()

    def reset_native(*, seed):
        native.resets.append(seed)
        if failure == "infrastructure":
            raise OSError("renderer disconnected")
        if seed[0] == 0 or failure == "exhausted":
            raise UnStableError("bad scene")

    native.reset = reset_native

    class Session:
        def __init__(self, env, output, task, evaluation_identity=None):
            self.env, self.output = env, Path(output)
            self.output.mkdir(parents=True, exist_ok=True)
            self.evaluation_identity = evaluation_identity
            self.episode_id = None
            self.metadata = {}

        def reset(self, seed, source, policy_version):
            assert seed == self.evaluation_identity["layout_id"]
            self.env.reset(seed=[seed])
            self.episode_id = "episode"
            return dict(metadata=dict(layout_id=seed, evaluation_case=self.evaluation_identity))

    session_module.RoboDojoSession = Session

    def serve():
        value = session_module.RoboDojoSession(
            native,
            tmp_path / "run/first/worker",
            "swap_T",
            dict(eval_seed=0, layout_id=0, case_id="slot0"),
        )
        if failure == "infrastructure":
            with pytest.raises(OSError, match="renderer disconnected"):
                value.reset(0, "student", "test")
            assert native.resets == [[0]]
            return
        if failure == "exhausted":
            with pytest.raises(RuntimeError, match="exhausted all 3"):
                value.reset(0, "student", "test")
            assert native.resets == [[0], [1], [2]]
            assert (
                len(json.loads((value.output / "layout_selection.json").read_text())["skipped"])
                == 3
            )
            return
        result = value.reset(0, "student", "test")
        assert native.resets == [[0], [1]]
        assert value._layout_cursor == 2
        assert result["metadata"]["layout_id"] == 1
        assert result["metadata"]["rollout_index"] == 0
        assert result["metadata"]["evaluation_case"]["layout_sha256"] == "1" * 64
        assert (value.output / "scene_layout.json").read_text() == "1"
        selection = json.loads((value.output / "layout_selection.json").read_text())
        assert selection["selected_layout_id"] == 1
        assert selection["skipped"][0]["layout_id"] == 0
        assert evaluation.verify_assets.call_count == 2
        with pytest.raises(ValueError, match="next declared rollout"):
            value.reset(0, "student", "test")
        # The next rollout is slot 1, but must consume candidate 2, not replay
        # the successful candidate 1 or count the skipped candidate as a rollout.
        value.finished, value.poisoned = True, False
        (value.output / "resolved_config.json").write_text("{}")
        case = dict(runtime_task="swap_T", eval_seed=0, layout_id=1, layout=candidates[1]["layout"])
        identity = dict(eval_seed=0, layout_id=1, case_id="slot1")
        panel["cases"] = [case]
        manifest.write_text(json.dumps(panel))
        evaluation.case_identity = lambda panel, selected: identity
        next_root = tmp_path / "run/second"
        next_root.mkdir()
        selected = next_root / "case.json"
        selected.write_text(json.dumps(dict(case=case, identity=identity)))
        value.dispatch(
            "next_episode", dict(case_file=str(selected), output=str(next_root / "worker"))
        )
        result = value.reset(1, "student", "test")
        assert native.resets == [[0], [1], [2]]
        assert result["metadata"]["layout_id"] == 2
        assert result["metadata"]["rollout_index"] == 1
        assert result["metadata"]["skipped_layouts"] == []

    server.main = serve
    worker.main()
    assert session_module.RoboDojoSession is Session
