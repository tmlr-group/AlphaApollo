"""Worker launcher seam with constructed native services; no Isaac simulation."""

import sys
from types import ModuleType

import pytest

pytest.importorskip("vla_eval")
from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.robodojo import worker
from tests.common.execution.robotics.test_robodojo_protocol import Native


def test_worker_routes_native_motion_through_harness_and_restores_launcher(monkeypatch, tmp_path):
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

    session_module.RoboDojoSession = Session
    monkeypatch.setattr(
        worker,
        "git_output",
        lambda root, *args: worker.GPT_AS_POLICY_REVISION if args[0] == "rev-parse" else "",
    )
    native = Native()

    def serve():
        value = session_module.RoboDojoSession(native, tmp_path, "build_tower", {"eval_seed": 0})
        assert value.metadata["harness_revision"] == harness.REVISION
        assert value.identity == {"eval_seed": 0}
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
        raise RuntimeError("server stopped")

    server.main = serve
    with pytest.raises(RuntimeError, match="server stopped"):
        worker.main()
    assert session_module.RoboDojoSession is Session
