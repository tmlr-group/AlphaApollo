"""Actual pinned Pro methods over a constructed simulator; no GPU claim."""

import hashlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics.backends.liberopro import LiberoProBackend
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import RobotTask
from alphaapollo.common.execution.workspace import ArtifactStore
from tests.common.execution.robotics.test_harness_backend import Simulator, action, context


@pytest.mark.parametrize("failure", [None, "hash", "path", "language"])
def test_upstream_pro_uses_verified_assets_and_episode_seed(tmp_path, monkeypatch, failure):
    upstream = pytest.importorskip("vla_eval.benchmarks.libero_pro.benchmark")
    suite = "libero_spatial_lan"
    files = {}
    for kind, folder, name, content in [
        ("bddl", "bddl_files", "pick.bddl", '(define (:language "place the bowl"))'),
        ("init_states", "init_files", "pick.pruned_init", "constructed states"),
    ]:
        path = tmp_path / folder / suite / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        files[kind] = path
    package = ModuleType("libero.libero")
    package.get_libero_path = lambda kind: str(
        tmp_path / ("init_files" if kind == "init_states" else kind)
    )
    envs = ModuleType("libero.libero.envs")
    envs.OffScreenRenderEnv = Simulator
    monkeypatch.setitem(sys.modules, "libero", ModuleType("libero"))
    monkeypatch.setitem(sys.modules, "libero.libero", package)
    monkeypatch.setitem(sys.modules, "libero.libero.envs", envs)
    metadata = dict(
        suite=suite,
        task_order_index=0,
        task_index=0,
        task_name="pick",
        problem_folder=suite,
        bddl_file="pick.bddl",
        init_states_file="pick.pruned_init",
        source_revision="13613f0cc90e3869b157d34f7a88e7d6041cd423",
        asset_manifest_id="fixture",
    )
    for kind, path in files.items():
        metadata[f"asset_{kind}_path"] = str(path.relative_to(tmp_path))
        metadata[f"asset_{kind}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if failure == "hash":
        metadata["asset_init_states_sha256"] = "0" * 64
    elif failure == "path":
        metadata["asset_bddl_path"] = "bddl_files/other/pick.bddl"
    task = RobotTask(
        "pro",
        "liberopro",
        "wrong instruction" if failure == "language" else "place the bowl",
        "liberopro_native_v1",
        metadata,
    )
    instances = []

    def factory(**options):
        value = upstream.LIBEROProBenchmark(**options)
        descriptor = SimpleNamespace(
            name="pick",
            language="original filename instruction",
            problem_folder=suite,
            bddl_file="pick.bddl",
            init_states_file="pick.pruned_init",
        )
        value._task_suite = SimpleNamespace(
            n_tasks=1,
            get_task=lambda index: descriptor,
            get_task_init_states=lambda index: [[10], [20]],
        )
        instances.append(value)
        return value

    backend = LiberoProBackend(
        artifact_store=ArtifactStore(tmp_path / "artifacts"), factory=factory
    )
    try:
        if failure:
            with pytest.raises((RobotEvidenceError, RobotProtocolError)):
                backend.reset(task, context(seed=11))
            assert instances[0]._env is None
            return
        result = backend.reset(task, context(seed=11))
        simulator = instances[0]._env
        assert simulator.seeds == [11] and simulator.initial == [20]
        assert simulator.steps == 0
        assert result.info["environment"]["benchmark"] == "liberopro"
        assert result.info["environment"]["harness_revision"] is None
        backend.execute(action())
        assert backend.execute(action()).success is True
        assert simulator.actions[-1][-1] == -1
    finally:
        backend.close()
    assert simulator.closed
