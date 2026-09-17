"""Canonical v2 wire tests with constructed scene data and real loopback HTTP."""

from __future__ import annotations

import base64
import threading
from http.server import HTTPServer

import pytest

from alphaapollo.common.execution.robotics import worker as service
from alphaapollo.common.execution.robotics.backends.fake import FakeBackend
from alphaapollo.common.execution.robotics.backends.remote import (
    HttpRobotRpcTransport,
    RemoteBackend,
    RobotRpcError,
)
from alphaapollo.common.execution.robotics.episode import BackendRobotEpisode
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotGroundedPoint,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore


def task():
    return RobotTask("task", "libero", "pick", "fixture", {"suite": "libero_spatial"})


def context(name="episode"):
    return EpisodeResetContext(name, 1, 7)


def action():
    return RobotAction("continuous", {"values": [0, 0, 0, 0, 0, 0, -1]})


class Scene(FakeBackend):
    def __init__(self, store):
        self.store = store
        self.points = []
        self.closes = 0
        self.delay = None
        super().__init__(initial_observation=RobotObservation(state={}))

    def frame(self, index):
        ref = self.store.ref(
            self.store.put(
                f"frame-{index}".encode(),
                type_="image/png",
                created_by="test",
            )
        )
        return RobotObservation(
            state={"proprio": {"robot0_eef_pos": [0, 0, 0], "robot0_eef_quat": [0, 0, 0, 1]}},
            artifact_refs=(ref,),
            timestamp=f"{self.reset_context.episode_id}:{index}",
            backend_metadata={
                "artifact_roles": {"fixed_camera": ref.id},
                "environment": {
                    "image_orientation": "raw",
                    "cameras": {
                        "fixed_camera": {"width": 4, "height": 3},
                    },
                },
            },
        )

    def reset(self, requested, selection):
        super().reset(requested, selection)
        self._observation = self.frame(0)
        self._transitions = tuple(
            RobotTransition(
                self.frame(index),
                index,
                index == 2,
                False,
                True if index == 2 else None,
                "task_success" if index == 2 else None,
            )
            for index in (1, 2)
        )
        return RobotResetResult(
            self._observation,
            {
                "environment": {
                    "task_id": requested.task_id,
                    "benchmark": requested.benchmark,
                    "environment_version": requested.environment_version,
                    "backend_metadata": requested.to_dict()["backend_metadata"],
                },
                "reset_context": selection.to_dict(),
            },
        )

    def execute(self, requested):
        result = super().execute(requested)
        if self.delay is not None:
            self.delay.wait(2)
        return result

    def back_project(self, *, camera, pixel_x, pixel_y):
        self.points.append((camera, pixel_x, pixel_y))
        return RobotGroundedPoint(
            camera,
            pixel_x,
            pixel_y,
            4,
            3,
            1.0,
            (pixel_x, pixel_y, 1),
            self.steps_used,
            self.observe().timestamp,
        )

    def close(self):
        if not self._closed:
            self.closes += 1
        super().close()


class Link:
    def __init__(self, worker):
        self.worker = worker
        self.calls = []
        self.fault = None
        self.closed = False

    def call(self, method, **kwargs):
        self.calls.append((method, kwargs))
        value = self.worker.call(method, **kwargs)
        if self.fault is not None:
            return self.fault(method, value)
        return value

    def close(self):
        self.closed = True


@pytest.fixture
def setup(tmp_path):
    scene = Scene(ArtifactStore(tmp_path / "server"))
    worker = service.Worker(scene, artifact_store=scene.store, geometry=True)
    link = Link(worker)
    local = ArtifactStore(tmp_path / "client")
    remote = RemoteBackend(link, version=2, artifact_store=local)
    yield scene, worker, link, local, remote
    remote.close()
    worker.close()


def test_images_geometry_and_queries_share_one_current_snapshot(setup):
    scene, _, link, local, remote = setup
    assert remote.probe()["geometry"] is True
    result = remote.reset(task(), context())
    assert local.get(result.observation.artifact_refs[0]) == b"frame-0"
    before = len(link.calls)
    for _ in range(3):
        assert remote.observe() == result.observation
        assert remote.status().episode_steps_used == 0
    assert len(link.calls) == before
    point = remote.back_project(camera="fixed_camera", pixel_x=1, pixel_y=2)
    assert point.world_xyz == (1, 2, 1) and point.steps_used == 0
    assert scene.steps_used == 0
    transition = remote.execute(action())
    assert transition.steps_used == 1
    assert local.get(transition.observation.artifact_refs[0]) == b"frame-1"


def test_public_episode_preserves_native_pixel_orientation(setup):
    scene, _, _, _, remote = setup
    episode = BackendRobotEpisode(backend=remote, task=task(), reset_context=context())
    episode.reset()
    point = episode.back_project(camera="fixed_camera", pixel_x=1, pixel_y=0)
    assert scene.points == [("fixed_camera", 1, 2)]
    assert point.pixel_x == 1 and point.pixel_y == 0
    assert point.world_xyz == (1, 2, 1)
    assert remote.steps_used == 0


def test_duplicate_request_never_executes_twice(setup):
    scene, worker, link, _, remote = setup
    remote.reset(task(), context())
    remote.execute(action())
    method, kwargs = link.calls[-1]
    with pytest.raises(RobotProtocolError, match="repeated"):
        worker.call(method, **kwargs)
    assert scene.steps_used == 1


def test_stale_episode_and_frame_are_refused(setup):
    scene, worker, link, _, remote = setup
    remote.reset(task(), context())
    remote.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)
    _, captured = link.calls[-1]
    stale = dict(captured["kwargs"])
    stale["binding"] = {**stale["binding"], "request": remote._request + 1, "episode": "other"}
    with pytest.raises(RobotProtocolError, match="stale episode"):
        worker.call("robot.back_project", kwargs=stale)
    stale["binding"]["episode"] = "episode"
    stale["timestamp"] = "old-frame"
    with pytest.raises(RobotProtocolError, match="stale frame"):
        worker.call("robot.back_project", kwargs=stale)
    assert scene.steps_used == 0
    remote._request += 1  # Direct malformed test request consumed a sequence number.


def test_foreign_client_cannot_reset_or_close_an_owned_scene(setup, tmp_path):
    scene, worker, _, _, remote = setup
    remote.reset(task(), context())
    foreign = RemoteBackend(
        Link(worker), version=2, artifact_store=ArtifactStore(tmp_path / "other")
    )
    with pytest.raises(RobotProtocolError, match="another client"):
        foreign.reset(task(), context("other"))
    with pytest.raises(RobotProtocolError, match="another client"):
        foreign.close()
    assert scene.closes == 0
    assert remote.execute(action()).steps_used == 1


@pytest.mark.parametrize("fault", ["lost", "episode", "request", "step", "artifact"])
def test_uncertain_execution_cannot_publish_or_retry(setup, fault):
    scene, _, link, _, remote = setup
    remote.reset(task(), context())

    def corrupt(method, value):
        if method != "robot.execute":
            return value
        if fault == "lost":
            raise TimeoutError("lost executed response")
        if fault == "artifact":
            key = next(iter(value["artifacts"]))
            value["artifacts"][key] = base64.b64encode(b"wrong").decode()
        else:
            value["binding"][fault] = "stale"
        return value

    link.fault = corrupt
    with pytest.raises((TimeoutError, RobotRpcError)):
        remote.execute(action())
    assert scene.steps_used == 1
    for operation in (remote.observe, remote.status, lambda: remote.execute(action())):
        with pytest.raises(RuntimeError, match="unknown"):
            operation()
    assert scene.steps_used == 1


def test_probe_does_not_lease_or_close_backend(setup, tmp_path):
    scene, worker, _, _, _ = setup
    remote = RemoteBackend(
        Link(worker), version=2, artifact_store=ArtifactStore(tmp_path / "probe")
    )
    remote.probe()
    remote.close()
    remote.close()
    assert scene.closes == 0


def test_remote_requires_explicit_capabilities_and_geometry(setup, tmp_path):
    scene, worker, _, _, remote = setup
    worker._geometry = False
    remote.reset(task(), context())
    with pytest.raises(RuntimeError, match="does not support geometry"):
        remote.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)
    assert scene.steps_used == 0


def test_http_timeout_after_execution_stops_client_and_closes_owned_backend(tmp_path, monkeypatch):
    scene = Scene(ArtifactStore(tmp_path / "server"))
    ready = threading.Event()
    servers = []

    class Server(HTTPServer):
        def __init__(self, *args):
            super().__init__(*args)
            servers.append(self)
            ready.set()

    monkeypatch.setattr(service, "HTTPServer", Server)
    thread = threading.Thread(
        target=service.serve,
        kwargs={
            "backend": scene,
            "artifact_store": scene.store,
            "port": 0,
            "geometry": True,
        },
    )
    thread.start()
    assert ready.wait(2)
    transport = HttpRobotRpcTransport(f"http://127.0.0.1:{servers[0].server_port}")
    remote = RemoteBackend(
        transport, version=2, timeout_s=0.05, artifact_store=ArtifactStore(tmp_path / "client")
    )
    try:
        reset = remote.reset(task(), context())
        assert reset.observation.timestamp == "episode:0"
        remote.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)
        scene.delay = threading.Event()
        with pytest.raises(RobotRpcError, match="HTTP request failed"):
            remote.execute(action())
        assert scene.steps_used == 1
        with pytest.raises(RuntimeError, match="unknown"):
            remote.execute(action())
        scene.delay.set()
        remote.close()
        assert scene.closes == 1
    finally:
        if scene.delay is not None:
            scene.delay.set()
        servers[0].shutdown()
        thread.join(3)
    assert not thread.is_alive()
    assert scene.closes == 1


def test_v2_never_silently_falls_back_to_legacy_transport(tmp_path):
    from tests.common.execution.robotics.test_remote_backend import _Transport

    transport = _Transport()
    remote = RemoteBackend(transport, version=2, artifact_store=ArtifactStore(tmp_path))
    with pytest.raises(AssertionError, match="robot.capabilities"):
        remote.reset(task(), context())
    assert [name for name, *_ in transport.calls] == ["robot.capabilities"]
    remote.close()


def test_reset_identity_failure_closes_only_its_own_worker(setup):
    scene, _, link, _, remote = setup

    def corrupt(method, value):
        if method == "robot.reset":
            value["value"]["info"]["environment"]["task_id"] = "wrong"
        return value

    link.fault = corrupt
    with pytest.raises(ValueError, match="identity mismatch"):
        remote.reset(task(), context())
    assert scene.closes == 1
    with pytest.raises(RuntimeError, match="reset must be called"):
        remote.observe()


def test_stale_geometry_result_never_reaches_public_episode(setup):
    scene, _, link, _, remote = setup
    remote.reset(task(), context())

    def corrupt(method, value):
        if method == "robot.back_project":
            value["value"]["observation_timestamp"] = "old"
        return value

    link.fault = corrupt
    with pytest.raises(RobotRpcError, match="current frame"):
        remote.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)
    assert scene.steps_used == 0


def test_valid_reset_after_unknown_never_reuses_previous_frame(setup):
    _, _, link, local, remote = setup
    remote.reset(task(), context("first"))

    def fail(method, value):
        if method == "robot.execute":
            raise TimeoutError("lost response")
        return value

    link.fault = fail
    with pytest.raises(TimeoutError):
        remote.execute(action())
    link.fault = None
    reset = remote.reset(task(), context("second"))
    assert reset.observation.timestamp == "second:0"
    assert remote.status().episode_steps_used == 0
    assert local.get(reset.observation.artifact_refs[0]) == b"frame-0"
    assert remote.execute(action()).observation.timestamp == "second:1"


@pytest.mark.parametrize("name", ["liberopro", "robocasa"])
def test_container_worker_capabilities_bind_public_adapters(tmp_path, name):
    from alphaapollo.common.execution.robotics.backends.liberopro import LiberoProBackend
    from alphaapollo.common.execution.robotics.backends.robocasa import RoboCasaBackend

    store = ArtifactStore(tmp_path / name)
    backend = (
        LiberoProBackend(artifact_store=store, enable_depth=True)
        if name == "liberopro"
        else RoboCasaBackend(artifact_store=store, enable_depth=True)
    )
    worker = service.Worker(
        backend,
        artifact_store=store,
        geometry=True,
    )
    remote = RemoteBackend(Link(worker), version=2, artifact_store=store)
    try:
        caps = remote.probe()
        assert caps["benchmark"] == name
        assert caps["geometry"] is True
        assert caps["source_revision"] is None
        assert caps["step_unit"] == "native_simulator_step"
        with pytest.raises(RobotProtocolError, match="benchmark"):
            worker.call(
                "robot.reset",
                args=(task().to_dict(), context().to_dict()),
                kwargs={
                    "binding": {
                        "version": 2,
                        "session": "wrong-benchmark",
                        "request": 1,
                        "episode": context().episode_id,
                        "step": 0,
                    }
                },
            )
        assert worker._session is None
    finally:
        worker.close()


def test_worker_refuses_arbitrary_benchmark_advertisement(tmp_path):
    store = ArtifactStore(tmp_path)
    backend = Scene(store)
    with pytest.raises(ValueError, match="selected benchmark adapter"):
        service.Worker(backend, artifact_store=store, benchmark="liberopro")
    backend.close()


@pytest.mark.parametrize("name", ["liberopro", "robocasa"])
def test_worker_cli_selects_harness_geometry_without_loading_simulator(monkeypatch, tmp_path, name):
    import sys

    captured = []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "worker",
            "--backend",
            name,
            "--adapter",
            "harness",
            "--artifacts",
            str(tmp_path / name),
            "--depth",
        ],
    )

    def capture(backend, **kwargs):
        try:
            captured.append((type(backend).__name__, kwargs))
        finally:
            backend.close()

    monkeypatch.setattr(service, "serve", capture)
    service.main()
    kind, options = captured[0]
    assert kind == ("LiberoProBackend" if name == "liberopro" else "RoboCasaBackend")
    assert "benchmark" not in options
    assert options["geometry"] is True


@pytest.mark.parametrize("name", ["libero", "liberopro", "robocasa", "robomme", "calvin"])
def test_default_worker_enters_each_public_adapter(monkeypatch, tmp_path, name):
    import sys

    from alphaapollo.common.execution.robotics import backends

    kinds = {
        "libero": backends.LiberoBackend,
        "liberopro": backends.LiberoProBackend,
        "robocasa": backends.RoboCasaBackend,
        "robomme": backends.RoboMMEBackend,
        "calvin": backends.CalvinBackend,
    }
    monkeypatch.setattr(
        sys, "argv", ["worker", "--backend", name, "--artifacts", str(tmp_path / name)]
    )
    seen = []

    def capture(backend, **options):
        seen.append(type(backend))
        worker = service.Worker(backend, artifact_store=options["artifact_store"])
        try:
            remote = RemoteBackend(
                Link(worker), version=2, artifact_store=options["artifact_store"]
            )
            caps = remote.probe()
            assert caps["backend"] == "harness"
            assert caps["benchmark"] == name
            assert caps["geometry"] is False
        finally:
            worker.close()

    monkeypatch.setattr(service, "serve", capture)
    service.main()
    assert seen == [kinds[name]]
    suffix = "robocasa.backend" if name == "robocasa" else name
    assert kinds[name].__module__ == "alphaapollo.common.execution.robotics.backends." + suffix


def test_old_harness_import_is_only_libero_compatibility():
    from alphaapollo.common.execution.robotics.backends.harness import HarnessBackend
    from alphaapollo.common.execution.robotics.backends.libero import LiberoBackend

    assert HarnessBackend is LiberoBackend


def test_calvin_worker_forwards_dataset(monkeypatch, tmp_path):
    import sys

    from alphaapollo.common.execution.robotics.backends import calvin

    dataset = tmp_path / "validation"
    seen = []

    class Backend:
        def __init__(self, *, artifact_store, dataset_path):
            seen.append(dataset_path)

        def close(self):
            pass

    monkeypatch.setattr(calvin, "CalvinBackend", Backend)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "worker",
            "--backend",
            "calvin",
            "--dataset",
            str(dataset),
            "--artifacts",
            str(tmp_path / "artifacts"),
        ],
    )
    monkeypatch.setattr(service, "serve", lambda *args, **kwargs: None)
    service.main()
    assert seen == [str(dataset)]


@pytest.mark.parametrize("name", ["libero", "liberopro", "robocasa", "robomme", "calvin"])
def test_worker_rejects_native_before_construction(monkeypatch, tmp_path, name):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        ["worker", "--backend", name, "--adapter", "native", "--artifacts", str(tmp_path)],
    )
    monkeypatch.setattr(service, "serve", lambda *a, **k: pytest.fail("native started"))
    with pytest.raises(SystemExit) as error:
        service.main()
    assert error.value.code == 2


@pytest.mark.parametrize("name", ["libero", "liberopro"])
def test_worker_forwards_retained_libero_options(monkeypatch, tmp_path, name):
    import importlib
    import sys

    module = importlib.import_module("alphaapollo.common.execution.robotics.backends." + name)
    captured = []

    class Backend:
        def __init__(self, **options):
            captured.append(options)

    monkeypatch.setattr(
        module, "LiberoBackend" if name == "libero" else "LiberoProBackend", Backend
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "worker",
            "--backend",
            name,
            "--artifacts",
            str(tmp_path / "artifacts"),
            "--depth",
            "--record-dir",
            str(tmp_path / "recordings"),
            "--record-fps",
            "17",
            "--seed-scope",
            "task_environment",
            "--gripper-rule",
            "continuous",
        ],
    )
    monkeypatch.setattr(service, "serve", lambda backend, **options: None)
    service.main()
    options = captured[0]
    assert isinstance(options.pop("artifact_store"), ArtifactStore)
    assert options == {
        "enable_depth": True,
        "record_dir": tmp_path / "recordings",
        "record_fps": 17,
        "seed_scope": "task_environment",
        "gripper_rule": "continuous",
    }


@pytest.mark.parametrize("name", ["libero", "liberopro"])
def test_worker_probe_binds_actual_libero_protocol(tmp_path, name):
    from alphaapollo.common.execution.robotics import backends

    kind = backends.LiberoBackend if name == "libero" else backends.LiberoProBackend
    store = ArtifactStore(tmp_path)
    backend = kind(artifact_store=store, seed_scope="task_environment", gripper_rule="continuous")
    worker = service.Worker(backend, artifact_store=store)
    try:
        caps = worker.probe()
        assert caps["backend"] == "harness" and caps["benchmark"] == name
        assert caps["seed_scope"] == "task_environment"
        assert caps["gripper_rule"] == "continuous"
    finally:
        worker.close()
