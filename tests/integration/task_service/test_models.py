"""Owned disposable backend doubles; real llama.cpp is a separate live check."""

import copy
import json
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import alphaapollo.task_service.models.manager as models
from alphaapollo.reasoning.agents.model.local import file_sha256
from alphaapollo.task_service.errors import RequestError
from alphaapollo.task_service.models import config as model_config
from alphaapollo.task_service.models import processes as model_processes
from alphaapollo.task_service.tasks.recovery import execution_lease
from alphaapollo.workflows.config import compose_config_mapping

from .conftest import ROOT
from .test_http import request


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@pytest.fixture
def manager(tmp_path):
    executable = tmp_path / "controlled-backend"
    executable.write_text(
        f"#!{sys.executable}\n"
        + """
import argparse, json, time
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
if "--version" in sys.argv:
    print("controlled-test-double"); sys.exit(0)
if "--help" in sys.argv:
    print("--cache-ram --sleep-idle-seconds --reasoning"); sys.exit(0)
p=argparse.ArgumentParser()
for name in ("model", "alias", "port", "ctx-size", "sleep-idle-seconds"):
    p.add_argument("--"+name)
args, _=p.parse_known_args()
awake=time.monotonic()
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, body):
        data=json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        idle=int(args.sleep_idle_seconds)
        self.reply({"is_sleeping": idle>0 and time.monotonic()-awake>=idle,
                    "model_path": args.model, "model_alias": args.alias,
                    "total_slots": 1, "build_info": "controlled-test-double",
                    "default_generation_settings": {"n_ctx": int(args.ctx_size)}})
    def do_POST(self):
        global awake
        assert self.path=="/tokenize"
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body=={"content":"", "add_special":False, "with_pieces":False}
        awake=time.monotonic(); self.reply({"tokens":[]})
HTTPServer(("127.0.0.1", int(args.port)), Handler).serve_forever()
"""
    )
    executable.chmod(0o700)
    artifact = tmp_path / "fixture.gguf"
    artifact.write_bytes(b"synthetic test weights, not a model")
    recipe = compose_config_mapping(ROOT / "examples/basic/local_inference/workflow.yaml")
    options = recipe["runtimes"]["solver"]["options"]["backend"]["options"]
    options["base_url"] = f"http://127.0.0.1:{free_port()}/v1"
    local = options["local_profile"]
    local.update(artifact_path=str(artifact))
    local["artifact"]["sha256"] = file_sha256(artifact)
    definition = {"id": "small", "executable": str(executable)}
    manager = models.LocalModels([definition], tmp_path)
    manager.bind("small", recipe)
    yield manager, recipe, definition
    manager.shutdown()


def settle(manager, state="loaded"):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        view = manager.inventory()[0]
        if view["state"] == state:
            return view
        if view["error"] and view["state"] != "loading":
            pytest.fail(view["error"])
        time.sleep(0.03)
    pytest.fail(str(manager.inventory()))


@pytest.mark.parametrize(
    "value",
    [
        {"cache_mib": True, "idle_seconds": 30},
        {"cache_mib": -1, "idle_seconds": 30},
        {"cache_mib": 2049, "idle_seconds": 30},
        {"cache_mib": 1, "idle_seconds": 4},
        {"cache_mib": 1, "idle_seconds": 3601},
        {"cache_mib": 1.5, "idle_seconds": 30},
        {"cache_mib": 1, "idle_seconds": float("nan")},
        {"argv": ["anything"]},
    ],
)
def test_invalid_settings_never_spawn(manager, value):
    owner, _, _ = manager
    with pytest.raises(ValueError):
        owner.action("small", "settings", value)
    assert owner.entries["small"]["process"] is None
    assert not (owner.root / "small/launch.json").exists()


def test_owned_load_unload_stable_identity_and_settings_survive_restart(manager):
    owner, recipe, definition = manager
    initial = owner.inventory()[0]["manifest_sha256"]
    owner.action("small", "load", {})
    settle(owner)
    pid = owner.admit("small")["pid"]
    assert owner.action("small", "load", {})["state"] == "loaded"
    assert owner.admit("small")["pid"] == pid
    owner.action("small", "unload", {})
    settle(owner, "unloaded")
    assert owner.action("small", "unload", {})["state"] == "unloaded"
    owner.action("small", "load", {})
    assert settle(owner)["manifest_sha256"] == initial
    owner.action("small", "settings", {"cache_mib": 0, "idle_seconds": 0})
    changed = settle(owner)
    assert changed["manifest_sha256"] != initial
    assert owner.admit("small")["pid"] != pid
    owner.shutdown()
    reloaded = models.LocalModels([definition], owner.root.parent)
    try:
        reloaded.bind("small", copy.deepcopy(recipe))
        assert reloaded.inventory()[0]["settings"] == {"cache_mib": 0, "idle_seconds": 0}
        assert reloaded.inventory()[0]["manifest_sha256"] == changed["manifest_sha256"]
        assert reloaded.entries["small"]["process"] is None
    finally:
        reloaded.shutdown()


def test_shutdown_reaps_other_models_when_one_cleanup_fails(manager, monkeypatch):
    owner, _, _ = manager
    first = owner.entries["small"]
    second = dict(first)
    owner.entries["second"] = second
    observed = []
    stop = owner._stop

    def stop_one(entry):
        observed.append(entry)
        if entry is first:
            raise OSError("could not reap first model")
        stop(entry)

    with monkeypatch.context() as patch:
        patch.setattr(owner, "_stop", stop_one)
        with pytest.raises(OSError, match="could not reap first model"):
            owner.shutdown()
    assert observed == [first, second]


def test_task_service_releases_registry_lock_if_model_shutdown_fails(service, monkeypatch):
    def fail():
        raise OSError("could not reap a model")

    with monkeypatch.context() as patch:
        patch.setattr(service, "_shutdown_worker", lambda: None)
        patch.setattr(service, "models", SimpleNamespace(shutdown=fail))
        with pytest.raises(OSError, match="could not reap a model"):
            service.shutdown()
    assert service.lock_file.closed


def test_status_does_not_wake_and_explicit_load_wakes_same_process(manager):
    owner, _, _ = manager
    owner.action("small", "settings", {"cache_mib": 128, "idle_seconds": 5})
    owner.action("small", "load", {})
    settle(owner)
    pid = owner.admit("small")["pid"]
    time.sleep(5.1)
    assert owner.admit("small")["state"] == "sleeping"
    assert owner.admit("small")["state"] == "sleeping"
    owner.action("small", "load", {})
    settle(owner)
    assert owner.admit("small")["pid"] == pid


def test_external_port_is_not_adopted_or_stopped(manager):
    owner, _, _ = manager
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", owner.entries["small"]["spec"]["port"]))
        listener.listen()
        for action, body in (("load", {}), ("unload", {}), ("settings", model_config.DEFAULTS)):
            with pytest.raises(ValueError, match="external"):
                owner.action("small", action, body)
        assert owner.inventory()[0]["state"] == "external"
        assert owner.entries["small"]["process"] is None
        assert model_config.port_open(listener.getsockname()[1])


def test_artifact_drift_refuses_load_with_no_process(manager):
    owner, _, _ = manager
    Path(owner.entries["small"]["spec"]["artifact_path"]).write_bytes(b"different weights")
    owner.action("small", "load", {})
    owner.entries["small"]["operation"].join(timeout=3)
    view = owner.inventory()[0]
    assert "checksum" in view["error"] and view["state"] == "unloaded"
    assert not view["owned"]


def test_tampered_serving_manifest_refuses_admission(manager):
    owner, _, _ = manager
    owner.entries["small"]["manifest"].write_text('{"serving": {"cache_ram_mib": 999}}')
    with pytest.raises(ValueError, match="manifest changed"):
        owner.admit("small")
    assert owner.entries["small"]["process"] is None


def test_failed_settings_write_keeps_prior_manifest(manager, monkeypatch):
    owner, recipe, _ = manager
    initial = owner.inventory()[0]
    write = models.atomic_json

    def fail(path, value):
        if path.name == "settings.json":
            raise OSError("injected full disk")
        return write(path, value)

    monkeypatch.setattr(models, "atomic_json", fail)
    with pytest.raises(OSError):
        owner.action("small", "settings", {"cache_mib": 0, "idle_seconds": 0})
    assert owner.inventory()[0]["settings"] == initial["settings"]
    assert owner.inventory()[0]["manifest_sha256"] == initial["manifest_sha256"]
    path = recipe["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"][
        "server_manifest"
    ]
    assert file_sha256(Path(path)) == initial["manifest_sha256"]


def test_inherited_backend_options_cannot_expand_local_scope(monkeypatch):
    for name in (
        "LLAMA_ARG_RPC",
        "LLAMA_ARG_CHAT_TEMPLATE",
        "LLAMA_API_KEY",
        "LLAMA_ARG_MMPROJ_URL",
        "DYLD_INSERT_LIBRARIES",
    ):
        monkeypatch.setenv(name, "untrusted-inherited-value")
    assert not any(
        key.startswith(("LLAMA_", "DYLD_")) for key in model_config.backend_environment()
    )


def test_closed_during_checksum_never_spawns(manager, monkeypatch):
    owner, _, _ = manager
    checksum = model_processes.file_sha256

    def close_during_hash(path):
        if str(path) == owner.entries["small"]["spec"]["artifact_path"]:
            owner.closed.set()
        return checksum(path)

    monkeypatch.setattr(model_processes, "file_sha256", close_during_hash)
    owner._operate(owner.entries["small"], "load")
    assert owner.entries["small"]["process"] is None
    assert not (owner.root / "small/launch.json").exists()


def test_busy_service_and_surviving_lease_refuse_model_actions(service, monkeypatch):
    monkeypatch.setattr(
        service.models, "action", lambda *args: pytest.fail("dispatched while busy")
    )
    service.worker = object()
    with pytest.raises(RequestError, match="active task"):
        service.model_action("small", "unload", {})
    service.worker = None
    with execution_lease(service.state):
        with pytest.raises(RequestError, match="active task"):
            service.model_action("small", "unload", {})


def test_model_actions_keep_http_session_and_origin_guards(server, monkeypatch):
    calls = []
    monkeypatch.setattr(
        server.service, "model_action", lambda *args: calls.append(args) or {"id": "small"}
    )
    path = "/api/v1/models/small/unload"
    assert (
        request(
            server, path, method="POST", body="{}", headers={"Content-Type": "application/json"}
        )[0]
        == 403
    )
    headers = {"Content-Type": "application/json", "Origin": server.origin, "X-Alpha-Request": "1"}
    assert (
        request(server, path, method="POST", body="{}", headers={**headers, "Cookie": ""})[0] == 403
    )
    assert not calls
    assert request(server, path, method="POST", body="{}", headers=headers)[0] == 200
    assert calls == [("small", "unload", {})]
    status, _, body = request(server, "/api/v1/models")
    assert status == 200 and json.loads(body)["storage"]["persistence"] == "temporary"
