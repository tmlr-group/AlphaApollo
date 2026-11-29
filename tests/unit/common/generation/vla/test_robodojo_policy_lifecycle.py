"""An owned deployment must not silently adopt a stale matching policy server."""

import json
import socket
import sys
import time
from unittest.mock import Mock

import pytest

from alphaapollo.domains.robotics.policy.serving import robodojo


def policy(port=0, **options):
    return robodojo.RoboDojoPolicy(
        options=dict(
            port=port,
            command=["unused"],
            checkpoint="unused",
            checkpoint_sha256="a" * 64,
            startup_timeout_s=1,
            shutdown_timeout_s=1,
            **options,
        ),
        load_artifact=Mock(),
    )


def test_occupied_policy_port_is_rejected_without_spawning_or_connecting(tmp_path, monkeypatch):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        deployment = policy(listener.getsockname()[1])
        spawn = Mock()
        connect = Mock()
        monkeypatch.setattr(deployment._processes, "spawn", spawn)
        monkeypatch.setattr(robodojo, "connect_robodojo_policy", connect)
        with pytest.raises(RuntimeError, match="port .* unavailable"):
            deployment.start(tmp_path)
        spawn.assert_not_called()
        connect.assert_not_called()


@pytest.mark.parametrize("polls", [[3], [None, 3]])
def test_exited_launcher_cannot_be_replaced_by_a_matching_peer(tmp_path, monkeypatch, polls):
    deployment = policy()
    process = Mock(poll=Mock(side_effect=polls))
    monkeypatch.setattr(deployment._processes, "spawn", Mock(return_value=process))
    peer = Mock()
    connect = Mock(return_value=peer)
    monkeypatch.setattr(robodojo, "connect_robodojo_policy", connect)
    with pytest.raises(RuntimeError, match="Owned RoboDojo policy process exited"):
        deployment.start(tmp_path)
    assert not deployment.active
    peer.get_server_metadata.assert_not_called()


def shared_peer(**changes):
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
        ROBODOJO_POLICY_CONFIG,
        ROBODOJO_SHARED_IMPLEMENTATION,
    )
    from alphaapollo.domains.robotics.runtime.backends.harness import REVISION

    metadata = {
        **dict(
            checkpoint_sha256="a" * 64,
            config=ROBODOJO_POLICY_CONFIG,
            action_horizon=50,
            action_dim=14,
            backend="OpenPI/JAX",
            inferences=0,
            policy_rng_seed=0,
            harness_revision=REVISION,
            implementation=ROBODOJO_SHARED_IMPLEMENTATION,
            warmup_inferences=1,
            max_batch=2,
            service_id="service",
            session_id="session-1",
        ),
        **changes,
    }
    return Mock(get_server_metadata=Mock(return_value=metadata), _ws=Mock())


def external_policy(port=18830):
    return robodojo.RoboDojoPolicy(
        options=dict(
            lifecycle="external",
            port=port,
            checkpoint_sha256="a" * 64,
            startup_timeout_s=1,
            infer_timeout_s=1,
        ),
        load_artifact=Mock(),
    )


def test_external_policy_attaches_without_spawning_or_probing(tmp_path, monkeypatch):
    with socket.socket() as listener:
        # An occupied port is the normal case: the operator's service is listening.
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        deployment = external_policy(port=port)
        spawn = Mock()
        monkeypatch.setattr(deployment._processes, "spawn", spawn)
        peer = shared_peer()
        connect = Mock(return_value=peer)
        monkeypatch.setattr(robodojo, "connect_robodojo_policy", connect)
        deployment.start(tmp_path)
    spawn.assert_not_called()
    connect.assert_called_once_with(host="127.0.0.1", port=port, startup_timeout_s=1)
    assert deployment.active and deployment.external
    identity = json.loads((tmp_path / "policy-identity.json").read_text())
    assert identity["session_id"] == "session-1" and identity["service_id"] == "service"
    deployment.close()
    assert not deployment.active
    peer._ws.close.assert_called_once()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"implementation": "native_harness"}, "shared harness service"),
        ({"checkpoint_sha256": "b" * 64}, "different checkpoint"),
        ({"max_batch": 1}, "max_batch >= 2"),
        ({"session_id": ""}, "did not assign a session"),
    ],
)
def test_external_policy_rejects_a_mismatched_service_and_closes(
    tmp_path, monkeypatch, change, message
):
    deployment = external_policy()
    peer = shared_peer(**change)
    monkeypatch.setattr(robodojo, "connect_robodojo_policy", Mock(return_value=peer))
    with pytest.raises(ValueError, match=message):
        deployment.start(tmp_path)
    assert not deployment.active
    assert not (tmp_path / "policy-identity.json").exists()
    peer._ws.close.assert_called_once()


def test_reused_policy_checks_process_before_preserving_rng_state(tmp_path):
    deployment = policy(reuse_for_task=True)
    deployment._adapter = Mock()
    deployment._process = Mock(poll=Mock(return_value=1))
    with pytest.raises(RuntimeError, match="process exited"):
        deployment.start(tmp_path)
    assert not (tmp_path / "policy-identity.json").exists()
    with pytest.raises(RuntimeError, match="unavailable"):
        deployment.infer(observation=Mock(), prompt="task")
    deployment._adapter.infer.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("server_id", "stale-instance"),
        ("session_rng", "global"),
        ("inferences", 1),
        ("session_id", ""),
        ("warmup_inferences", 0),
    ],
)
def test_shared_handshake_rejects_stale_or_incompatible_sessions(field, value):
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import RoboDojoOpenPIAdapter
    from tests.unit.common.execution.robotics.test_robodojo_backend import Policy

    metadata = {
        **Policy().get_server_metadata(),
        "implementation": "native_harness_batched_v1",
        "server_id": "owned",
        "session_id": "fresh",
        "session_rng": "post_native_warmup",
        "policy_rng_seed": 0,
    }
    peer = Mock(get_server_metadata=lambda: metadata)
    RoboDojoOpenPIAdapter(
        policy=peer, load_artifact=Mock(), checkpoint_sha256="a" * 64, server_id="owned"
    )
    metadata[field] = value
    with pytest.raises(ValueError):
        RoboDojoOpenPIAdapter(
            policy=peer, load_artifact=Mock(), checkpoint_sha256="a" * 64, server_id="owned"
        )


def test_episode_sampling_requires_consistent_robodojo_handshake():
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import RoboDojoOpenPIAdapter
    from tests.unit.common.execution.robotics.test_robodojo_backend import Policy

    metadata = {
        **Policy().get_server_metadata(),
        "implementation": "native_harness_batched_v1",
        "server_id": "owned",
        "session_id": "fresh",
        "policy_rng_seed": 0,
        "session_rng": "episode_v1",
        "alphaapollo": {"sampling": "episode_v1"},
    }
    peer = Mock(get_server_metadata=lambda: metadata)
    RoboDojoOpenPIAdapter(
        policy=peer, load_artifact=Mock(), checkpoint_sha256="a" * 64, server_id="owned"
    )
    metadata["session_rng"] = "post_native_warmup"
    with pytest.raises(ValueError):
        RoboDojoOpenPIAdapter(
            policy=peer, load_artifact=Mock(), checkpoint_sha256="a" * 64, server_id="owned"
        )


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_policy_connect_stops_waiting_once_its_server_process_exited():
    pytest.importorskip("openpi_client")
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
        connect_robodojo_policy,
    )

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="exited before it accepted connections"):
        connect_robodojo_policy(
            host="127.0.0.1", port=_free_port(), startup_timeout_s=60, alive=lambda: False
        )
    assert time.monotonic() - started < 10


def test_shared_policy_launcher_that_exits_fails_without_the_startup_budget(tmp_path):
    pytest.importorskip("openpi_client")
    server = robodojo.SharedRoboDojoPolicyServer(
        dict(
            port=_free_port(),
            command=[sys.executable, "-c", "raise SystemExit(3)"],
            checkpoint="unused",
            checkpoint_sha256="a" * 64,
            startup_timeout_s=120,
            shutdown_timeout_s=1,
            infer_timeout_s=1,
            max_batch=2,
            window_ms=10,
            max_pending=4,
        ),
        tmp_path / "shared_policy",
    )
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="exited"):
        server.start()
    assert time.monotonic() - started < 30
    assert server.process is None
