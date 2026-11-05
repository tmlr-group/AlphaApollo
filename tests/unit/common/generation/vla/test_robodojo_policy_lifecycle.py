"""An owned deployment must not silently adopt a stale matching policy server."""

import socket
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
