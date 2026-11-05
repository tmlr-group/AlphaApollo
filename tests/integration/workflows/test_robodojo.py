"""Operator-owned RoboDojo policy identity, timeout and cleanup contracts."""

from types import SimpleNamespace

import pytest


def test_provider_forwards_startup_budget_and_closes_on_identity_failure(monkeypatch):
    from alphaapollo.domains.robotics.policy.adapters import robodojo_openpi
    from alphaapollo.workflows.setup.robotics.providers import (
        _robodojo_vla_options,
        _RoboDojoPolicyConnection,
    )

    budgets, closed = [], []
    policy = SimpleNamespace(
        _ws=SimpleNamespace(close=lambda: closed.append(True)),
        get_server_metadata=lambda: {},
    )

    def connect(**kwargs):
        budgets.append(kwargs["startup_timeout_s"])
        return policy

    monkeypatch.setattr(robodojo_openpi, "connect_robodojo_policy", connect)
    for extra in ({}, {"startup_timeout_s": 0.5}):
        with pytest.raises(ValueError, match="fresh identified"):
            _RoboDojoPolicyConnection(
                _robodojo_vla_options(
                    dict(
                        host="127.0.0.1",
                        port=8000,
                        checkpoint_sha256="a" * 64,
                        **extra,
                    ),
                ),
                load_artifact=lambda ref: b"",
            )
    assert budgets == [30.0, 0.5]
    assert len(closed) == 2


def test_inference_timeout_still_closes_policy_and_never_retries(monkeypatch):
    import threading

    from alphaapollo.domains.robotics.planning.evaluator import RunScopedVLAAdapter
    from alphaapollo.domains.robotics.planning.methods._agentic.vla_provider import (
        AgenticVLAProvider,
    )
    from alphaapollo.domains.robotics.policy.adapters import robodojo_openpi
    from alphaapollo.domains.robotics.runtime import PublicRobotObservation
    from alphaapollo.domains.robotics.tools.vla import VLARequest
    from alphaapollo.workflows.setup.robotics.providers import (
        _robodojo_vla_options,
        _RoboDojoPolicyConnection,
    )

    closed, finished = threading.Event(), threading.Event()
    calls = []
    policy = SimpleNamespace(_ws=SimpleNamespace(close=closed.set))

    class SlowAdapter:
        def __init__(self, **kwargs):
            pass

        def infer(self, **kwargs):
            calls.append(kwargs)
            try:
                assert closed.wait(2)
            finally:
                finished.set()

    monkeypatch.setattr(robodojo_openpi, "connect_robodojo_policy", lambda **kwargs: policy)
    monkeypatch.setattr(robodojo_openpi, "RoboDojoOpenPIAdapter", SlowAdapter)
    connection = _RoboDojoPolicyConnection(
        _robodojo_vla_options(
            dict(
                host="127.0.0.1",
                port=8000,
                checkpoint_sha256="a" * 64,
            ),
        ),
        load_artifact=lambda ref: b"",
    )
    adapter = RunScopedVLAAdapter(connection, close_policy=connection.close)
    provider = AgenticVLAProvider(
        adapter=adapter, prediction_horizon=50, replan_steps=10, poison=adapter.quarantine
    )
    request = VLARequest("build the tower", PublicRobotObservation(), 1, timeout_s=0.05)
    try:
        with pytest.raises(TimeoutError, match="no retry"):
            provider.predict(request)
        assert closed.wait(2)
        assert finished.wait(2)
        with pytest.raises(RuntimeError, match="permanently fatal"):
            provider.predict(request)
        assert len(calls) == 1
        assert isinstance(adapter.fatal_error, TimeoutError)
    finally:
        connection.close()


def test_connection_preserves_the_native_chunk_until_episode_exposure(monkeypatch):
    from alphaapollo.domains.robotics.policy.adapters import robodojo_openpi
    from alphaapollo.domains.robotics.policy.result import VLAResult
    from alphaapollo.domains.robotics.runtime import PublicRobotObservation, RobotAction
    from alphaapollo.workflows.setup.robotics.providers import (
        _robodojo_vla_options,
        _RoboDojoPolicyConnection,
    )

    closed, calls = [], []
    native = VLAResult(
        actions=tuple(
            RobotAction(kind="continuous", arguments={"values": [0] * 14}) for _ in range(50)
        ),
        provider="robodojo_openpi",
    )

    def infer(**kwargs):
        calls.append(kwargs)
        return native

    policy = SimpleNamespace(_ws=SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(robodojo_openpi, "connect_robodojo_policy", lambda **kwargs: policy)
    monkeypatch.setattr(
        robodojo_openpi, "RoboDojoOpenPIAdapter", lambda **kwargs: SimpleNamespace(infer=infer)
    )
    connection = _RoboDojoPolicyConnection(
        _robodojo_vla_options(dict(host="localhost", port=8000, checkpoint_sha256="a" * 64)),
        lambda ref: b"",
    )
    observation = PublicRobotObservation()
    try:
        result = connection.infer(observation=observation, prompt="build tower")
        assert result is native
        assert len(result.actions) == 50
        assert "replanning" not in result.metadata
        assert calls == [{"observation": observation, "prompt": "build tower"}]
    finally:
        connection.close()
        connection.close()
    assert closed == [True]
    with pytest.raises(RuntimeError, match="connection is closed"):
        connection.infer(observation=observation, prompt="build tower")
    assert len(calls) == 1
