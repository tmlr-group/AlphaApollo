"""Operator-owned RoboDojo policy identity, timeout and cleanup contracts."""

from types import SimpleNamespace

import pytest


def test_provider_forwards_startup_budget_and_closes_on_identity_failure(monkeypatch):
    from alphaapollo.common.generation.vla.adapters import robodojo_openpi
    from alphaapollo.workflows._robotics.providers import _robotics_vla_provider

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
            _robotics_vla_provider(
                dict(
                    type="robodojo_openpi",
                    options=dict(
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

    from alphaapollo.common.execution.robotics import PublicRobotObservation
    from alphaapollo.common.execution.tools.robotics.vla import VLARequest
    from alphaapollo.common.generation.vla.adapters import robodojo_openpi
    from alphaapollo.workflows._robotics.providers import _robotics_vla_provider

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
    provider = _robotics_vla_provider(
        dict(
            type="robodojo_openpi",
            options=dict(
                host="127.0.0.1",
                port=8000,
                checkpoint_sha256="a" * 64,
            ),
        ),
        load_artifact=lambda ref: b"",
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
    finally:
        provider.close()
