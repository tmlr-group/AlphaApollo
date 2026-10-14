"""Native binding shares profile semantics while retaining acquisition ownership."""

from __future__ import annotations

import pytest

import alphaapollo.common.execution.workspace as workspace
import alphaapollo.common.generation.vla as vla
from alphaapollo.common.generation.vla import ROBOCASA_OPENPI_ADAPTER_IDENTITY
from alphaapollo.workflows._robotics import backends, methods
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows._robotics.resources import compose_robotics_evaluation_resources
from tests.workflows.test_robotics_resources import (
    _agent_raw_config,
    _CloseSpy,
    _healthy_policy_type,
    _raw_config,
)


@pytest.mark.parametrize("benchmark", ["libero", "robocasa"])
@pytest.mark.parametrize("deployment", [False, True])
@pytest.mark.parametrize("activate", [False, True])
def test_native_backend_binding_is_lazy_and_preserves_profile_identity_and_ownership(
    tmp_path, monkeypatch, benchmark, deployment, activate
):
    raw = _raw_config(tmp_path) if deployment else _agent_raw_config(tmp_path, ["finish"])
    raw["evaluation_profile"]["suites"].append(
        {"name": "suite_b", "task_count": 1, "policy_horizon": 37, "formal_score": False}
    )
    if benchmark == "robocasa":
        identity = ROBOCASA_OPENPI_ADAPTER_IDENTITY
        raw["evaluation_profile"].update(
            benchmark="robocasa",
            settling_steps=0,
            initial_state_selection="task_stream",
            prediction_horizon=identity.native_action_chunk_size,
        )
        raw["deployment"]["options"]["expected"].update(
            openpi_source_revision=identity.openpi_source_revision,
            policy_config=identity.policy_config,
            model_type=identity.model_type,
        )
    if not deployment:
        raw.pop("deployment")
    raw["environment"]["options"]["backend"] = {
        "type": benchmark,
        "options": {"environment_version": "test-environment-v1", "enable_depth": True},
    }
    config = parse_run_config(raw)
    events, policies, stores, backend_calls = [], [], [], []
    healthy_policy = _healthy_policy_type(policies)

    class Policy(healthy_policy):
        def __init__(self, **kwargs):
            events.append("policy")
            super().__init__(**kwargs)

        def close(self):
            events.append("close_policy")
            super().close()

    class Owned(_CloseSpy):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def close(self):
            events.append(f"close_{self.name}")
            super().close()

    artifact_store = workspace.ArtifactStore

    def build_store(root):
        events.append("store")
        value = artifact_store(root)
        stores.append(value)
        return value

    method, backend = Owned("method"), Owned("backend")

    def build_method(*args, **kwargs):
        events.append("method")
        assert (kwargs["adapter"] is not None) is deployment
        return method, {"driver": config.driver.type}

    def build_backend(resource, **kwargs):
        events.append("backend")
        backend_calls.append((resource, kwargs))
        return backend

    monkeypatch.setattr(vla, "OpenPIClientPolicy", Policy)
    monkeypatch.setattr(workspace, "ArtifactStore", build_store)
    monkeypatch.setattr(methods, "_build_evaluation_method", build_method)
    monkeypatch.setattr(backends, f"_{benchmark}_robot_backend", build_backend)

    resources = compose_robotics_evaluation_resources(config)
    assert events == (["policy", "store", "method"] if deployment else ["store", "method"])
    assert backend_calls == []
    expected_identity = {
        "type": benchmark,
        "benchmark_revision": "benchmark-1",
        "camera_height": 256,
        "camera_width": 256,
        "environment_version": "test-environment-v1",
        "enable_depth": True,
    }
    if benchmark == "libero":
        from alphaapollo.common.execution.robotics.backends.harness import REVISION

        expected_identity.update(
            native_horizon=39,  # max policy 37 + settling 1 + final step.
            adapter="harness",
            harness_revision=REVISION,
            diagnostic_only=False,
            assets_verified=False,
            verification_stage="reset",
        )
    elif deployment:
        from alphaapollo.common.execution.robotics.backends.harness import REVISION

        expected_identity.update(adapter="harness", harness_revision=REVISION, diagnostic_only=True)
    assert resources.backend_identity == expected_identity
    assert backend_calls == []  # Identity inspection must leave the simulator unacquired.
    if activate:
        assert resources.activate_backend() is backend
        assert resources.backend is backend
        expected_options = {
            "artifact_store": stores[0],
            "camera_height": 256,
            "camera_width": 256,
        }
        if benchmark == "libero":
            expected_options["native_horizon"] = 39
        assert backend_calls == [(config.environment.options["backend"], expected_options)]
    resources.close()
    resources.close()
    assert backend.close_calls == int(activate)
    assert method.close_calls == 1
    assert [policy.close_calls for policy in policies] == ([1] if deployment else [])
    closing = (["close_backend"] if activate else []) + ["close_method"]
    if deployment:
        closing.append("close_policy")
    assert events[-len(closing) :] == closing
    with pytest.raises(RuntimeError, match="resources are closed"):
        resources.activate_backend()
