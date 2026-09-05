from __future__ import annotations

import json
import signal
import subprocess
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

import alphaapollo.common.generation.vla as vla_module
import alphaapollo.workflows.resources as resources_module
from alphaapollo.common.execution.robotics import PublicRobotObservation
from alphaapollo.common.execution.tools.robotics import VLARequest, VLAResult
from alphaapollo.common.generation.vla import LIBERO_OPENPI_ADAPTER_IDENTITY
from alphaapollo.reasoning.robotics import (
    PROFILE_OWNED_OPTION_KEYS,
    AgenticVLAProvider,
    RunScopedVLAAdapter,
)
from alphaapollo.reasoning.robotics.methods.agentic import EVALUATION_TOOL_IDS
from alphaapollo.reasoning.runtime.external.agents.pi import PiConfiguredDefaultIdentity
from alphaapollo.workflows.config import ConfigError, parse_run_config
from alphaapollo.workflows.records import RoboticsRunManifest
from alphaapollo.workflows.resources import compose_robotics_evaluation_resources


def test_profile_owned_option_keys_keep_reasoning_as_the_single_authority() -> None:
    assert resources_module.PROFILE_OWNED_OPTION_KEYS is PROFILE_OWNED_OPTION_KEYS


def _profile() -> dict[str, object]:
    return {
        "profile_id": "test_libero_openpi_v1",
        "authority_revision": "authority-1",
        "benchmark": "libero",
        "benchmark_revision": "benchmark-1",
        "rollouts_per_task": 1,
        "numpy_seed": 7,
        "simulator_seed": 11,
        "simulator_seed_scope": "task_environment",
        "camera_height": 256,
        "camera_width": 256,
        "settling_action": [0.0] * 7,
        "settling_steps": 1,
        "prediction_horizon": LIBERO_OPENPI_ADAPTER_IDENTITY.native_action_chunk_size,
        "replan_steps": 5,
        "invalid_episode_retries": 0,
        "initial_state_selection": "rollout_index_mod_available",
        "success_metric": "backend_task_success",
        "suites": [
            {
                "name": "suite_a",
                "task_count": 1,
                "policy_horizon": 10,
                "formal_score": True,
            }
        ],
    }


def _raw_config(
    tmp_path: Path,
    *,
    lifecycle: str = "external",
    api_key_env: str | None = None,
) -> dict[str, Any]:
    deployment_options: dict[str, Any] = {
        "lifecycle": lifecycle,
        "host": "private.openpi.example",
        "port": 54321,
        "startup_timeout_s": 1,
        "infer_timeout_s": 2,
        "expected": {
            "openpi_source_revision": (LIBERO_OPENPI_ADAPTER_IDENTITY.openpi_source_revision),
            "policy_config": LIBERO_OPENPI_ADAPTER_IDENTITY.policy_config,
            "checkpoint_identity": "public-checkpoint-id",
            "model_type": LIBERO_OPENPI_ADAPTER_IDENTITY.model_type,
        },
    }
    if api_key_env is not None:
        deployment_options["api_key_env"] = api_key_env
    if lifecycle == "managed":
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir(exist_ok=True)
        deployment_options.update(
            checkpoint=str(checkpoint),
            shutdown_timeout_s=1,
        )
    return {
        "version": 1,
        "workflow": None,
        "dataset": {"path": str(tmp_path / "unused.jsonl")},
        "runtimes": {},
        "verifiers": {},
        "environment": {
            "type": "robotics",
            "options": {
                "artifact_root": str(tmp_path / "artifacts"),
                "backend": {"type": "libero", "options": {}},
            },
        },
        "deployment": {"type": "openpi", "options": deployment_options},
        "driver": {"type": "direct", "options": {}},
        "output": {"directory": str(tmp_path / "output")},
        "execution": {
            "mode": "robotics_evaluation",
            "scope": "diagnostic",
            "run_id": "resource-test",
            "concurrency": 1,
            "resume": False,
            "coverage": {
                "suites": ["suite_a"],
                "tasks": "all",
                "rollouts": "all",
            },
        },
        "scoring": {"type": "robotics_episode"},
        "evaluation_profile": _profile(),
    }


class _CloseSpy:
    def __init__(self) -> None:
        self.close_calls = 0
        self.probe_calls = 0
        self.code_identity = {
            "launcher_content_sha256": "a" * 64,
            "server_content_sha256": "b" * 64,
        }

    def raise_if_exited(self) -> None:
        self.probe_calls += 1

    def close(self) -> None:
        self.close_calls += 1


class _ProcessHandle:
    def __init__(
        self,
        *,
        returncode: int | None = None,
        wait_results: list[int | BaseException] | None = None,
    ) -> None:
        self.returncode = returncode
        self.wait_results = list(wait_results or [])
        self.wait_timeouts: list[float] = []

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, *, timeout: float) -> int:
        self.wait_timeouts.append(timeout)
        result = self.wait_results.pop(0)
        if isinstance(result, BaseException):
            raise result
        self.returncode = result
        return result


def _healthy_policy_type(instances: list[Any]) -> type[Any]:
    class _HealthyPolicy:
        def __init__(
            self,
            *,
            host: str,
            port: int,
            api_key: str | None,
            expected: Mapping[str, Any],
            startup_timeout_s: float,
            infer_timeout_s: float,
            startup_probe: object | None = None,
            accepted_source_revisions: object | None = None,
        ) -> None:
            # Replay the real pre-network gate so compose tests are also
            # wiring tests: a benchmark whose adapter pin the client would
            # refuse (the PR #434 review deadlock) fails here, not in prod.
            from alphaapollo.common.generation.vla.openpi import _validate_expected_identity

            _validate_expected_identity(
                expected, accepted_source_revisions=accepted_source_revisions
            )
            if startup_probe is not None:
                assert callable(startup_probe)
                startup_probe()
            self.host = host
            self.port = port
            self.api_key = api_key
            self.startup_timeout_s = startup_timeout_s
            self.infer_timeout_s = infer_timeout_s
            self.accepted_source_revisions = accepted_source_revisions
            self.close_calls = 0
            observed = dict(expected)
            observed["checkpoint_identity_verified"] = False
            self.provenance = {
                "expected": dict(expected),
                "server_reported": {"alphaapollo": observed},
                "endpoint": f"ws://{host}:{port}",
                "client": "test.OpenPIClientPolicy",
            }
            instances.append(self)

        def infer(self, _inputs: Mapping[str, Any]) -> Mapping[str, Any]:
            raise AssertionError("resource lifecycle tests must not infer")

        def close(self) -> None:
            self.close_calls += 1

    return _HealthyPolicy


def _install_healthy_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> list[Any]:
    instances: list[Any] = []
    monkeypatch.setattr(
        vla_module,
        "OpenPIClientPolicy",
        _healthy_policy_type(instances),
    )
    return instances


def test_static_preflight_fails_before_any_resource_constructor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _raw_config(tmp_path, lifecycle="managed")
    raw["execution"]["concurrency"] = 2
    config = parse_run_config(raw)
    constructions: list[str] = []

    monkeypatch.setattr(
        resources_module,
        "_start_managed_openpi",
        lambda _deployment: constructions.append("process"),
    )
    monkeypatch.setattr(
        resources_module,
        "_libero_robot_backend",
        lambda *args, **kwargs: constructions.append("backend"),
    )

    with pytest.raises(ConfigError, match="execution.concurrency=1"):
        compose_robotics_evaluation_resources(config)

    assert constructions == []


@pytest.mark.parametrize("lifecycle", ["managed", "external"])
@pytest.mark.parametrize(
    "checkpoint_identity",
    [
        "gs://private-bucket/checkpoint",
        "file:///private/checkpoint",
        "/private/checkpoint",
        "C:/private/checkpoint",
    ],
)
def test_checkpoint_identity_location_fails_before_resource_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lifecycle: str,
    checkpoint_identity: str,
) -> None:
    raw = _raw_config(tmp_path, lifecycle=lifecycle)
    raw["deployment"]["options"]["expected"]["checkpoint_identity"] = checkpoint_identity
    constructions: list[str] = []
    monkeypatch.setattr(
        resources_module,
        "_start_managed_openpi",
        lambda _deployment: constructions.append("process"),
    )
    monkeypatch.setattr(
        vla_module,
        "OpenPIClientPolicy",
        lambda **_kwargs: constructions.append("policy"),
    )

    with pytest.raises(
        ConfigError,
        match=r"deployment\.options\.expected\.checkpoint_identity",
    ):
        compose_robotics_evaluation_resources(parse_run_config(raw))

    assert constructions == []


def test_hierarchical_public_checkpoint_identity_is_location_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _raw_config(tmp_path, lifecycle="external")
    raw["deployment"]["options"]["expected"]["checkpoint_identity"] = "openpi-assets/pi05_libero"
    policies = _install_healthy_policy(monkeypatch)

    with compose_robotics_evaluation_resources(parse_run_config(raw)) as resources:
        assert resources.deployment_identity["expected"]["checkpoint_identity"] == (
            "openpi-assets/pi05_libero"
        )

    assert len(policies) == 1


def test_real_libero_invalid_retry_fails_before_resource_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _raw_config(tmp_path, lifecycle="managed")
    raw["evaluation_profile"]["invalid_episode_retries"] = 1
    constructions: list[str] = []
    monkeypatch.setattr(
        resources_module,
        "_start_managed_openpi",
        lambda _deployment: constructions.append("process"),
    )

    with pytest.raises(ConfigError, match="invalid_episode_retries=0"):
        compose_robotics_evaluation_resources(parse_run_config(raw))

    assert constructions == []


def test_formal_profile_without_a_formal_suite_fails_before_resource_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _raw_config(tmp_path, lifecycle="managed")
    raw["execution"]["scope"] = "formal"
    raw["evaluation_profile"]["suites"][0]["formal_score"] = False
    config = parse_run_config(raw)
    constructions: list[str] = []

    monkeypatch.setattr(
        resources_module,
        "_start_managed_openpi",
        lambda _deployment: constructions.append("process"),
    )
    monkeypatch.setattr(
        vla_module,
        "OpenPIClientPolicy",
        lambda **_kwargs: constructions.append("policy"),
    )
    monkeypatch.setattr(
        resources_module,
        "_libero_robot_backend",
        lambda *args, **kwargs: constructions.append("backend"),
    )

    with pytest.raises(ConfigError, match="at least one Profile Suite"):
        compose_robotics_evaluation_resources(config)

    assert constructions == []


def test_formal_coverage_excludes_non_scoring_profile_suites(tmp_path: Path) -> None:
    raw = _raw_config(tmp_path)
    raw["execution"]["scope"] = "formal"
    raw["evaluation_profile"]["suites"].append(
        {
            "name": "suite_diagnostic",
            "task_count": 90,
            "policy_horizon": 400,
            "formal_score": False,
        }
    )
    config = parse_run_config(raw)

    resources_module.validate_composition_config(config)

    raw["execution"]["coverage"]["suites"] = ["suite_a", "suite_diagnostic"]
    with pytest.raises(ConfigError, match="complete formal Profile Suite"):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_external_deployment_never_starts_or_signals_a_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policies = _install_healthy_policy(monkeypatch)
    process_effects: list[str] = []
    monkeypatch.setattr(
        resources_module.subprocess,
        "Popen",
        lambda *args, **kwargs: process_effects.append("spawn"),
    )
    monkeypatch.setattr(
        resources_module,
        "signal_process_group",
        lambda *args, **kwargs: process_effects.append("signal"),
    )

    resources = compose_robotics_evaluation_resources(
        parse_run_config(_raw_config(tmp_path, lifecycle="external"))
    )
    resources.close()

    assert process_effects == []
    assert len(policies) == 1
    assert policies[0].close_calls == 1


def test_managed_launcher_uses_fixed_argv_and_owns_a_new_process_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ProcessHandle(returncode=None)
    calls: list[tuple[list[str], dict[str, object]]] = []

    def popen(args: list[str], **kwargs: object) -> _ProcessHandle:
        calls.append((args, kwargs))
        return process

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    deployment = resources_module._OpenPIDeploymentSpec(
        lifecycle="managed",
        host="127.0.0.1",
        port=8123,
        startup_timeout_s=5,
        infer_timeout_s=2,
        expected={"checkpoint_identity": "public-checkpoint"},
        checkpoint=str(checkpoint),
        shutdown_timeout_s=3,
    )
    code_identity = {
        "launcher_content_sha256": "a" * 64,
        "runtime_content_sha256": "b" * 64,
        "server_content_sha256": "c" * 64,
    }
    monkeypatch.setattr(resources_module, "_require_port_available", lambda *_args: None)
    monkeypatch.setattr(
        resources_module,
        "_managed_openpi_code_identity",
        lambda: code_identity,
    )
    monkeypatch.setattr(resources_module.subprocess, "Popen", popen)

    owned = resources_module._start_managed_openpi(deployment)

    assert owned is not None
    assert owned.process is process
    assert owned.code_identity == code_identity
    assert calls == [
        (
            [
                str(resources_module._MANAGED_OPENPI_LAUNCHER),
                "--checkpoint",
                str(checkpoint),
                "--checkpoint-identity",
                "public-checkpoint",
                "--host",
                "127.0.0.1",
                "--port",
                "8123",
            ],
            {"start_new_session": True},
        )
    ]


def test_managed_process_close_is_graceful_idempotent_and_group_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ProcessHandle(wait_results=[0])
    signals: list[tuple[object, signal.Signals]] = []
    monkeypatch.setattr(
        resources_module,
        "signal_process_group",
        lambda handle, sent: signals.append((handle, sent)),
    )
    owned = resources_module._ManagedOpenPIProcess(
        process=process,  # type: ignore[arg-type]
        shutdown_timeout_s=3,
        code_identity={},
    )

    owned.close()
    owned.close()

    assert signals == [(process, signal.SIGTERM)]
    assert process.wait_timeouts == [3]


def test_managed_process_close_does_not_signal_an_already_exited_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ProcessHandle(returncode=7)
    signals: list[tuple[object, signal.Signals]] = []
    monkeypatch.setattr(
        resources_module,
        "signal_process_group",
        lambda handle, sent: signals.append((handle, sent)),
    )
    owned = resources_module._ManagedOpenPIProcess(
        process=process,  # type: ignore[arg-type]
        shutdown_timeout_s=3,
        code_identity={},
    )

    owned.close()

    assert signals == []
    assert process.wait_timeouts == []


def test_managed_process_close_escalates_to_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ProcessHandle(wait_results=[subprocess.TimeoutExpired("openpi", 3), -signal.SIGKILL])
    signals: list[tuple[object, signal.Signals]] = []
    monkeypatch.setattr(
        resources_module,
        "signal_process_group",
        lambda handle, sent: signals.append((handle, sent)),
    )
    owned = resources_module._ManagedOpenPIProcess(
        process=process,  # type: ignore[arg-type]
        shutdown_timeout_s=3,
        code_identity={},
    )

    owned.close()

    assert signals == [
        (process, signal.SIGTERM),
        (process, signal.SIGKILL),
    ]
    assert process.wait_timeouts == [3, 3]


def test_managed_process_close_reports_a_second_shutdown_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ProcessHandle(
        wait_results=[
            subprocess.TimeoutExpired("openpi", 3),
            subprocess.TimeoutExpired("openpi", 3),
        ]
    )
    signals: list[tuple[object, signal.Signals]] = []
    monkeypatch.setattr(
        resources_module,
        "signal_process_group",
        lambda handle, sent: signals.append((handle, sent)),
    )
    owned = resources_module._ManagedOpenPIProcess(
        process=process,  # type: ignore[arg-type]
        shutdown_timeout_s=3,
        code_identity={},
    )

    with pytest.raises(RuntimeError, match="did not stop after SIGKILL"):
        owned.close()
    owned.close()

    assert signals == [
        (process, signal.SIGTERM),
        (process, signal.SIGKILL),
    ]
    assert process.wait_timeouts == [3, 3]


def test_managed_code_identity_covers_every_fixed_service_file() -> None:
    identity = resources_module._managed_openpi_code_identity()

    assert set(identity) == {
        "launcher_content_sha256",
        "runtime_content_sha256",
        "server_content_sha256",
    }
    assert all(len(digest) == 64 for digest in identity.values())


def test_managed_startup_failure_rolls_back_the_owned_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CloseSpy()
    monkeypatch.setattr(
        resources_module,
        "_start_managed_openpi",
        lambda _deployment: process,
    )

    class _StartupFailurePolicy:
        def __init__(self, **_kwargs: object) -> None:
            raise TimeoutError("OpenPI server did not become ready")

    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", _StartupFailurePolicy)

    with pytest.raises(TimeoutError, match="did not become ready"):
        compose_robotics_evaluation_resources(
            parse_run_config(_raw_config(tmp_path, lifecycle="managed"))
        )

    assert process.close_calls == 1


def test_managed_process_exit_aborts_readiness_and_rolls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CloseSpy()

    def exited() -> None:
        process.probe_calls += 1
        raise RuntimeError("managed OpenPI process exited before readiness (exit code 17)")

    process.raise_if_exited = exited  # type: ignore[method-assign]
    policies: list[Any] = []
    monkeypatch.setattr(resources_module, "_start_managed_openpi", lambda _deployment: process)
    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", _healthy_policy_type(policies))

    with pytest.raises(RuntimeError, match="exit code 17"):
        compose_robotics_evaluation_resources(
            parse_run_config(_raw_config(tmp_path, lifecycle="managed"))
        )

    assert process.probe_calls == 1
    assert process.close_calls == 1
    assert policies == []


def test_managed_handshake_failure_rolls_back_policy_and_owned_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CloseSpy()
    policies: list[Any] = []
    healthy_type = _healthy_policy_type(policies)

    class _InvalidHandshakePolicy(healthy_type):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)
            self.provenance = {
                "expected": dict(self.provenance["expected"]),
                "server_reported": {},
                "client": "test.OpenPIClientPolicy",
            }

    monkeypatch.setattr(
        resources_module,
        "_start_managed_openpi",
        lambda _deployment: process,
    )
    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", _InvalidHandshakePolicy)

    with pytest.raises(ValueError, match="server_reported.alphaapollo"):
        compose_robotics_evaluation_resources(
            parse_run_config(_raw_config(tmp_path, lifecycle="managed"))
        )

    assert process.close_calls == 1
    assert len(policies) == 1
    assert policies[0].close_calls == 1


def test_managed_deployment_identity_binds_launcher_and_server_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CloseSpy()
    policies: list[Any] = []
    monkeypatch.setattr(resources_module, "_start_managed_openpi", lambda _deployment: process)
    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", _healthy_policy_type(policies))

    with compose_robotics_evaluation_resources(
        parse_run_config(_raw_config(tmp_path, lifecycle="managed"))
    ) as resources:
        assert resources.deployment_identity["managed_service_code"] == process.code_identity

    assert process.probe_calls == 1
    assert process.close_calls == 1
    assert policies[0].close_calls == 1


def test_method_identity_is_derived_and_omits_endpoint_and_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _raw_config(
        tmp_path,
        lifecycle="external",
        api_key_env="OPENPI_RESOURCE_TEST_KEY",
    )
    raw["driver"]["options"]["identity"] = "user-spoofed-method"
    with pytest.raises(ConfigError, match=r"driver.options.*identity"):
        compose_robotics_evaluation_resources(parse_run_config(raw))

    raw["driver"]["options"] = {}
    secret = "secret-api-key-value"
    monkeypatch.setenv("OPENPI_RESOURCE_TEST_KEY", secret)
    policies = _install_healthy_policy(monkeypatch)

    with compose_robotics_evaluation_resources(parse_run_config(raw)) as resources:
        assert resources.evaluation_method is resources.driver
        persisted_identity = json.dumps(
            {
                "method": resources.method,
                "adapter": resources.adapter_identity,
                "deployment": resources.deployment_identity,
                "backend": resources.backend_identity,
            },
            sort_keys=True,
        )

        assert resources.method == {"driver": "direct"}
        assert "user-spoofed-method" not in persisted_identity
        assert "private.openpi.example" not in persisted_identity
        assert "54321" not in persisted_identity
        assert secret not in persisted_identity
        assert policies[0].api_key == secret


def test_inference_timeout_is_bound_into_the_manifest_method_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_healthy_policy(monkeypatch)

    manifests: list[RoboticsRunManifest] = []
    for timeout in (1, 120):
        raw = _raw_config(tmp_path, lifecycle="external")
        raw["deployment"]["options"]["infer_timeout_s"] = timeout
        with compose_robotics_evaluation_resources(parse_run_config(raw)) as resources:
            normalized_timeout = resources.deployment_identity["infer_timeout_s"]
            assert type(normalized_timeout) is float
            assert normalized_timeout == float(timeout)
            manifests.append(
                RoboticsRunManifest(
                    requested_scope="diagnostic",
                    profile={"digest": "a" * 64},
                    dataset={"digest": "b" * 64},
                    evaluator={"revision": "evaluator-1"},
                    schedule={"digest": "c" * 64, "episode_count": 1},
                    adapter=resources.adapter_identity,
                    deployment=resources.deployment_identity,
                    backend=resources.backend_identity,
                    method=resources.method,
                )
            )

    assert manifests[0].method_identity != manifests[1].method_identity
    assert manifests[0].digest != manifests[1].digest


def test_backend_is_constructed_only_after_manifest_identity_is_resolved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_healthy_policy(monkeypatch)
    constructed: list[_CloseSpy] = []

    def build_backend(*_args: object, **_kwargs: object) -> _CloseSpy:
        backend = _CloseSpy()
        constructed.append(backend)
        return backend

    monkeypatch.setattr(resources_module, "_libero_robot_backend", build_backend)
    resources = compose_robotics_evaluation_resources(
        parse_run_config(_raw_config(tmp_path, lifecycle="external"))
    )

    assert constructed == []
    manifest = RoboticsRunManifest(
        requested_scope="diagnostic",
        profile={"digest": "a" * 64},
        dataset={"digest": "b" * 64},
        evaluator={"revision": "evaluator-1"},
        schedule={"digest": "c" * 64, "episode_count": 1},
        adapter=resources.adapter_identity,
        deployment=resources.deployment_identity,
        backend=resources.backend_identity,
        method=resources.method,
    )
    assert len(manifest.method_identity) == 64
    assert constructed == []

    backend = resources.activate_backend()

    assert constructed == [backend]
    assert resources.activate_backend() is backend
    resources.close()
    assert constructed[0].close_calls == 1


def test_timeout_quarantines_the_run_scoped_adapter_across_episodes() -> None:
    release = threading.Event()

    class _BlockingAdapter:
        calls = 0

        def infer(self, *, observation: object, prompt: str) -> VLAResult:
            del observation, prompt
            self.calls += 1
            release.wait(timeout=1.0)
            return VLAResult(
                actions=(),
                provider="openpi",
                model="pi05",
            )

    underlying = _BlockingAdapter()
    adapter = RunScopedVLAAdapter(
        underlying,
        close_policy=release.set,
    )
    request = VLARequest(
        instruction="move",
        observation=PublicRobotObservation(),
        max_actions=5,
        timeout_s=0.01,
    )
    first = AgenticVLAProvider(
        adapter=adapter,
        prediction_horizon=10,
        replan_steps=5,
        poison=adapter.quarantine,
    )

    with pytest.raises(TimeoutError, match="no retry"):
        first.predict(request)
    assert isinstance(adapter.fatal_error, TimeoutError)

    second = AgenticVLAProvider(
        adapter=adapter,
        prediction_horizon=10,
        replan_steps=5,
    )
    with pytest.raises(RuntimeError, match="permanently unavailable"):
        second.predict(
            VLARequest(
                instruction="move",
                observation=PublicRobotObservation(),
                max_actions=5,
            )
        )
    assert underlying.calls == 1


_PERCEPTION_RESOURCE = {
    "type": "mcp",
    "options": {
        "endpoint": "http://127.0.0.1:8003/mcp",
        "provider": "sam3",
        "model": "facebook/sam3",
    },
}
_MISSING = object()


def _agent_raw_config(
    tmp_path: Path,
    tools: list[str],
    *,
    perception: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw = _raw_config(tmp_path)
    driver_options: dict[str, Any] = {
        "runtime": "robot_agent",
        "system_prompt": "Control the robot.",
    }
    if perception is not None:
        driver_options["perception"] = perception
    raw["driver"] = {"type": "agent", "options": driver_options}
    raw["runtimes"] = {
        "robot_agent": {
            "type": "alphaapollo",
            "options": {
                "backend": {
                    "type": "openai_compatible",
                    "options": {"base_url": "http://127.0.0.1:9/v1"},
                },
                "model": "served-model",
                "tools": tools,
                "sampling": {"provider_options": {}},
            },
        }
    }
    return raw


def _configured_default_pi_raw_config(tmp_path: Path) -> dict[str, Any]:
    raw = _agent_raw_config(tmp_path, ["vla_act", "finish"])
    raw["driver"]["options"]["max_vla_actions"] = 25
    raw["runtimes"]["robot_agent"] = {
        "type": "external",
        "options": {
            "agent": "pi",
            "model": "pi-configured-default",
            "concurrency": 1,
            "tools": ["vla_act", "finish"],
            "session": {
                "configured_default": True,
                "image_history_messages": 2,
                "timeout_s": 900,
            },
        },
    }
    raw["execution"]["coverage"].update(
        tasks=["suite_a:0:task_0"],
        rollouts=[0],
    )
    return raw


def _reviewed_codex_raw_config(
    tmp_path: Path,
    *,
    auth_mode: str = "api_key",
) -> dict[str, Any]:
    perception = {
        "type": "mcp",
        "options": {
            "endpoint": "http://127.0.0.1:8003/mcp",
            "provider": "sam3-hf",
            "model": "facebook/sam3",
            "timeout_s": 30,
        },
    }
    raw = _agent_raw_config(tmp_path, list(EVALUATION_TOOL_IDS), perception=perception)
    raw["driver"]["options"].update(
        max_turns=60,
        max_vla_actions=25,
        tool_timeout_s=720,
    )
    if auth_mode == "api_key":
        provider = {
            "base_url": "https://provider.example/v1",
            "api_key_env": "CODEX_API_KEY",
            "endpoint_identity": "openai-responses-v1",
            "request_timeout_s": 300,
        }
    else:
        provider = {
            "credential_source": "codex_auth_file",
            "auth_file": str(tmp_path / "codex-auth.json"),
            "endpoint_identity": "chatgpt-codex-responses-v1",
            "request_timeout_s": 300,
        }
    raw["runtimes"]["robot_agent"] = {
        "type": "external",
        "options": {
            "agent": "codex",
            "model": "gpt-5.6-luna",
            "concurrency": 1,
            "post_termination_grace_s": 30,
            "tools": list(EVALUATION_TOOL_IDS),
            "launcher": {
                "type": "bubblewrap",
                "options": {
                    "bwrap": "bwrap",
                    "network": "none",
                    "max_output_bytes": 64 * 1024 * 1024,
                },
            },
            "session": {
                "profile": "mcp-only-app-server-v1",
                "auth_mode": auth_mode,
                "timeout_s": 900,
                "reasoning_effort": "low",
                "release_manifest": str(tmp_path / "codex-release.json"),
                "release_root": str(tmp_path / "codex-release"),
                "provider": provider,
            },
        },
    }
    return raw


_CODEX_PREFLIGHT_IDENTITY = {
    "launcher": {
        "type": "bubblewrap",
        "version": "0.12.0",
        "executable_sha256": "0" * 64,
        "network": "none",
        "nested_user_namespaces": False,
        "empty_home": True,
        "workspace_policy": "fresh-episode-only",
        "max_output_bytes": 64 * 1024 * 1024,
        "provider_credential_in_sandbox": False,
    },
    "release": {
        "manifest_sha256": "1" * 64,
        "upstream_version": "0.151.0-alpha.7.2",
        "upstream_revision": "2" * 40,
        "upstream_source_sha256": "3" * 64,
        "patch_identity": "alphaapollo-mcp-only-v1",
        "patch_sha256": "4" * 64,
        "entrypoint": {
            "alphaapollo_revision": "a" * 40,
            "source_sha256": {
                "relay": "b" * 64,
                "supervisor": "c" * 64,
                "launcher": "d" * 64,
            },
            "staticx": {
                "version": "0.14.2",
                "revision": "e" * 40,
                "source_sha256": "f" * 64,
                "patch_identity": "alphaapollo-staticx-sealed-fd-v1",
                "patch_sha256": "0" * 64,
                "patched_wheel_sha256": "1" * 64,
            },
        },
        "platform": {"os": "linux", "architecture": "x86_64", "libc": "glibc"},
        "artifacts": {
            role: {"sha256": digest * 64, "mode": "0755"}
            for role, digest in (("codex", "5"), ("relay", "6"), ("supervisor", "7"))
        },
        "expected_version": "0.151.0-alpha.7.2",
        "expected_user_agent": "codex_cli_rs/0.151.0-alpha.7.2",
        "verification": {
            "closed_manifest": True,
            "artifact_sha256": True,
            "artifact_mode": True,
            "immutable_artifact_snapshot": True,
            "entrypoint_provenance_schema": True,
            "platform": True,
            "pinned_file_descriptors": True,
        },
    },
}


def _disable_codex_constructor_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEX_API_KEY", "host-only-test-secret")
    monkeypatch.setattr(resources_module, "_probe_external_session", lambda *_args, **_kwargs: None)


def _record_subscription_auth_probe(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    from alphaapollo.reasoning.runtime.external.agents._codex import subscription

    calls: list[Path] = []
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setattr(
        subscription,
        "probe_subscription_auth_file",
        lambda auth_file: calls.append(Path(auth_file)),
    )
    monkeypatch.setattr(resources_module, "_probe_external_session", lambda *_args, **_kwargs: None)
    return calls


def test_shipped_codex_auth_leaves_select_exact_explicit_modes() -> None:
    config_dir = Path(__file__).resolve().parents[2] / "examples" / "robotics" / "configs" / "runs"
    api_key = yaml.safe_load((config_dir / "libero_openpi_pi05_codex_agentic.yaml").read_text())[
        "runtimes"
    ]["robot_agent"]["options"]["session"]
    subscription = yaml.safe_load(
        (config_dir / "libero_openpi_pi05_codex_agentic_subscription.yaml").read_text()
    )["runtimes"]["robot_agent"]["options"]["session"]

    assert api_key["auth_mode"] == "api_key"
    assert api_key["provider"] == {
        "base_url": "${oc.env:ALPHAAPOLLO_CODEX_PROVIDER_BASE_URL}",
        "api_key_env": "CODEX_API_KEY",
        "endpoint_identity": "openai-responses-v1",
        "request_timeout_s": 300,
    }
    assert subscription["auth_mode"] == "subscription"
    assert subscription["provider"] == {
        "credential_source": "codex_auth_file",
        "auth_file": "${oc.env:ALPHAAPOLLO_CODEX_AUTH_FILE}",
        "endpoint_identity": "chatgpt-codex-responses-v1",
        "request_timeout_s": 300,
    }


def test_reviewed_codex_subscription_probes_only_the_selected_host_auth_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _record_subscription_auth_probe(monkeypatch)

    resources_module.validate_composition_config(
        parse_run_config(_reviewed_codex_raw_config(tmp_path, auth_mode="subscription"))
    )

    assert calls == [tmp_path / "codex-auth.json"]


@pytest.mark.parametrize(
    "auth_mode",
    ["chatgpt_subscription", "chatgptAuthTokens", "API_KEY", "", []],
)
def test_reviewed_codex_rejects_every_non_public_auth_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    auth_mode: object,
) -> None:
    _disable_codex_constructor_probe(monkeypatch)
    raw = _reviewed_codex_raw_config(tmp_path)
    raw["runtimes"]["robot_agent"]["options"]["session"]["auth_mode"] = auth_mode

    with pytest.raises(ConfigError, match="auth_mode to be exactly"):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_reviewed_codex_requires_auth_mode_instead_of_inferring_from_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_codex_constructor_probe(monkeypatch)
    raw = _reviewed_codex_raw_config(tmp_path)
    del raw["runtimes"]["robot_agent"]["options"]["session"]["auth_mode"]

    with pytest.raises(ConfigError, match="missing required keys: \\['auth_mode'\\]"):
        resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("auth_mode", ["api_key", "subscription"])
def test_reviewed_codex_never_falls_back_to_the_other_mode_provider_shape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    auth_mode: str,
) -> None:
    _disable_codex_constructor_probe(monkeypatch)
    other_mode = "subscription" if auth_mode == "api_key" else "api_key"
    raw = _reviewed_codex_raw_config(tmp_path, auth_mode=auth_mode)
    raw["runtimes"]["robot_agent"]["options"]["session"]["provider"] = _reviewed_codex_raw_config(
        tmp_path, auth_mode=other_mode
    )["runtimes"]["robot_agent"]["options"]["session"]["provider"]

    with pytest.raises(ConfigError, match="contains unknown keys"):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_reviewed_codex_subscription_rejects_an_unsafe_auth_file_before_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphaapollo.reasoning.runtime.external.agents._codex import subscription

    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def reject(_auth_file: Path) -> None:
        raise subscription.SubscriptionCredentialError("unsafe fixture path")

    monkeypatch.setattr(subscription, "probe_subscription_auth_file", reject)

    with pytest.raises(ConfigError, match="could not validate its secure host auth file") as error:
        resources_module.validate_composition_config(
            parse_run_config(_reviewed_codex_raw_config(tmp_path, auth_mode="subscription"))
        )

    assert str(tmp_path) not in str(error.value)


def test_reviewed_codex_config_uses_one_strict_task_socket_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_codex_constructor_probe(monkeypatch)
    config = parse_run_config(_reviewed_codex_raw_config(tmp_path))

    resources_module.validate_composition_config(config)
    runtime = resources_module._build_external_runtime(
        config.runtimes["robot_agent"],
        dict(config.runtimes["robot_agent"].options),
        EVALUATION_TOOL_IDS,
        environment_factory=lambda _task: object(),
        runner=resources_module._build_external_cli_runner(
            dict(config.runtimes["robot_agent"].options)["launcher"],
            where="runtimes.robot_agent.options.launcher",
        ),
        where="runtimes.robot_agent",
    )
    try:
        assert runtime._environment_capability_transport == "mcp_task_socket"
        assert runtime._environment_tool_ids == EVALUATION_TOOL_IDS
        assert runtime._environment_task_socket_public_path == Path(
            "/workspace/.alphaapollo-task.sock"
        )
    finally:
        runtime.close()


def test_reviewed_codex_runtime_pins_the_preflight_manifest_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphaapollo.reasoning.runtime import external as external_registry

    _disable_codex_constructor_probe(monkeypatch)
    config = parse_run_config(_reviewed_codex_raw_config(tmp_path))
    resource = config.runtimes["robot_agent"]
    options = dict(resource.options)
    captured: list[dict[str, Any]] = []

    def recording_session_factory(
        agent: str,
        session_options: Mapping[str, Any],
        *,
        runner: object,
    ) -> Any:
        assert agent == "codex"
        assert runner is not None
        captured.append(dict(session_options))
        return lambda: object()

    monkeypatch.setattr(external_registry, "session_factory", recording_session_factory)
    runtime = resources_module._build_external_runtime(
        resource,
        options,
        EVALUATION_TOOL_IDS,
        environment_factory=lambda _task: object(),
        runner=resources_module._build_external_cli_runner(
            options["launcher"],
            where="runtimes.robot_agent.options.launcher",
        ),
        session_overrides={
            "expected_manifest_sha256": "a" * 64,
            "expected_launcher_version": "0.12.0",
            "expected_launcher_sha256": "b" * 64,
        },
        where="runtimes.robot_agent",
    )
    try:
        assert captured[0]["expected_manifest_sha256"] == "a" * 64
        assert captured[0]["expected_launcher_version"] == "0.12.0"
        assert captured[0]["expected_launcher_sha256"] == "b" * 64
        assert "expected_manifest_sha256" not in resource.options["session"]
        assert "expected_launcher_version" not in resource.options["session"]
        assert "expected_launcher_sha256" not in resource.options["session"]
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"]["launcher"]["options"].update(
                network="host"
            ),
            "network='none'",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"]["launcher"]["options"].update(
                pass_env=["CODEX_API_KEY"]
            ),
            "pass_env cannot include",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"]["session"].update(
                profile="legacy"
            ),
            "session.profile",
        ),
        (
            lambda raw: raw["driver"]["options"].update(max_turns=59),
            "max_turns=60",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(
                tools=list(reversed(EVALUATION_TOOL_IDS))
            ),
            "exactly match",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"]["session"]["provider"].update(
                request_timeout_s=301
            ),
            "request_timeout_s must be 300",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(agent="claude_code"),
            "requires the reviewed agent 'codex'",
        ),
    ],
)
def test_reviewed_codex_config_fails_closed_on_condition_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: Any,
    match: str,
) -> None:
    _disable_codex_constructor_probe(monkeypatch)
    raw = _reviewed_codex_raw_config(tmp_path)
    mutation(raw)

    with pytest.raises(ConfigError, match=match):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_reviewed_codex_preflight_fails_before_openpi_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_codex_constructor_probe(monkeypatch)
    started = False

    def fail_preflight(*_args: object, **_kwargs: object) -> dict[str, Any]:
        raise ConfigError("reviewed release rejected")

    def start_openpi(_deployment: object) -> object:
        nonlocal started
        started = True
        raise AssertionError("OpenPI must not start before Codex preflight")

    monkeypatch.setattr(resources_module, "_preflight_codex_robotics_runtime", fail_preflight)
    monkeypatch.setattr(resources_module, "_start_managed_openpi", start_openpi)

    with pytest.raises(ConfigError, match="reviewed release rejected"):
        compose_robotics_evaluation_resources(
            parse_run_config(_reviewed_codex_raw_config(tmp_path))
        )

    assert started is False


@pytest.mark.parametrize(
    ("auth_mode", "codex_auth_protocol", "endpoint_identity"),
    [
        ("api_key", None, "openai-responses-v1"),
        ("subscription", "chatgptAuthTokens", "chatgpt-codex-responses-v1"),
    ],
)
def test_reviewed_codex_manifest_identity_is_verified_and_location_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    auth_mode: str,
    codex_auth_protocol: str | None,
    endpoint_identity: str,
) -> None:
    class _PerceptionSpy(_CloseSpy):
        def inspect(self, _request: object) -> object:
            raise AssertionError("manifest composition must not call perception")

    if auth_mode == "api_key":
        _disable_codex_constructor_probe(monkeypatch)
    else:
        _record_subscription_auth_probe(monkeypatch)
    _install_healthy_policy(monkeypatch)
    monkeypatch.setattr(
        resources_module,
        "_preflight_codex_robotics_runtime",
        lambda *_args, **_kwargs: _CODEX_PREFLIGHT_IDENTITY,
    )
    monkeypatch.setattr(
        resources_module,
        "_robotics_perception_provider",
        lambda *_args, **_kwargs: _PerceptionSpy(),
    )

    with compose_robotics_evaluation_resources(
        parse_run_config(_reviewed_codex_raw_config(tmp_path, auth_mode=auth_mode))
    ) as resources:
        method = resources.method
        encoded = json.dumps(method, sort_keys=True)
        assert method["agent"] == "codex"
        assert method["runner"] == "codex_app_server"
        assert method["max_turns"] == 60
        assert method["tools"] == list(EVALUATION_TOOL_IDS)
        assert len(method["tool_schema_sha256"]) == 64
        assert (
            method["generation_backend"]["config"]["mcp_schema_sha256"]
            == method["tool_schema_sha256"]
        )
        assert method["identity_verified"] is True
        assert method["generation_backend"]["config"]["launcher"]["network"] == "none"
        assert method["release_manifest_sha256"] == "1" * 64
        assert method["auth_mode"] == auth_mode
        assert method["generation_backend"]["config"]["auth_mode"] == auth_mode
        assert (
            method["generation_backend"]["config"]["provider"]["endpoint_identity"]
            == endpoint_identity
        )
        if codex_auth_protocol is None:
            assert "codex_auth_protocol" not in method
            assert "codex_auth_protocol" not in method["generation_backend"]["config"]
        else:
            assert method["codex_auth_protocol"] == codex_auth_protocol
            assert (
                method["generation_backend"]["config"]["codex_auth_protocol"] == codex_auth_protocol
            )
        assert "provider.example" not in encoded
        assert "host-only-test-secret" not in encoded
        assert str(tmp_path) not in encoded

        RoboticsRunManifest(
            requested_scope="diagnostic",
            profile={"digest": "a" * 64},
            dataset={"digest": "b" * 64},
            evaluator={"revision": "evaluator-1"},
            schedule={"digest": "c" * 64, "episode_count": 1},
            adapter=resources.adapter_identity,
            deployment=resources.deployment_identity,
            backend=resources.backend_identity,
            method=method,
        )


def test_external_pi_driver_composes_the_issue_374_configured_default(
    tmp_path: Path,
) -> None:
    raw = _configured_default_pi_raw_config(tmp_path)
    config = parse_run_config(raw)

    resources_module.validate_composition_config(config)

    runtime = config.runtimes["robot_agent"]
    options = resources_module._external_session_options(
        runtime,
        ("vla_act", "finish"),
        where="runtimes.robot_agent",
        environment_backed=True,
    )
    assert options["configured_default"] is True
    assert options["image_history_messages"] == 2
    assert options["timeout_s"] == 900
    assert options["tool_mode"] == "no_builtin"
    assert options["isolate_discovery"] is True
    assert tuple(options["mcp_servers"]) == ("alphaapollo",)
    assert "provider" not in options
    assert "model" not in options
    assert "thinking" not in options


def test_external_pi_manifest_keeps_logical_identity_and_no_turn_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import alphaapollo.reasoning.runtime.external.agents.pi as pi_module

    _install_healthy_policy(monkeypatch)
    monkeypatch.setattr(pi_module, "probe_pi_cli_version", lambda: "pi 0.80.10")
    monkeypatch.setattr(
        pi_module,
        "probe_pi_configured_default",
        lambda: PiConfiguredDefaultIdentity(
            provider="deepseek",
            model="deepseek-v4-flash-vision-exp",
            thinking="high",
        ),
    )

    with compose_robotics_evaluation_resources(
        parse_run_config(_configured_default_pi_raw_config(tmp_path))
    ) as resources:
        method = resources.method
        assert method["runtime_type"] == "external"
        assert method["agent"] == "pi"
        assert method["runner"] == "pi"
        assert method["model"] == "pi-configured-default"
        assert method["model_selection"] == "pi_configured_default"
        assert method["requested_model_label"] == "pi-configured-default"
        assert method["identity_verified"] is False
        assert method["max_turns"] is None
        assert method["tools"] == ["vla_act", "finish"]
        assert method["image_history_messages"] == 2
        assert method["sampling"] == {
            "temperature": None,
            "max_tokens": None,
            "top_p": None,
            "seed": None,
            "tool_choice": None,
            "reasoning": "provider_default",
        }
        assert method["generation_backend"] == {
            "type": "external",
            "agent": "pi",
            "runner": "pi",
            "runner_version": "pi 0.80.10",
            "identity_verified": False,
            "model_selection": "pi_configured_default",
            "requested_model_label": "pi-configured-default",
            "config": {
                "session_timeout_s": 900,
                "post_termination_grace_s": 30,
                "reasoning": "provider_default",
            },
        }


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(
                model="deepseek-v4-flash-vision-exp"
            ),
            "requires model 'pi-configured-default'",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(concurrency=2),
            "runtime concurrency must be 1",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(
                tools=["vla_act", "move_to", "finish"]
            ),
            "requires exactly the tools",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(
                workspace_root="custom-workspace"
            ),
            "cannot set a custom workspace_root",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(keep_workspaces=True),
            "cannot keep task workspaces",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(reuse_workspace=True),
            "cannot reuse task workspaces",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"].update(
                launcher={
                    "type": "podman",
                    "options": {"image": f"alphaapollo-pi@sha256:{'a' * 64}"},
                }
            ),
            "requires the host launcher",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"]["session"].update(
                thinking="high"
            ),
            "unknown keys",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"]["session"].update(
                image_history_messages=3
            ),
            "requires session.image_history_messages=2",
        ),
        (
            lambda raw: raw["runtimes"]["robot_agent"]["options"]["session"].update(
                configured_default=False
            ),
            "requires session.configured_default=true",
        ),
        (
            lambda raw: raw["execution"]["coverage"].update(tasks="all"),
            "exactly one task and one rollout",
        ),
        (
            lambda raw: raw["execution"]["coverage"].update(rollouts="all"),
            "exactly one task and one rollout",
        ),
        (
            lambda raw: raw.update(memory={"adapter": "robotics", "profile": "full"}),
            "cannot configure Agent memory",
        ),
        (
            lambda raw: (
                raw["execution"].update(scope="formal"),
                raw["execution"]["coverage"].update(tasks="all", rollouts="all"),
            ),
            "diagnostic-only",
        ),
    ],
)
def test_external_pi_driver_fails_closed_on_issue_374_setting_drift(
    tmp_path: Path,
    mutation: Any,
    match: str,
) -> None:
    raw = _configured_default_pi_raw_config(tmp_path)
    mutation(raw)

    with pytest.raises(ConfigError, match=match):
        resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize(
    "probe_result",
    [
        RuntimeError("Pi RPC failed"),
        PiConfiguredDefaultIdentity(
            provider="openai-codex",
            model="gpt-5.4-mini",
            thinking="high",
        ),
    ],
)
def test_configured_default_preflight_fails_before_openpi_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe_result: RuntimeError | PiConfiguredDefaultIdentity,
) -> None:
    import alphaapollo.reasoning.runtime.external.agents.pi as pi_module

    started = False

    def probe_default() -> PiConfiguredDefaultIdentity:
        if isinstance(probe_result, RuntimeError):
            raise probe_result
        return probe_result

    def start_openpi(_deployment: object) -> object:
        nonlocal started
        started = True
        raise AssertionError("OpenPI must not start before configured-default preflight")

    monkeypatch.setattr(pi_module, "probe_pi_cli_version", lambda: "pi 0.80.10")
    monkeypatch.setattr(pi_module, "probe_pi_configured_default", probe_default)
    monkeypatch.setattr(resources_module, "_start_managed_openpi", start_openpi)

    raw = _configured_default_pi_raw_config(tmp_path)
    checkpoint = tmp_path / "configured-default-checkpoint"
    checkpoint.mkdir()
    raw["deployment"]["options"].update(
        lifecycle="managed",
        checkpoint=str(checkpoint),
        shutdown_timeout_s=1,
    )

    with pytest.raises(ConfigError, match="could not validate Pi's configured default"):
        compose_robotics_evaluation_resources(parse_run_config(raw))

    assert started is False


@pytest.mark.parametrize("version", [None, "file:///tmp/pi"])
def test_pi_version_preflight_fails_before_openpi_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str | None,
) -> None:
    import alphaapollo.reasoning.runtime.external.agents.pi as pi_module

    started = False

    def probe_version() -> str:
        if version is None:
            raise RuntimeError("pi is missing")
        return version

    def probe_default() -> PiConfiguredDefaultIdentity:
        raise AssertionError("default probe must run after version")

    def start_openpi(_deployment: object) -> object:
        nonlocal started
        started = True
        raise AssertionError("OpenPI must not start before Pi version preflight")

    monkeypatch.setattr(pi_module, "probe_pi_cli_version", probe_version)
    monkeypatch.setattr(pi_module, "probe_pi_configured_default", probe_default)
    monkeypatch.setattr(resources_module, "_start_managed_openpi", start_openpi)

    raw = _configured_default_pi_raw_config(tmp_path)
    checkpoint = tmp_path / "version-checkpoint"
    checkpoint.mkdir()
    raw["deployment"]["options"].update(
        lifecycle="managed",
        checkpoint=str(checkpoint),
        shutdown_timeout_s=1,
    )

    with pytest.raises(ConfigError, match="could not validate Pi's configured default"):
        compose_robotics_evaluation_resources(parse_run_config(raw))

    assert started is False


def test_agent_driver_accepts_a_widened_robotics_tool_grant(tmp_path: Path) -> None:
    raw = _agent_raw_config(
        tmp_path,
        [
            "vla_act",
            "move_to",
            "set_gripper",
            "retreat",
            "rotate_wrist",
            "view_env_state",
            "finish",
        ],
    )

    resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("unsupported", ["view_camera_meta", "back_project"])
def test_agent_driver_rejects_tools_the_evaluation_path_cannot_serve(
    tmp_path: Path,
    unsupported: str,
) -> None:
    """Depth inspection needs an Episode capability the attach-only view lacks."""

    raw = _agent_raw_config(tmp_path, ["vla_act", unsupported, "finish"])

    with pytest.raises(ConfigError, match="cannot grant"):
        resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("perception_tool", ["segment", "detect_objects"])
def test_agent_perception_grant_requires_a_configured_provider(
    tmp_path: Path,
    perception_tool: str,
) -> None:
    """A grant with no provider would otherwise fail at the first call, mid-Episode."""

    raw = _agent_raw_config(tmp_path, ["vla_act", perception_tool, "finish"])

    with pytest.raises(ConfigError, match="requires driver.options.perception"):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_agent_perception_provider_requires_a_granted_tool(tmp_path: Path) -> None:
    """A provider nobody can reach means the operator asked for perception in vain."""

    raw = _agent_raw_config(tmp_path, ["vla_act", "finish"], perception=dict(_PERCEPTION_RESOURCE))

    with pytest.raises(ConfigError, match="no perception tool is granted"):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_agent_perception_composes_when_granted_with_a_provider(tmp_path: Path) -> None:
    raw = _agent_raw_config(
        tmp_path,
        ["vla_act", "segment", "detect_objects", "finish"],
        perception=dict(_PERCEPTION_RESOURCE),
    )

    resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("model", [_MISSING, None, "", "   "])
def test_agent_mcp_perception_requires_a_declared_model(
    tmp_path: Path,
    model: object,
) -> None:
    """The manifest identity must be complete before any resource is acquired."""

    options: dict[str, Any] = {
        "endpoint": "http://127.0.0.1:8003/mcp",
        "provider": "sam3",
    }
    if model is not _MISSING:
        options["model"] = model
    raw = _agent_raw_config(
        tmp_path,
        ["vla_act", "segment", "finish"],
        perception={
            "type": "mcp",
            "options": options,
        },
    )

    with pytest.raises(ConfigError, match="model"):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_common_mcp_perception_keeps_the_model_optional() -> None:
    """Only evaluation identity requires a model; RobotEnvironment stays compatible."""

    resources_module._validate_robotics_provider(
        {
            "type": "mcp",
            "options": {
                "endpoint": "http://127.0.0.1:8003/mcp",
                "provider": "sam3",
            },
        },
        kind="perception",
    )


def test_agent_driver_requires_the_mandatory_tools(tmp_path: Path) -> None:
    raw = _agent_raw_config(tmp_path, ["vla_act", "move_to"])

    with pytest.raises(ConfigError, match=r"requires the tools \['finish'\]"):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_perception_identity_distinguishes_two_services() -> None:
    """Two providers must not persist under one method identity.

    A fixture and a real SAM3 service, or two different models, change what the
    model is shown, so results recorded under the same identity could not be
    compared or audited.
    """

    identity = resources_module._robotics_perception_identity(
        {
            "type": "mcp",
            "options": {
                "endpoint": "http://127.0.0.1:8003/mcp",
                "provider": "sam3-hf",
                "model": "facebook/sam3",
                "timeout_s": 45,
                "segment_tool_name": "sam_segment",
            },
        }
    )
    other = resources_module._robotics_perception_identity(
        {
            "type": "mcp",
            "options": {
                "endpoint": "http://127.0.0.1:8003/mcp",
                "provider": "sam3-hf",
                "model": "facebook/sam3-large",
                "timeout_s": 45,
                "segment_tool_name": "sam_segment",
            },
        }
    )

    assert identity != other, "two models share one identity"
    assert identity["provider"] == "sam3-hf"
    assert identity["model"] == "facebook/sam3"
    assert identity["identity_verified"] is False
    assert identity["config"]["segment_tool_name"] == "sam_segment"
    assert identity["config"]["timeout_s"] == 45


def test_perception_identity_rejects_an_mcp_provider_without_a_model() -> None:
    with pytest.raises(ConfigError, match=r"missing required keys: \['model'\]"):
        resources_module._robotics_perception_identity(
            {
                "type": "mcp",
                "options": {
                    "endpoint": "http://127.0.0.1:8003/mcp",
                    "provider": "sam3",
                },
            }
        )


def test_perception_identity_is_location_and_credential_free() -> None:
    """The manifest is published evidence; the endpoint says where, not what."""

    identity = resources_module._robotics_perception_identity(
        {
            "type": "mcp",
            "options": {
                "endpoint": "http://10.0.0.5:8003/mcp",
                "provider": "sam3",
                "model": "facebook/sam3",
            },
        }
    )

    assert "10.0.0.5" not in json.dumps(identity)
    assert "endpoint" not in json.dumps(identity)


def test_absent_perception_carries_no_identity_key() -> None:
    """A perception-off method identity keeps the representation it always had."""

    assert resources_module._robotics_perception_identity(None) is None


def test_a_driver_perception_error_names_the_key_the_operator_wrote(tmp_path: Path) -> None:
    """Evaluation reads driver.options.perception, so its errors must say so.

    Reporting the environment path would send a reader to a key this route does
    not accept at all.
    """

    raw = _agent_raw_config(
        tmp_path,
        ["vla_act", "segment", "finish"],
        perception={"type": "grpc", "options": {"endpoint": "http://x", "provider": "p"}},
    )

    with pytest.raises(ConfigError) as error:
        resources_module.validate_composition_config(parse_run_config(raw))

    assert "driver.options.perception" in str(error.value)
    assert "environment.options.providers" not in str(error.value)
