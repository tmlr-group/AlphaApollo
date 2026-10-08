from __future__ import annotations

import errno
import json
import signal
import socket
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import alphaapollo.common.generation.vla as vla_module
import alphaapollo.workflows._resources.runtime as runtime_resources
import alphaapollo.workflows._robotics.backends as robot_backends
import alphaapollo.workflows._robotics.deployment as robot_deployment
import alphaapollo.workflows._robotics.resources as resources_module
from alphaapollo.common.execution.robotics import PublicRobotObservation
from alphaapollo.common.execution.robotics.backends.harness import REVISION as HARNESS_REVISION
from alphaapollo.common.execution.tools.robotics import VLARequest, VLAResult
from alphaapollo.common.generation.vla import LIBERO_OPENPI_ADAPTER_IDENTITY
from alphaapollo.reasoning.robotics import (
    PROFILE_OWNED_OPTION_KEYS,
    AgenticVLAProvider,
    RunScopedVLAAdapter,
)
from alphaapollo.reasoning.runtime.external.agents.pi import PiConfiguredDefaultIdentity
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows._robotics.records import RoboticsRunManifest
from alphaapollo.workflows._robotics.resources import compose_robotics_evaluation_resources
from alphaapollo.workflows.config import ConfigError


def test_profile_owned_option_keys_keep_reasoning_as_the_single_authority() -> None:
    assert resources_module._PROFILE_OWNED_OPTION_KEYS is PROFILE_OWNED_OPTION_KEYS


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
        "initial_state_selection": "task_stream",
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
        "version": 2,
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


def test_harness_backed_libero_rejects_legacy_initial_state_selection(
    tmp_path: Path,
) -> None:
    raw = _raw_config(tmp_path)
    raw["evaluation_profile"]["initial_state_selection"] = "rollout_index_mod_available"

    with pytest.raises(ConfigError, match="initial_state_selection='task_stream'"):
        resources_module.validate_composition_config(parse_run_config(raw))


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


@pytest.mark.parametrize(
    "case,match",
    [
        ("concurrency", "execution.concurrency=1"),
        ("retry", "invalid_episode_retries=0"),
        ("no-formal-suite", "at least one Profile Suite"),
    ],
)
def test_static_preflight_fails_before_any_resource_constructor(tmp_path, monkeypatch, case, match):
    raw = _raw_config(tmp_path, lifecycle="managed")
    if case == "concurrency":
        raw["execution"]["concurrency"] = 2
    elif case == "retry":
        raw["evaluation_profile"]["invalid_episode_retries"] = 1
    else:
        raw["execution"]["scope"] = "formal"
        raw["evaluation_profile"]["suites"][0]["formal_score"] = False

    def forbidden(*args, **kwargs):
        pytest.fail("invalid configuration acquired a runtime resource")

    monkeypatch.setattr(robot_deployment, "_start_managed_openpi", forbidden)
    monkeypatch.setattr(vla_module, "OpenPIClientPolicy", forbidden)
    monkeypatch.setattr(robot_backends, "_libero_robot_backend", forbidden)
    with pytest.raises(ConfigError, match=match):
        compose_robotics_evaluation_resources(parse_run_config(raw))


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
        robot_deployment,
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


def test_external_deployment_never_starts_or_signals_a_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policies = _install_healthy_policy(monkeypatch)
    process_effects: list[str] = []
    monkeypatch.setattr(
        robot_deployment.subprocess,
        "Popen",
        lambda *args, **kwargs: process_effects.append("spawn"),
    )
    monkeypatch.setattr(
        robot_deployment,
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


@pytest.mark.skipif(sys.platform != "linux", reason="Linux TIME_WAIT reuse semantics")
def test_managed_port_probe_allows_immediate_restart_after_connection_close() -> None:
    with socket.socket() as listener, socket.socket() as client:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.settimeout(2)
        client.settimeout(2)
        listener.bind(("127.0.0.1", 0))
        address = listener.getsockname()
        listener.listen()
        client.connect(address)
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(2)
            # The server closes first, so its endpoint enters TIME_WAIT.
            connection.shutdown(socket.SHUT_WR)
            assert client.recv(1) == b""
            client.close()
            assert connection.recv(1) == b""

    with socket.socket() as plain_probe:
        with pytest.raises(OSError) as error:
            plain_probe.bind(address)
        assert error.value.errno == errno.EADDRINUSE

    robot_deployment._require_port_available(*address)

    with socket.socket() as restarted:
        restarted.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        restarted.bind(address)
        restarted.listen()


@pytest.mark.parametrize("reuse_address", [False, True])
def test_managed_port_probe_rejects_a_live_listener(reuse_address: bool) -> None:
    with socket.socket() as listener:
        if reuse_address:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()

        with pytest.raises(ConfigError, match="unavailable or already in use"):
            robot_deployment._require_port_available(*listener.getsockname())


@pytest.mark.parametrize(
    "case,expected_signals",
    [
        ("exited", []),
        ("graceful", [signal.SIGTERM]),
        ("kill", [signal.SIGTERM, signal.SIGKILL]),
        ("timeout", [signal.SIGTERM, signal.SIGKILL]),
    ],
)
def test_managed_process_close_is_idempotent_and_group_scoped(monkeypatch, case, expected_signals):
    timeout = subprocess.TimeoutExpired("openpi", 3)
    waits = {
        "exited": [],
        "graceful": [0],
        "kill": [timeout, -signal.SIGKILL],
        "timeout": [timeout, timeout],
    }
    process = _ProcessHandle(returncode=7 if case == "exited" else None, wait_results=waits[case])
    signals = []
    monkeypatch.setattr(
        robot_deployment,
        "signal_process_group",
        lambda handle, sent: signals.append((handle, sent)),
    )
    owned = robot_deployment._ManagedOpenPIProcess(
        process=process, shutdown_timeout_s=3, code_identity={}
    )
    if case == "timeout":
        with pytest.raises(RuntimeError, match="did not stop after SIGKILL"):
            owned.close()
    else:
        owned.close()
    owned.close()
    assert signals == [(process, sent) for sent in expected_signals]
    assert process.wait_timeouts == [3] * len(expected_signals)


def test_managed_startup_failure_rolls_back_the_owned_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CloseSpy()
    monkeypatch.setattr(
        robot_deployment,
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
    monkeypatch.setattr(robot_deployment, "_start_managed_openpi", lambda _deployment: process)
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
        robot_deployment,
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


@pytest.mark.parametrize("route", ["provider", "external", "managed"])
@pytest.mark.parametrize("failure_stage", ["binding", "method"])
def test_composition_rolls_back_in_reverse_order_and_preserves_the_original_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    failure_stage: str,
) -> None:
    events = []
    failure = RuntimeError("resource composition failed")

    class Owned:
        def __init__(self, name):
            self.name = name

        def close(self):
            events.append(self.name)
            if self.name == "policy":
                raise RuntimeError("cleanup also failed")

    raw = _raw_config(tmp_path, lifecycle="managed" if route == "managed" else "external")
    if route == "provider":
        raw.pop("deployment")
        raw["environment"]["options"]["backend"] = {
            "type": "remote",
            "options": {"endpoint": "http://127.0.0.1:54322"},
        }
        raw["policy"] = {
            "type": "mcp",
            "options": {"endpoint": "http://127.0.0.1:54323/mcp", "provider": "test"},
        }
        monkeypatch.setattr(
            resources_module.providers, "_robotics_vla_provider", lambda _resource: Owned("policy")
        )
    else:
        healthy = _healthy_policy_type([])

        class Policy(healthy):
            def close(self):
                Owned("policy").close()

        monkeypatch.setattr(vla_module, "OpenPIClientPolicy", Policy)
        if route == "managed":
            process = _CloseSpy()
            process.close = Owned("process").close
            monkeypatch.setattr(robot_deployment, "_start_managed_openpi", lambda _spec: process)

    if failure_stage == "binding":

        def fail_binding(*args, **kwargs):
            raise failure

        monkeypatch.setattr(resources_module, "_native_backend_binding", fail_binding)
    else:

        def fail_method(*args, owned, **kwargs):
            owned.append(Owned("method-dependency"))
            raise failure

        monkeypatch.setattr(resources_module.methods, "_build_evaluation_method", fail_method)

    with pytest.raises(RuntimeError) as caught:
        compose_robotics_evaluation_resources(parse_run_config(raw))

    assert caught.value is failure
    assert events == (
        (["method-dependency"] if failure_stage == "method" else [])
        + ["policy"]
        + (["process"] if route == "managed" else [])
    )


def test_managed_deployment_identity_binds_launcher_and_server_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _CloseSpy()
    policies: list[Any] = []
    monkeypatch.setattr(robot_deployment, "_start_managed_openpi", lambda _deployment: process)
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
                "method": resources.method_identity,
                "adapter": resources.adapter_identity,
                "deployment": resources.deployment_identity,
                "backend": resources.backend_identity,
            },
            sort_keys=True,
        )

        assert resources.method_identity == {"driver": "direct"}
        assert "user-spoofed-method" not in persisted_identity
        assert "private.openpi.example" not in persisted_identity
        assert "54321" not in persisted_identity
        assert secret not in persisted_identity
        assert policies[0].api_key == secret


def test_libero_manifest_records_harness_ceiling_and_pending_reset_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_healthy_policy(monkeypatch)

    with compose_robotics_evaluation_resources(
        parse_run_config(_raw_config(tmp_path, lifecycle="external"))
    ) as resources:
        assert resources.backend_identity == {
            "type": "libero",
            "benchmark_revision": "benchmark-1",
            "camera_height": 256,
            "camera_width": 256,
            "environment_version": None,
            "enable_depth": False,
            "native_horizon": 12,
            "adapter": "harness",
            "harness_revision": HARNESS_REVISION,
            "diagnostic_only": False,
            "assets_verified": False,
            "verification_stage": "reset",
        }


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
                    method=resources.method_identity,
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

    monkeypatch.setattr(robot_backends, "_libero_robot_backend", build_backend)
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
        method=resources.method_identity,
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


def test_external_pi_driver_composes_the_issue_374_configured_default(
    tmp_path: Path,
) -> None:
    raw = _configured_default_pi_raw_config(tmp_path)
    config = parse_run_config(raw)

    resources_module.validate_composition_config(config)

    runtime = config.runtimes["robot_agent"]
    options = runtime_resources._external_session_options(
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


@pytest.mark.parametrize(
    "failure", ["default-probe", "default-model", "version-probe", "version-path"]
)
def test_pi_identity_preflight_fails_before_openpi_start(tmp_path, monkeypatch, failure):
    import alphaapollo.reasoning.runtime.external.agents.pi as pi_module

    def probe_version():
        if failure == "version-probe":
            raise RuntimeError("pi is missing")
        return "file:///tmp/pi" if failure == "version-path" else "pi 0.80.10"

    def probe_default():
        if failure.startswith("version"):
            pytest.fail("default probe must run after valid version identification")
        if failure == "default-probe":
            raise RuntimeError("Pi RPC failed")
        return PiConfiguredDefaultIdentity(
            provider="openai-codex", model="gpt-5.4-mini", thinking="high"
        )

    def start_openpi(_deployment):
        pytest.fail("OpenPI must not start before Pi identity preflight")

    monkeypatch.setattr(pi_module, "probe_pi_cli_version", probe_version)
    monkeypatch.setattr(pi_module, "probe_pi_configured_default", probe_default)
    monkeypatch.setattr(robot_deployment, "_start_managed_openpi", start_openpi)
    raw = _configured_default_pi_raw_config(tmp_path)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    raw["deployment"]["options"].update(
        lifecycle="managed", checkpoint=str(checkpoint), shutdown_timeout_s=1
    )
    with pytest.raises(ConfigError, match="could not validate Pi's configured default"):
        compose_robotics_evaluation_resources(parse_run_config(raw))


@pytest.mark.parametrize("perception_tool", ["segment", "detect_objects"])
def test_agent_perception_grant_requires_a_configured_provider(
    tmp_path: Path,
    perception_tool: str,
) -> None:
    """A grant with no provider would otherwise fail at the first call, mid-Episode."""

    raw = _agent_raw_config(tmp_path, ["vla_act", perception_tool, "finish"])

    with pytest.raises(ConfigError, match="requires driver.options.perception"):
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


@pytest.mark.parametrize("agent", ["codex", "pi"])
def test_explicit_external_robotics_uses_shared_tool_bridge(tmp_path: Path, agent: str) -> None:
    raw = _configured_default_pi_raw_config(tmp_path)
    options = raw["runtimes"]["robot_agent"]["options"]
    options.update(agent=agent, model="test-model", session={"model": "test-model"})
    if agent == "pi":
        options["session"]["provider"] = "openai-codex"
    config = parse_run_config(raw)
    resources_module.validate_composition_config(config)
    session = runtime_resources._external_session_options(
        config.runtimes["robot_agent"],
        ("vla_act", "finish"),
        where="runtime",
        environment_backed=True,
    )
    assert "--environment-socket" in session["mcp_servers"]["alphaapollo"]["args"]
    if agent == "codex":
        assert session["mcp_auto_approve_tools"] == {"alphaapollo": ["vla_act", "finish"]}
    else:
        assert session["provider"] == "openai-codex"
        assert session["tool_mode"] == "no_builtin"
    options["session"]["model"] = "different-model"
    with pytest.raises(ConfigError, match="must match"):
        resources_module.validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize(
    ("session_overrides", "match"),
    [
        pytest.param(
            {"tool_mode": "allowlist", "tools": ["read", "bash", "edit", "write"]},
            r"session\.(tools|tool_mode)",
            id="native-file-and-shell-tools",
        ),
        pytest.param(
            {"tool_mode": "allowlist"},
            r"session\.tool_mode",
            id="native-tool-mode",
        ),
        pytest.param(
            {"isolate_discovery": False},
            r"session\.isolate_discovery",
            id="automatic-discovery",
        ),
        pytest.param(
            {"tool_mode": "no_builtin", "tools": ["read"]},
            r"session\.tools",
            id="native-tools-with-no-builtin-mode",
        ),
        pytest.param(
            {"extra_args": ["--tools", "bash"]},
            r"session\.extra_args",
            id="cli-tool-override",
        ),
        pytest.param(
            {"extra_args": ["-e", "host-access-extension.ts"]},
            r"session\.extra_args",
            id="cli-extension-override",
        ),
        pytest.param(
            {"extra_args": ["--verbose"]},
            r"session\.extra_args",
            id="arbitrary-cli-args",
        ),
        pytest.param(
            {"mcp_servers": {"extra": {"command": "extra-tool-server"}}},
            r"session\.mcp_servers",
            id="extra-tool-server",
        ),
    ],
)
def test_explicit_pi_robotics_rejects_host_tool_access_during_validation(
    tmp_path: Path,
    session_overrides: dict[str, Any],
    match: str,
) -> None:
    raw = _configured_default_pi_raw_config(tmp_path)
    options = raw["runtimes"]["robot_agent"]["options"]
    options.update(
        model="test-model",
        session={"model": "test-model", "provider": "test-provider", **session_overrides},
    )

    with pytest.raises(ConfigError, match=match):
        resources_module.validate_composition_config(parse_run_config(raw))


def test_codex_bridge_rejects_conflicting_explicit_approvals(tmp_path: Path) -> None:
    raw = _configured_default_pi_raw_config(tmp_path)
    options = raw["runtimes"]["robot_agent"]["options"]
    options.update(
        agent="codex",
        model="test-model",
        session={
            "model": "test-model",
            "mcp_auto_approve_tools": {"alphaapollo": ["finish"]},
        },
    )
    config = parse_run_config(raw)
    with pytest.raises(ConfigError, match="must match the granted tool ids"):
        runtime_resources._external_session_options(
            config.runtimes["robot_agent"],
            ("vla_act", "finish"),
            where="runtime",
            environment_backed=True,
        )
