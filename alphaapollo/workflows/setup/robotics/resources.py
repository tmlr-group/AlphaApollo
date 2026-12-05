# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate Robotics evaluation composition and own acquired run resources."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.planning.controller import (
    InteractiveRoboticsEvaluationMethod,
    RoboticsEvaluationMethod,
)
from alphaapollo.domains.robotics.planning.evaluator import RunScopedVLAAdapter
from alphaapollo.domains.robotics.planning.profile import (
    PROFILE_OWNED_OPTION_KEYS as _PROFILE_OWNED_OPTION_KEYS,
)
from alphaapollo.records._json import _thaw_json
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    _closed_options,
    _nested_resource,
)
from alphaapollo.workflows.setup import lifecycle as lifecycle_resources
from alphaapollo.workflows.setup import verifier as verifier_resources
from alphaapollo.workflows.setup.robotics import backends, methods, providers
from alphaapollo.workflows.setup.robotics import deployment as deployment_resources
from alphaapollo.workflows.setup.robotics import verification as robotics_verification
from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig
from alphaapollo.workflows.setup.robotics.robodojo import RoboDojoWorkerAssignment


def _validate_evaluation_profile_ownership(config: RoboticsRunConfig) -> None:
    """Reject Profile-owned values outside the Profile before any constructor runs."""

    conflicts: list[str] = []

    def visit(value: object, path: str, *, runtime_options: bool = False) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                child = f"{path}.{key}"
                # Agent sampling seed is model randomness, not the Profile's
                # NumPy/Simulator seed. Keep the semantic path distinction
                # instead of banning every mapping key spelled ``seed``.
                if key in _PROFILE_OWNED_OPTION_KEYS and not (
                    runtime_options and path.endswith(".sampling") and key == "seed"
                ):
                    conflicts.append(child)
                visit(item, child, runtime_options=runtime_options)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]", runtime_options=runtime_options)

    visit(_thaw_json(config.environment.options), "environment.options")
    for name, resource in config.runtimes.items():
        visit(
            _thaw_json(resource.options),
            f"runtimes.{name}.options",
            runtime_options=True,
        )
    for name in ("deployment", "driver", "policy"):
        resource = getattr(config, name)
        if resource is not None:
            visit(_thaw_json(resource.options), f"{name}.options")
    if conflicts:
        raise ConfigError(
            "evaluation Profile is the only authority for benchmark semantics; remove "
            f"conflicting fields: {sorted(conflicts)}"
        )


@dataclass(frozen=True, slots=True)
class _RoboticsEvaluationSpec:
    """Resolved configuration passed from preflight to resource acquisition."""

    backend: ResourceConfig
    method: methods._AgentMethodSpec | methods._WorkflowMethodSpec | None = None
    deployment: deployment_resources._OpenPIDeploymentSpec | None = None
    robodojo_services: tuple[dict[str, Any], dict[str, Any]] | None = None


_OFFICIAL_RENDER_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "libero": (256, 256),
    "liberopro": (256, 256),
    # RoboCasa365's official eval render resolution: the reference-fork
    # eval builds envs through the GR00T-convention gym wrapper, which
    # hardcodes 256x256 (UPSTREAM.md records the adjudication).
    "robocasa": (256, 256),
    "robodojo": (480, 640),
    # The camera above the scored sheet; the exemplar picture has the same size.
    "robopaint": (1024, 1024),
    "vlabench": (480, 480),
}


def _validate_profile_and_resolution(config: RoboticsRunConfig) -> None:
    profile = config.evaluation_profile
    assert profile is not None
    if config.execution.scope == "formal" and not profile.formal_suite_names:
        raise ConfigError(
            "formal robotics evaluation requires at least one Profile Suite with formal_score=true"
        )
    official_resolution = _OFFICIAL_RENDER_RESOLUTIONS.get(profile.benchmark)
    if official_resolution is None and config.environment.options.get("backend", {}).get(
        "type"
    ) in {"remote", "fake"}:
        official_resolution = (profile.camera_height, profile.camera_width)
    if official_resolution is None:
        raise ConfigError(
            f"robotics evaluation has no official render resolution for benchmark "
            f"{profile.benchmark!r}"
        )
    if (profile.camera_height, profile.camera_width) != official_resolution:
        raise ConfigError(
            "robotics evaluation cannot enact a custom render resolution; "
            f"evaluation_profile.camera_height and camera_width for benchmark "
            f"{profile.benchmark!r} must be {official_resolution[0]}x{official_resolution[1]}"
        )


def _validate_robotics_environment(
    config: RoboticsRunConfig,
) -> tuple[dict[str, Any], ResourceConfig]:
    profile = config.evaluation_profile
    assert profile is not None
    if config.environment.type != "robotics":
        raise ConfigError("robotics_evaluation requires environment.type='robotics'")
    options = _closed_options(
        config.environment.options,
        allowed={"backend", "artifact_root"},
        required={"backend"},
        where="environment.options",
    )
    backends._validate_robotics_backend(
        options["backend"], artifact_root=options.get("artifact_root")
    )
    assert config.driver is not None
    backend = _nested_resource(options["backend"], where="environment.options.backend")
    if (profile.benchmark == "vlabench") != (backend.type == "vlabench") and backend.type != "fake":
        raise ConfigError("VLABench Profile and Backend must be selected together")
    if (profile.benchmark == "robopaint") != (backend.type == "robopaint") and (
        backend.type != "fake"
    ):
        raise ConfigError("RoboPaint Profile and Backend must be selected together")
    if (
        backend.type == "libero"
        and backend.options.get("render_mode", "native") != "native"
        and config.execution.scope != "diagnostic"
    ):
        raise ConfigError("LIBERO alternate render_mode requires diagnostic scope")
    from alphaapollo.workflows.setup.robotics.jobs import validate_parallel_config

    validate_parallel_config(config)
    return options, backend


def _validate_real_robotics_constraints(
    config: RoboticsRunConfig,
    backend: ResourceConfig,
    options: Mapping[str, Any],
) -> Any:
    profile = config.evaluation_profile
    assert profile is not None and config.driver is not None
    driver_type = config.driver.type
    if backend.type not in {
        "libero",
        "robocasa",
        "remote",
        "fake",
        "robodojo",
        "robopaint",
        "vlabench",
    }:
        raise ConfigError(
            f"robotics evaluation {driver_type} driver requires a LIBERO or RoboCasa "
            f"Backend, got {backend.type!r}"
        )
    if (
        backend.type in {"robocasa", "remote", "fake", "robodojo", "robopaint", "vlabench"}
        and config.execution.scope != "diagnostic"
    ):
        raise ConfigError(
            f"{backend.type} runtime/assets require verification; use diagnostic scope"
        )
    if profile.invalid_episode_retries != 0:
        raise ConfigError(
            "real robotics evaluation requires "
            "evaluation_profile.invalid_episode_retries=0 because the current Backend "
            "cannot replay the same seeded task environment for an invalid retry"
        )
    adapter_identity = (
        deployment_resources._openpi_adapter_for_benchmark(
            profile.benchmark,
            source_revision=(
                config.deployment.options.get("expected", {}).get("openpi_source_revision")
                if config.deployment
                else None
            ),
        )[0]
        if config.deployment is not None
        else None
    )
    if (
        config.deployment is not None
        and profile.prediction_horizon != adapter_identity.native_action_chunk_size
    ):
        raise ConfigError(
            "evaluation_profile.prediction_horizon must match the "
            f"{profile.benchmark!r} OpenPI adapter native chunk size "
            f"{adapter_identity.native_action_chunk_size}"
        )
    if options.get("artifact_root") is None:
        raise ConfigError("real robotics evaluation requires environment.options.artifact_root")
    if config.execution.resume:
        raise ConfigError("real robotics evaluation requires execution.resume=false")
    coverage = config.execution.coverage
    assert coverage is not None
    if config.execution.scope == "formal" and (
        coverage.suites != profile.formal_suite_names
        or coverage.tasks != "all"
        or coverage.rollouts != "all"
    ):
        raise ConfigError(
            "formal robotics evaluation requires the complete formal Profile Suite, Task, and "
            "rollout coverage"
        )
    return adapter_identity


def _validate_provider_only_spec(
    config: RoboticsRunConfig, backend: ResourceConfig
) -> _RoboticsEvaluationSpec:
    assert config.driver is not None
    driver_type = config.driver.type
    if (
        backend.type == "robodojo"
        and config.policy is not None
        and config.policy.type != "robodojo_openpi"
    ):
        raise ConfigError("RoboDojo requires the native dual-arm policy adapter")
    if config.execution.scope != "diagnostic":
        raise ConfigError("Robotics without verified VLA deployment is diagnostic-only")
    if config.policy is not None:
        providers._validate_robotics_provider(_thaw_resource(config.policy), kind="vla")
        if (
            backend.type in {"libero", "robocasa", "vlabench"}
            and providers._vla_action_layout(config.policy.options) is None
        ):
            raise ConfigError("policy.options.action_layout must declare native action semantics")
    if driver_type == "direct":
        if config.policy is None:
            raise ConfigError("direct execution requires deployment or policy")
        _closed_options(
            config.driver.options, allowed=set(), required=set(), where="driver.options"
        )
        method = None
    elif config.workflow is not None:
        method = None  # Resolve the shared graph after its verifiers.
    else:
        method = methods._validate_agent_method_options(config)
    return _RoboticsEvaluationSpec(backend=backend, method=method)


def _validate_openpi_deployed_spec(
    config: RoboticsRunConfig,
    backend: ResourceConfig,
    adapter_identity: Any,
) -> _RoboticsEvaluationSpec:
    assert (
        config.deployment is not None
        and config.driver is not None
        and config.evaluation_profile is not None
    )
    driver_type = config.driver.type
    deployment = deployment_resources._openpi_deployment_spec(
        config.deployment,
        adapter_identity=adapter_identity,
        benchmark=config.evaluation_profile.benchmark,
    )
    if driver_type == "direct":
        _closed_options(
            config.driver.options,
            allowed=set(),
            required=set(),
            where="driver.options",
        )
        return _RoboticsEvaluationSpec(backend=backend, deployment=deployment)
    if driver_type != "agent":  # RoboticsRunConfig normally rejects this first.
        raise ConfigError("robotics evaluation driver.type must be fake, direct, or agent")
    if config.workflow is not None:
        # Workflow method resolution follows the shared Verifier validation.
        return _RoboticsEvaluationSpec(backend=backend, deployment=deployment)
    return _RoboticsEvaluationSpec(
        backend=backend,
        method=methods._validate_agent_method_options(config),
        deployment=deployment,
    )


def _validate_robotics_evaluation_config(config: RoboticsRunConfig) -> _RoboticsEvaluationSpec:
    _validate_evaluation_profile_ownership(config)
    _validate_profile_and_resolution(config)
    profile = config.evaluation_profile
    assert profile is not None
    options, backend = _validate_robotics_environment(config)
    assert config.driver is not None
    driver_type = config.driver.type
    if (
        profile.benchmark == "robodojo" or backend.type == "robodojo"
    ) and "worker_command" in backend.options:
        from alphaapollo.workflows.setup.robotics.robodojo import validate_config

        if options.get("artifact_root") is None:
            raise ConfigError("RoboDojo evaluation requires artifact_root")
        worker, policy, method = validate_config(config)
        return _RoboticsEvaluationSpec(
            backend=backend, method=method, robodojo_services=(worker, policy)
        )
    if (
        backend.type == "libero"
        and profile.benchmark in {"libero", "liberopro"}
        and profile.initial_state_selection != "task_stream"
    ):
        raise ConfigError(
            "harness-backed LIBERO evaluations require "
            "evaluation_profile.initial_state_selection='task_stream'"
        )
    if driver_type == "replay":
        replay = methods._replay_method_spec(config.driver)
        if backend.type != "fake":
            raise ConfigError("replay supports the RoboDojo worker backend or a fake Backend")
        return _RoboticsEvaluationSpec(backend=backend, method=replay)
    if driver_type == "fake":
        methods._fake_evaluation_method_spec(config.driver)
        if backend.type != "fake":
            raise ConfigError("fake robotics evaluation requires a fake Backend")
        if config.execution.scope != "diagnostic":
            raise ConfigError("fake robotics evaluation can only request diagnostic scope")
        return _RoboticsEvaluationSpec(backend=backend)

    adapter_identity = _validate_real_robotics_constraints(config, backend, options)
    if config.deployment is None:
        return _validate_provider_only_spec(config, backend)
    return _validate_openpi_deployed_spec(config, backend, adapter_identity)


@dataclass(slots=True)
class RobotEvaluationResources:
    """Lifecycle-owned Backend and method for robotics evaluation."""

    evaluation_method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod
    method_identity: Mapping[str, Any]
    adapter_identity: Mapping[str, Any]
    deployment_identity: Mapping[str, Any]
    backend_identity: Mapping[str, Any]
    checkpoint_identity_verified: bool
    _backend_factory: Callable[[], object]
    _owned: list[object]
    _fatal_adapter: RunScopedVLAAdapter | None = None
    _backend: object | None = None
    _closed: bool = False
    finish_episode: Callable | None = None

    @property
    def backend(self) -> object:
        return self.activate_backend()

    @property
    def driver(self) -> RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod:
        """Compatibility alias for callers using the configuration vocabulary."""

        return self.evaluation_method

    @property
    def method(self) -> Mapping[str, Any]:
        """Compatibility alias for the recorded method identity."""

        return self.method_identity

    @property
    def fatal_error(self) -> BaseException | None:
        policy_error = None if self._fatal_adapter is None else self._fatal_adapter.fatal_error
        return policy_error or getattr(self._backend, "fatal_error", None)

    def activate_backend(self) -> object:
        if self._closed:
            raise RuntimeError("robotics evaluation resources are closed")
        if self._backend is None:
            self._backend = self._backend_factory()
            self._owned.append(self._backend)
        return self._backend

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        error = lifecycle_resources._shutdown_resources(self._owned)
        if error is not None:
            raise error

    def __enter__(self) -> RobotEvaluationResources:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        try:
            self.close()
        except BaseException:
            if exc is None:
                raise
        return False


def _native_backend_binding(
    config: RoboticsRunConfig,
    backend: ResourceConfig,
    *,
    artifact_store: object,
) -> tuple[dict[str, Any], Callable[[], object]]:
    """Bind Profile-owned backend options without acquiring a simulator."""

    profile = config.evaluation_profile
    assert profile is not None
    if backend.type == "libero":
        builder = backends._libero_robot_backend
        # Leave room for settling and the final policy step, regardless of
        # which action tool the Agent chooses.
        native_options = {
            "native_horizon": max(s.policy_horizon for s in profile.suites)
            + profile.settling_steps
            + 1
        }
        if profile.task_stream_start:
            native_options["initial_state_start"] = profile.task_stream_start
    elif backend.type == "robocasa":
        builder = backends._robocasa_robot_backend
        native_options = {}
    elif backend.type == "vlabench":
        builder = backends._vlabench_robot_backend
        native_options = {}
    elif backend.type == "robopaint":
        builder = backends._robopaint_robot_backend
        native_options = {}
    elif backend.type == "robodojo":
        return (
            {
                "type": "robodojo",
                "diagnostic_only": True,
                "config_sha256": hashlib.sha256(
                    json.dumps(_thaw_json(backend.options), sort_keys=True).encode()
                ).hexdigest(),
            },
            lambda: backends._robodojo_robot_backend(
                config.environment.options["backend"], artifact_store=artifact_store
            ),
        )
    elif backend.type in {"remote", "fake"}:
        builder = (
            backends._remote_robot_backend
            if backend.type == "remote"
            else backends._fake_robot_backend
        )
        return (
            {
                "type": backend.type,
                "diagnostic_only": True,
                "config_sha256": hashlib.sha256(
                    json.dumps(_thaw_json(backend.options), sort_keys=True).encode()
                ).hexdigest(),
            },
            lambda: builder(config.environment.options["backend"]),
        )
    else:
        raise ConfigError(f"unsupported Robotics backend {backend.type!r}")
    identity = {
        "type": backend.type,
        "benchmark_revision": profile.benchmark_revision,
        "camera_height": profile.camera_height,
        "camera_width": profile.camera_width,
        "environment_version": backend.options.get("environment_version"),
        "enable_depth": backend.options.get("enable_depth", False),
        **native_options,
    }

    if backend.type == "libero":
        from alphaapollo.domains.robotics.runtime.backends.harness import REVISION

        identity.update(
            adapter="harness",
            harness_revision=REVISION,
            diagnostic_only=False,
            assets_verified=False,
            verification_stage="reset",
        )
        if backend.options.get("render_mode", "native") != "native":
            identity.update(render_mode=backend.options["render_mode"], diagnostic_only=True)
    elif backend.type == "vlabench":
        from alphaapollo.domains.robotics.runtime.backends.harness import REVISION

        identity.update(
            adapter="harness",
            harness_revision=REVISION,
            diagnostic_only=True,
            assets_verified=False,
        )
    elif backend.type == "robopaint":
        # What one episode step is and which views follow it change what the Agent can do.
        identity.update(
            adapter="eai-standard-service",
            diagnostic_only=True,
            assets_verified=False,
            control_steps_per_step=backend.options.get("control_steps_per_step", 1),
            cameras=_thaw_json(backend.options.get("cameras")),
        )

    def build_backend() -> object:
        return builder(
            config.environment.options["backend"],
            artifact_store=artifact_store,
            camera_height=profile.camera_height,
            camera_width=profile.camera_width,
            **native_options,
        )

    return identity, build_backend


@dataclass(frozen=True, slots=True)
class _ResourceBinding:
    """Acquired policy/backend bindings consumed by common method composition."""

    load_artifact: Callable[..., bytes]
    adapter: RunScopedVLAAdapter | None
    backend_factory: Callable[[], object]
    adapter_identity: Mapping[str, Any]
    deployment_identity: Mapping[str, Any]
    backend_identity: Mapping[str, Any]
    checkpoint_identity_verified: bool
    finish_episode: Callable | None = None


def _bind_provider_resources(
    config: RoboticsRunConfig,
    *,
    backend_resource: ResourceConfig,
    owned: list[object],
) -> _ResourceBinding:
    """Bind an optional operator-configured provider without a deployment."""

    assert config.evaluation_profile is not None
    from alphaapollo.tool_execution.workspace import ArtifactStore

    store = ArtifactStore(Path(str(config.environment.options["artifact_root"])))
    fatal_adapter = None
    adapter_identity_dict = {"type": "none"}
    if config.policy is not None:
        policy_resource = _thaw_resource(config.policy)
        if config.policy.type == "robodojo_openpi":
            policy = providers._RoboDojoPolicyConnection(
                providers._robodojo_vla_options(policy_resource["options"]), store.get
            )
            owned.append(policy)
            fatal_adapter = RunScopedVLAAdapter(policy, close_policy=policy.close)
        else:
            provider = providers._robotics_vla_provider(policy_resource)
            owned.append(provider)
            adapter = providers.PolicyProviderAdapter(
                provider,
                prediction_horizon=config.evaluation_profile.prediction_horizon,
            )
            fatal_adapter = RunScopedVLAAdapter(adapter, close_policy=provider.close)
        adapter_identity_dict = {
            "type": config.policy.type,
            "config_sha256": hashlib.sha256(
                json.dumps(_thaw_json(config.policy.options), sort_keys=True).encode()
            ).hexdigest(),
            "checkpoint_identity_verified": False,
        }
    deployment_identity = {"type": "none"}
    verified = False
    backend_identity, backend_factory = _native_backend_binding(
        config, backend_resource, artifact_store=store
    )

    return _ResourceBinding(
        load_artifact=store.get,
        adapter=fatal_adapter,
        backend_factory=backend_factory,
        adapter_identity=adapter_identity_dict,
        deployment_identity=deployment_identity,
        backend_identity=backend_identity,
        checkpoint_identity_verified=verified,
    )


def _bind_managed_robodojo_resources(
    config: RoboticsRunConfig,
    *,
    services: tuple[dict[str, Any], dict[str, Any]],
    root: Path | None,
    owned: list[object],
    robodojo_worker: RoboDojoWorkerAssignment | None = None,
) -> _ResourceBinding:
    """Bind the task-scoped worker/policy pair and native episode finalization."""

    assert config.evaluation_profile is not None
    from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import (
        ACTION_LAYOUT,
        OPENPI_REVISION,
        ROBODOJO_REVISION,
    )

    from alphaapollo.domains.robotics.planning.robodojo import finalize_robodojo
    from alphaapollo.domains.robotics.policy.serving.robodojo import RoboDojoPolicy
    from alphaapollo.domains.robotics.runtime.backends import harness
    from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
        ManagedRoboDojoBackend,
    )
    from alphaapollo.tool_execution.workspace import ArtifactStore

    worker, policy_options = services
    store = ArtifactStore(Path(str(config.environment.options["artifact_root"])))
    shared = {"server_id": robodojo_worker.server_id} if robodojo_worker else {}
    if policy_options is None:
        from alphaapollo.domains.robotics.policy.serving.robodojo import NoRoboDojoPolicy

        policy = NoRoboDojoPolicy()
    else:
        policy = RoboDojoPolicy(options=policy_options, load_artifact=store.get, **shared)
    owned.append(policy)
    backend = ManagedRoboDojoBackend(
        worker={**worker, "port": robodojo_worker.port} if robodojo_worker else worker,
        policy=policy,
        root=root or config.output.directory,
        artifact_root=config.environment.options["artifact_root"],
        eval_seed=config.evaluation_profile.simulator_seed,
        **({"isolate_processes": False} if robodojo_worker else {}),
    )
    owned.append(backend)

    def backend_factory():
        if policy_options and policy_options.get("shared") and robodojo_worker is None:
            raise RuntimeError("Parallel RoboDojo backend requires a scheduler worker assignment")
        return backend

    fatal_adapter = (
        None
        if policy_options is None
        else RunScopedVLAAdapter(policy, close_policy=policy.close_transport)
    )
    adapter_identity_dict = {
        "type": "robodojo_native",
        "action_layout": ACTION_LAYOUT.to_dict(),
        "openpi_source_revision": OPENPI_REVISION,
    }
    lifecycle = "task_worker_episode_policy"
    if policy_options is None:
        lifecycle = "task_worker_no_policy"
    elif policy_options.get("lifecycle") == "external":
        lifecycle = "task_worker_shared_policy"
    elif policy_options.get("shared"):
        lifecycle = (
            "task_worker_shared_task_policy"
            if policy_options.get("reuse_for_task")
            else "task_worker_shared_batch_policy"
        )
    elif policy_options.get("reuse_for_task"):
        lifecycle = "task_worker_task_policy"
    deployment_identity = {
        "type": lifecycle,
        "checkpoint_sha256": policy_options["checkpoint_sha256"] if policy_options else None,
        "checkpoint_identity_verified": False,
        "policy_rng_seed": 0,
        "configuration_sha256": hashlib.sha256(
            json.dumps({"worker": worker, "policy": policy_options}, sort_keys=True).encode()
        ).hexdigest(),
    }
    backend_identity = {
        "type": "robodojo",
        "adapter": "harness",
        "harness_revision": harness.REVISION,
        "benchmark_revision": ROBODOJO_REVISION,
        "panel_sha256": backend.panel["panel_sha256"],
        "observation_setting": (
            "simulator_rgbd"
            if worker.get("enable_depth")
            else "rgb_calibrated"
            if worker.get("enable_calibration")
            else "rgb"
        ),
        "diagnostic_only": True,
    }
    verified = False

    def finish_episode(result):
        return finalize_robodojo(result, backend.finish_episode())

    return _ResourceBinding(
        load_artifact=store.get,
        adapter=fatal_adapter,
        backend_factory=backend_factory,
        adapter_identity=adapter_identity_dict,
        deployment_identity=deployment_identity,
        backend_identity=backend_identity,
        checkpoint_identity_verified=verified,
        finish_episode=finish_episode,
    )


def _bind_openpi_resources(
    config: RoboticsRunConfig,
    *,
    backend_resource: ResourceConfig,
    deployment: deployment_resources._OpenPIDeploymentSpec,
    owned: list[object],
) -> _ResourceBinding:
    """Bind a managed or external OpenPI deployment and its benchmark adapter."""

    assert config.evaluation_profile is not None
    adapter_identity, adapter_class = deployment_resources._openpi_adapter_for_benchmark(
        config.evaluation_profile.benchmark,
        source_revision=deployment.expected.get("openpi_source_revision"),
    )
    assert deployment is not None
    api_key = deployment_resources._deployment_api_key(deployment)
    managed = deployment_resources._start_managed_openpi(deployment)
    if managed is not None:
        owned.append(managed)
    from alphaapollo.domains.robotics.policy import OpenPIClientPolicy
    from alphaapollo.tool_execution.workspace import ArtifactStore

    policy_options: dict[str, Any] = {
        "host": deployment.host,
        "port": deployment.port,
        "api_key": api_key,
        "expected": deployment.expected,
        # The client's own default accepts only the LIBERO fork pin; a
        # RoboCasa deployment speaks the robocasa-benchmark fork, so the
        # accepted set is the selected adapter's pin (which
        # _openpi_deployment_spec already forced expected to match).
        "accepted_source_revisions": (adapter_identity.openpi_source_revision,),
        "startup_timeout_s": deployment.startup_timeout_s,
        "infer_timeout_s": deployment.infer_timeout_s,
    }
    if managed is not None:
        policy_options["startup_probe"] = managed.raise_if_exited
    policy = OpenPIClientPolicy(
        **policy_options,
    )
    owned.append(policy)
    store = ArtifactStore(Path(str(config.environment.options["artifact_root"])))
    adapter = adapter_class(policy=policy, load_artifact=store.get)
    fatal_adapter = RunScopedVLAAdapter(adapter, close_policy=policy.close)
    deployment_identity, verified = deployment_resources._resolved_openpi_identity(
        policy, deployment, managed
    )
    if config.execution.scope == "formal" and not verified:
        raise ConfigError(
            "formal robotics evaluation requires a content-verified OpenPI checkpoint; "
            "the current handshake reports checkpoint_identity_verified=false"
        )
    backend_identity, backend_factory = _native_backend_binding(
        config, backend_resource, artifact_store=store
    )
    if backend_resource.type == "robocasa":
        from alphaapollo.domains.robotics.runtime.backends.harness import REVISION

        # Preserve the deployment path's additional adapter provenance.
        backend_identity.update(adapter="harness", harness_revision=REVISION, diagnostic_only=True)
    adapter_identity_dict = adapter_identity.to_dict()

    return _ResourceBinding(
        load_artifact=store.get,
        adapter=fatal_adapter,
        backend_factory=backend_factory,
        adapter_identity=adapter_identity_dict,
        deployment_identity=deployment_identity,
        backend_identity=backend_identity,
        checkpoint_identity_verified=verified,
    )


def _compose_resources(
    config: RoboticsRunConfig,
    *,
    spec: _RoboticsEvaluationSpec,
    root: Path | None = None,
    workflow_replica_index: int | None = None,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    robodojo_worker: RoboDojoWorkerAssignment | None = None,
) -> RobotEvaluationResources:
    """Acquire a validated run-scoped method without resetting the simulator.

    The public entry point completes composition validation and supplies the
    resolved method, deployment and Verifier bindings before acquisition.

    ``root`` is the run root the caller resolved, which a ``workdir`` argument
    can move off ``output.directory``. Only memory reads it, and only so its
    journal stays with the run whose Episodes it describes.
    """

    backend_resource = spec.backend
    method_spec = spec.method
    assert config.driver is not None
    pi_configured_default, pi_runner_version = methods._probe_agent_runtime(
        method_spec.single_agent if isinstance(method_spec, methods._WorkflowMethodSpec) else None
    )
    if config.driver.type in {"fake", "replay"} and backend_resource.type == "fake":
        evaluation_method, method_identity = (
            methods._build_fake_evaluation_method(config.driver)
            if config.driver.type == "fake"
            else methods._build_replay_evaluation_method(method_spec)
        )
        backend_options = _thaw_json(backend_resource.options)
        return RobotEvaluationResources(
            evaluation_method=evaluation_method,
            method_identity=method_identity,
            adapter_identity={"type": "fake"},
            deployment_identity={"type": "none"},
            backend_identity={
                "type": "fake",
                "config_sha256": hashlib.sha256(
                    json.dumps(
                        backend_options,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            },
            checkpoint_identity_verified=False,
            _backend_factory=lambda: backends._fake_robot_backend(
                config.environment.options["backend"]
            ),
            _owned=[evaluation_method],
        )

    assert config.evaluation_profile is not None
    owned: list[object] = []
    try:
        if config.deployment is None and spec.robodojo_services is None:
            binding = _bind_provider_resources(
                config, backend_resource=backend_resource, owned=owned
            )
        elif spec.robodojo_services is not None:
            binding = _bind_managed_robodojo_resources(
                config,
                services=spec.robodojo_services,
                root=root,
                owned=owned,
                robodojo_worker=robodojo_worker,
            )
        else:
            assert spec.deployment is not None
            binding = _bind_openpi_resources(
                config, backend_resource=backend_resource, deployment=spec.deployment, owned=owned
            )

        evaluation_method, method_identity = methods._build_evaluation_method(
            config,
            method_spec=method_spec,
            root=root,
            workflow_replica_index=workflow_replica_index,
            verifier_specs=verifier_specs,
            adapter=binding.adapter,
            load_artifact=binding.load_artifact,
            owned=owned,
            pi_configured_default=pi_configured_default,
            pi_runner_version=pi_runner_version,
        )
        owned.append(evaluation_method)
        return RobotEvaluationResources(
            evaluation_method=evaluation_method,
            method_identity=method_identity,
            adapter_identity=binding.adapter_identity,
            deployment_identity=binding.deployment_identity,
            backend_identity=binding.backend_identity,
            checkpoint_identity_verified=binding.checkpoint_identity_verified,
            _backend_factory=binding.backend_factory,
            _owned=owned,
            _fatal_adapter=binding.adapter,
            finish_episode=binding.finish_episode,
        )
    except BaseException:
        lifecycle_resources._shutdown_resources(owned)
        raise


def _resolve_composition_config(config):
    if not isinstance(config, RoboticsRunConfig):
        raise TypeError("config must be a RoboticsRunConfig")
    spec = _validate_robotics_evaluation_config(config)
    if config.workflow is None:
        if isinstance(spec.method, methods._AgentMethodSpec):
            spec = replace(spec, method=methods._single_agent_workflow(config, spec.method))
        return spec, {}
    verifiers = robotics_verification.resolve_verifier_specs(config)
    verifier_resources._fake_verifier_formats(verifiers)
    method = methods._validate_robotics_workflow_options(config, verifiers)
    if "vla_act" not in method.capabilities.tool_ids and config.policy is not None:
        raise ConfigError("policy is configured but no Workflow stage grants vla_act")
    return replace(spec, method=method), verifiers


def validate_composition_config(config):
    _resolve_composition_config(config)


def compose_robotics_evaluation_resources(
    config: RoboticsRunConfig,
    *,
    root: Path | None = None,
    workflow_replica_index: int | None = None,
    robodojo_worker: RoboDojoWorkerAssignment | None = None,
) -> RobotEvaluationResources:
    """Acquire one run-scoped robotics method without resetting the simulator.

    ``root`` is the run root the caller resolved, which a ``workdir`` argument
    can move off ``output.directory``. Only memory reads it, and only so its
    journal stays with the run whose Episodes it describes.
    """

    if (
        config.workflow is not None
        and config.workflow.ensemble is not None
        and workflow_replica_index is None
    ):
        raise ConfigError(
            "compose one Robotics ensemble replica at a time; use "
            "run_robotics_evaluation for ensemble orchestration"
        )
    if workflow_replica_index is not None and (
        isinstance(workflow_replica_index, bool)
        or not isinstance(workflow_replica_index, int)
        or config.workflow is None
        or config.workflow.ensemble is None
        or not 0 <= workflow_replica_index < config.workflow.ensemble.replicas
    ):
        raise ConfigError("workflow_replica_index must select a configured ensemble replica")

    resolved, verifier_specs = _resolve_composition_config(config)
    if robodojo_worker is not None:
        services = resolved.robodojo_services
        if services is None or not services[1].get("shared"):
            raise ConfigError("Worker assignment requires shared RoboDojo deployment")
        first_port = services[0]["port"]
        if (
            type(robodojo_worker.port) is not int
            or not first_port <= robodojo_worker.port < first_port + config.execution.concurrency
            or not isinstance(robodojo_worker.server_id, str)
            or not robodojo_worker.server_id
        ):
            raise ConfigError("Invalid RoboDojo worker assignment")
    return _compose_resources(
        config,
        spec=resolved,
        verifier_specs=verifier_specs,
        root=root,
        workflow_replica_index=workflow_replica_index,
        robodojo_worker=robodojo_worker,
    )


def _thaw_resource(resource):
    return {"type": resource.type, "options": _thaw_json(resource.options)}
