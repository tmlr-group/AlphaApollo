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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.robotics.evaluator import RunScopedVLAAdapter
from alphaapollo.reasoning.robotics.methods.agentic import PERCEPTION_TOOL_IDS
from alphaapollo.reasoning.robotics.profile import (
    PROFILE_OWNED_OPTION_KEYS as _PROFILE_OWNED_OPTION_KEYS,
)
from alphaapollo.workflows._resources import lifecycle as lifecycle_resources
from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._resources import verifier as verifier_resources
from alphaapollo.workflows._robotics import backends, methods
from alphaapollo.workflows._robotics import deployment as deployment_resources
from alphaapollo.workflows.config import (
    ConfigError,
    RunConfig,
    _closed_options,
    _nested_resource,
    _thaw_json,
)


def _validate_evaluation_profile_ownership(config: RunConfig) -> None:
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
    for name in ("deployment", "driver"):
        resource = getattr(config, name)
        if resource is not None:
            visit(_thaw_json(resource.options), f"{name}.options")
    if conflicts:
        raise ConfigError(
            "evaluation Profile is the only authority for benchmark semantics; remove "
            f"conflicting fields: {sorted(conflicts)}"
        )


def grants(config: RunConfig) -> set[str]:
    """Resolve the method's actual tools, including shared Workflow role grants."""
    if config.workflow is not None:
        resolved = verifier_resources._resolve_verifier_specs(config)
        workflow = runtime_resources._effective_workflow_config(config, resolved)
        return {tool for role in workflow.roles for tool in role.tools}
    assert config.driver is not None
    name = config.driver.options.get("runtime")
    if name not in config.runtimes:
        raise ConfigError(f"robotics Agent references unknown runtime {name!r}")
    return set(
        runtime_resources._configured_runtime_tools(
            config.runtimes[name], where=f"runtime {name!r}"
        )
    )


def harness(config: RunConfig) -> None:
    """Validate the protocol of the selected per-benchmark harness adapter."""
    profile = config.evaluation_profile
    assert profile is not None and config.driver is not None
    if config.execution.scope != "diagnostic":
        raise ConfigError("harness backend currently supports diagnostic scope only")
    if profile.benchmark == "robomme":
        backend = _nested_resource(
            config.environment.options["backend"], where="environment.options.backend"
        )
        if backend.type == "harness":
            _closed_options(
                backend.options, allowed=set(), where="environment.options.backend.options"
            )
        robomme(config)
        return
    if profile.benchmark not in {"libero", "liberopro", "robocasa"}:
        raise ConfigError("CALVIN requires a chain-aware VLA adapter and evaluation profile")
    backend = _nested_resource(
        config.environment.options["backend"], where="environment.options.backend"
    )
    if backend.type == "harness":
        if profile.benchmark == "robocasa":
            backends._validate_robocasa_backend_options(backend.options)
        else:
            backends._validate_libero_backend_options(backend.options)
    if config.driver.type == "agent" and backend.type != "remote":
        tools = grants(config)
        geometry = set(tools) & {*PERCEPTION_TOOL_IDS, "view_camera_meta", "back_project"}
        if geometry and not backend.options.get("enable_depth", False):
            raise ConfigError("Agent geometry tools require backend.options.enable_depth=true")


def robomme(config: RunConfig) -> None:
    profile = config.evaluation_profile
    assert profile is not None and config.driver is not None
    if config.execution.scope != "diagnostic":
        raise ConfigError("RoboMME runtime/assets require verification; use diagnostic scope")
    if config.memory is not None:
        raise ConfigError("RoboMME forbids cross-episode memory recall")
    if (
        profile.settling_steps != 0
        or profile.replan_steps != 16
        or profile.prediction_horizon != 20
    ):
        raise ConfigError("RoboMME requires zero settling, 20 predictions and 16-action prefixes")
    if (
        profile.simulator_seed_scope != "episode"
        or profile.initial_state_selection != "rollout_index"
    ):
        raise ConfigError("RoboMME requires fixed episode identities and episode seeds")
    if any(suite.policy_horizon != 1301 for suite in profile.suites):
        raise ConfigError("RoboMME external action 1301 is the native recipe timeout boundary")
    if config.driver.type == "agent":
        tools = grants(config)
        allowed = {"vla_act", "finish", "view_env_state", "review_history", "inspect_image"}
        if tools - allowed:
            raise ConfigError(
                f"RoboMME public protocol does not support tools {sorted(tools - allowed)}"
            )
        if not {"review_history", "inspect_image"} <= tools:
            raise ConfigError(
                "RoboMME Agent requires review_history and inspect_image "
                "for complete conditioning access"
            )


def _validate_robotics_evaluation_config(config: RunConfig) -> None:
    _validate_evaluation_profile_ownership(config)
    profile = config.evaluation_profile
    assert profile is not None
    if config.execution.scope == "formal" and not profile.formal_suite_names:
        raise ConfigError(
            "formal robotics evaluation requires at least one Profile Suite with formal_score=true"
        )
    official_resolution = {
        "libero": (256, 256),
        "liberopro": (256, 256),
        # RoboCasa365's official eval render resolution: the reference-fork
        # eval builds envs through the GR00T-convention gym wrapper, which
        # hardcodes 256x256 (UPSTREAM.md records the adjudication).
        "robocasa": (256, 256),
        "robomme": (256, 256),
    }.get(profile.benchmark)
    if official_resolution is None:
        raise ConfigError(
            f"robotics evaluation has no official render resolution for benchmark "
            f"{profile.benchmark!r}"
        )
    if (profile.camera_height, profile.camera_width) != official_resolution:
        raise ConfigError(
            "robotics evaluation cannot enact a custom render resolution; "
            f"evaluation_profile.camera_height and camera_width for benchmark "
            f"{profile.benchmark!r} must both be {official_resolution[0]}"
        )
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
    driver_type = config.driver.type
    backend = _nested_resource(options["backend"], where="environment.options.backend")
    if driver_type == "fake":
        methods._fake_evaluation_method_spec(config.driver)
        if backend.type != "fake":
            raise ConfigError("fake robotics evaluation requires a fake Backend")
        if config.execution.scope != "diagnostic":
            raise ConfigError("fake robotics evaluation can only request diagnostic scope")
        return

    if backend.type == "harness" or (
        backend.type == "remote" and backend.options.get("adapter") == "harness"
    ):
        harness(config)
    if backend.type == "remote":
        if profile.benchmark not in {"libero", "liberopro", "robocasa", "robomme", "calvin"}:
            raise ConfigError("remote evaluation supports LIBERO, LIBERO-Pro, RoboCasa and RoboMME")
        if backend.options.get("version", 1) != 2:
            raise ConfigError("robotics evaluation requires explicit remote protocol version=2")
        if config.execution.scope != "diagnostic":
            raise ConfigError(
                "remote evaluation requires diagnostic scope until runtime pins are verified"
            )
    if profile.benchmark == "robomme":
        robomme(config)
    if backend.type not in {"libero", "robocasa", "harness", "remote", "robomme"}:
        raise ConfigError(
            f"robotics evaluation {driver_type} driver requires a LIBERO or RoboCasa "
            f"Backend, got {backend.type!r}"
        )
    if profile.invalid_episode_retries != 0:
        raise ConfigError(
            "real robotics evaluation requires "
            "evaluation_profile.invalid_episode_retries=0 because the current Backend "
            "cannot replay the same seeded task environment for an invalid retry"
        )
    adapter_identity = deployment_resources._openpi_adapter_for_benchmark(profile.benchmark)[0]
    if profile.prediction_horizon != adapter_identity.native_action_chunk_size:
        raise ConfigError(
            "evaluation_profile.prediction_horizon must match the "
            f"{profile.benchmark!r} OpenPI adapter native chunk size "
            f"{adapter_identity.native_action_chunk_size}"
        )
    if options.get("artifact_root") is None:
        raise ConfigError("real robotics evaluation requires environment.options.artifact_root")
    if config.execution.concurrency != 1:
        raise ConfigError("real robotics evaluation requires execution.concurrency=1")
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
    if config.deployment is None:
        raise ConfigError(f"robotics evaluation {driver_type} driver requires deployment")
    deployment_resources._openpi_deployment_spec(
        config.deployment, adapter_identity=adapter_identity
    )

    if driver_type == "direct":
        _closed_options(
            config.driver.options,
            allowed=set(),
            required=set(),
            where="driver.options",
        )
        return

    if driver_type != "agent":  # RunConfig normally rejects this first.
        raise ConfigError("robotics evaluation driver.type must be fake, direct, or agent")
    if config.workflow is not None:
        return
    methods._validate_agent_method_options(config)


@dataclass(slots=True)
class RobotEvaluationResources:
    """Lifecycle-owned Backend and method for robotics evaluation."""

    driver: object
    method: Mapping[str, Any]
    adapter_identity: Mapping[str, Any]
    deployment_identity: Mapping[str, Any]
    backend_identity: Mapping[str, Any]
    checkpoint_identity_verified: bool
    _backend_factory: Callable[[], object]
    _owned: list[object]
    _fatal_adapter: RunScopedVLAAdapter | None = None
    _backend: object | None = None
    _closed: bool = False

    @property
    def backend(self) -> object:
        return self.activate_backend()

    @property
    def evaluation_method(self) -> object:
        """Return the Reasoning method under its canonical vocabulary."""

        return self.driver

    @property
    def fatal_error(self) -> BaseException | None:
        return None if self._fatal_adapter is None else self._fatal_adapter.fatal_error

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


def compose_robotics_evaluation_resources(
    config: RunConfig,
    *,
    root: Path | None = None,
    workflow_replica_index: int | None = None,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
) -> RobotEvaluationResources:
    """Acquire a validated run-scoped method without resetting the simulator.

    The public entry point completes composition validation and supplies the
    resolved Verifier bindings before this function acquires any resource.

    ``root`` is the run root the caller resolved, which a ``workdir`` argument
    can move off ``output.directory``. Only memory reads it, and only so its
    journal stays with the run whose Episodes it describes.
    """

    backend_resource = _nested_resource(
        config.environment.options["backend"], where="environment.options.backend"
    )
    assert config.driver is not None
    pi_configured_default, pi_runner_version = methods._probe_agent_runtime(config)
    if config.driver.type == "fake":
        evaluation_method, method = methods._build_fake_evaluation_method(config.driver)
        backend_options = _thaw_json(backend_resource.options)
        return RobotEvaluationResources(
            driver=evaluation_method,
            method=method,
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

    assert config.deployment is not None and config.evaluation_profile is not None
    from alphaapollo.common.execution.workspace import ArtifactStore

    store = ArtifactStore(Path(str(config.environment.options["artifact_root"])))
    remote_capabilities = None
    if backend_resource.type == "remote":
        probe = backends._remote_robot_backend(
            config.environment.options["backend"], artifact_store=store
        )
        try:
            remote_capabilities = probe.probe()
            if remote_capabilities.get("backend") != "harness":
                raise ConfigError("remote evaluation requires a harness worker; native was removed")
            harness(config)
            if config.evaluation_profile.benchmark in {"libero", "liberopro"}:
                if (
                    remote_capabilities.get("seed_scope")
                    != config.evaluation_profile.simulator_seed_scope
                ):
                    raise ConfigError(
                        "remote worker seed_scope does not match the evaluation profile"
                    )
                if remote_capabilities.get("gripper_rule") not in {"sign", "continuous"}:
                    raise ConfigError("remote worker must advertise its LIBERO gripper_rule")
            if remote_capabilities.get("benchmark") not in {
                config.evaluation_profile.benchmark,
            }:
                raise ConfigError("remote worker benchmark does not match the evaluation profile")
            if config.driver.type == "agent":
                tools = grants(config)
                if tools & {
                    *PERCEPTION_TOOL_IDS,
                    "view_camera_meta",
                    "back_project",
                } and not remote_capabilities.get("geometry"):
                    raise ConfigError(
                        "remote worker lacks geometry required by the Agent tool grants"
                    )
        finally:
            probe.close()
    adapter_identity, adapter_class = deployment_resources._openpi_adapter_for_benchmark(
        config.evaluation_profile.benchmark
    )
    deployment = deployment_resources._openpi_deployment_spec(
        config.deployment, adapter_identity=adapter_identity
    )
    owned: list[object] = []
    try:
        api_key = deployment_resources._deployment_api_key(deployment)
        managed = deployment_resources._start_managed_openpi(deployment)
        if managed is not None:
            owned.append(managed)
        policy = deployment_resources.connect(
            deployment, adapter_identity, api_key=api_key, managed=managed
        )
        owned.append(policy)
        adapter = adapter_class(policy=policy, load_artifact=store.get)
        fatal_adapter = RunScopedVLAAdapter(adapter, close_policy=policy.close)
        profile = config.evaluation_profile
        deployment_identity, verified = deployment_resources._resolved_openpi_identity(
            policy, deployment, managed
        )
        if config.execution.scope == "formal" and not verified:
            raise ConfigError(
                "formal robotics evaluation requires a content-verified OpenPI checkpoint; "
                "the current handshake reports checkpoint_identity_verified=false"
            )
        backend_identity = {
            "type": backend_resource.type,
            "benchmark_revision": profile.benchmark_revision,
            "camera_height": profile.camera_height,
            "camera_width": profile.camera_width,
            "environment_version": backend_resource.options.get("environment_version"),
            "enable_depth": backend_resource.options.get("enable_depth", False),
        }
        if backend_resource.type == "remote":
            backend_identity.update(capabilities=remote_capabilities)

            def backend_factory():
                backend = backends._remote_robot_backend(
                    config.environment.options["backend"], artifact_store=store
                )
                try:
                    if backend.probe() != remote_capabilities:
                        raise ConfigError("remote worker capabilities changed after preflight")
                    return backend
                except BaseException:
                    backend.close()
                    raise
        elif backend_resource.type == "robomme":
            from alphaapollo.common.execution.robotics.backends.harness import REVISION
            from alphaapollo.common.execution.robotics.backends.robomme import (
                RoboMMEBackend,
            )

            backend_identity.update(
                adapter="harness",
                harness_revision=REVISION,
                step_unit="external_action",
                conditioning="native_reset",
                geometry=False,
                assets_verified=False,
            )
            backend_factory = lambda: RoboMMEBackend(artifact_store=store)  # noqa: E731
        elif backend_resource.type == "harness":
            from alphaapollo.common.execution.robotics.backends.harness import REVISION
            from alphaapollo.common.execution.robotics.backends.robomme import RoboMMEBackend

            domain = "libero" if profile.benchmark in {"libero", "liberopro"} else profile.benchmark
            selected = {"type": domain, "options": dict(backend_resource.options)}
            backend_identity.update(
                harness_revision=REVISION,
                diagnostic_only=True,
                simulator_seed_scope=profile.simulator_seed_scope,
                settling_owner="controller",
                geometry=bool(backend_resource.options.get("enable_depth", False)),
                simulator_revision_verified=False,
            )
            if domain == "libero":
                backend_identity["gripper_rule"] = "negative_open_nonnegative_close"
                backend_factory = lambda: backends._libero_robot_backend(  # noqa: E731
                    selected,
                    artifact_store=store,
                    benchmark=profile.benchmark,
                    camera_height=profile.camera_height,
                    camera_width=profile.camera_width,
                    seed_scope=profile.simulator_seed_scope,
                    gripper_rule="sign",
                )
            elif domain == "robocasa":
                backend_factory = lambda: backends._robocasa_robot_backend(  # noqa: E731
                    selected,
                    artifact_store=store,
                    camera_height=profile.camera_height,
                    camera_width=profile.camera_width,
                )
            else:
                backend_identity.update(step_unit="external_action", conditioning="native_reset")
                backend_factory = lambda: RoboMMEBackend(artifact_store=store)  # noqa: E731
        elif backend_resource.type == "libero":
            from alphaapollo.common.execution.robotics.backends.harness import REVISION

            backend_identity.update(
                adapter="harness",
                harness_revision=REVISION,
                gripper_rule="continuous",
                simulator_seed_scope=profile.simulator_seed_scope,
            )
            backend_factory = lambda: backends._libero_robot_backend(  # noqa: E731
                config.environment.options["backend"],
                artifact_store=store,
                benchmark=profile.benchmark,
                seed_scope=profile.simulator_seed_scope,
                camera_height=profile.camera_height,
                camera_width=profile.camera_width,
            )
        elif backend_resource.type == "robocasa":
            from alphaapollo.common.execution.robotics.backends.harness import REVISION

            backend_identity.update(adapter="harness", harness_revision=REVISION)
            backend_factory = lambda: backends._robocasa_robot_backend(  # noqa: E731
                config.environment.options["backend"],
                artifact_store=store,
                camera_height=profile.camera_height,
                camera_width=profile.camera_width,
            )
        else:
            raise ConfigError(
                "robotics evaluation composes LIBERO and RoboCasa backends only, "
                f"got {backend_resource.type!r}"
            )

        evaluation_method, method = methods._build_evaluation_method(
            config,
            root=root,
            workflow_replica_index=workflow_replica_index,
            verifier_specs=verifier_specs,
            adapter=fatal_adapter,
            load_artifact=store.get,
            owned=owned,
            pi_configured_default=pi_configured_default,
            pi_runner_version=pi_runner_version,
        )
        owned.append(evaluation_method)
        return RobotEvaluationResources(
            driver=evaluation_method,
            method=method,
            adapter_identity=adapter_identity.to_dict(),
            deployment_identity=deployment_identity,
            backend_identity=backend_identity,
            checkpoint_identity_verified=verified,
            _backend_factory=backend_factory,
            _owned=owned,
            _fatal_adapter=fatal_adapter,
        )
    except BaseException:
        lifecycle_resources._shutdown_resources(owned)
        raise
