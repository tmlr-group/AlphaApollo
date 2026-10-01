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
from alphaapollo.reasoning.robotics.profile import (
    PROFILE_OWNED_OPTION_KEYS as _PROFILE_OWNED_OPTION_KEYS,
)
from alphaapollo.workflows._resources import lifecycle as lifecycle_resources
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
        "robodojo": (480, 640),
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
            f"{profile.benchmark!r} must be {official_resolution[0]}x{official_resolution[1]}"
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
    if profile.benchmark == "robodojo" or backend.type == "robodojo":
        from alphaapollo.workflows._robotics.robodojo import validate_config

        if options.get("artifact_root") is None:
            raise ConfigError("RoboDojo evaluation requires artifact_root")
        validate_config(config)
        return
    if (
        backend.type == "libero"
        and profile.benchmark in {"libero", "liberopro"}
        and profile.initial_state_selection != "task_stream"
    ):
        raise ConfigError(
            "harness-backed LIBERO evaluations require "
            "evaluation_profile.initial_state_selection='task_stream'"
        )
    if driver_type == "fake":
        methods._fake_evaluation_method_spec(config.driver)
        if backend.type != "fake":
            raise ConfigError("fake robotics evaluation requires a fake Backend")
        if config.execution.scope != "diagnostic":
            raise ConfigError("fake robotics evaluation can only request diagnostic scope")
        return

    if backend.type not in {"libero", "robocasa"}:
        raise ConfigError(
            f"robotics evaluation {driver_type} driver requires a LIBERO or RoboCasa "
            f"Backend, got {backend.type!r}"
        )
    if backend.type == "robocasa" and config.execution.scope != "diagnostic":
        raise ConfigError(
            "RoboCasa harness runtime/assets require verification; use diagnostic scope"
        )
    if profile.invalid_episode_retries != 0:
        raise ConfigError(
            "real robotics evaluation requires "
            "evaluation_profile.invalid_episode_retries=0 because the current Backend "
            "cannot replay the same seeded task environment for an invalid retry"
        )
    adapter_identity = deployment_resources._openpi_adapter_for_benchmark(profile.benchmark)[0]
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
        if driver_type != "agent" or config.workflow is not None:
            raise ConfigError(f"robotics evaluation {driver_type} driver requires deployment")
        if config.execution.scope != "diagnostic":
            raise ConfigError("robotics evaluation without VLA deployment is diagnostic-only")
        methods._validate_agent_method_options(config)
        return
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
    finish_episode: Callable | None = None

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
    method_spec = None
    if config.driver.type == "agent":
        method_spec = (
            methods._validate_robotics_workflow_options(config, verifier_specs)
            if config.workflow is not None
            else methods._validate_agent_method_options(config)
        )
    pi_configured_default, pi_runner_version = methods._probe_agent_runtime(
        method_spec if isinstance(method_spec, methods._AgentMethodSpec) else None
    )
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

    assert config.evaluation_profile is not None
    profile = config.evaluation_profile
    # The Profile owns the policy cutoff, with room for settling and the
    # final policy step regardless of which action tool the Agent chooses.
    native_options = (
        {
            "native_horizon": max(s.policy_horizon for s in profile.suites)
            + profile.settling_steps
            + 1
        }
        if backend_resource.type == "libero"
        else {}
    )
    if config.deployment is None:
        from alphaapollo.common.execution.workspace import ArtifactStore

        store = ArtifactStore(Path(str(config.environment.options["artifact_root"])))
        owned: list[object] = []
        try:
            evaluation_method, method = methods._build_evaluation_method(
                config,
                method_spec=method_spec,
                root=root,
                workflow_replica_index=workflow_replica_index,
                verifier_specs=verifier_specs,
                adapter=None,
                load_artifact=store.get,
                owned=owned,
                pi_configured_default=pi_configured_default,
                pi_runner_version=pi_runner_version,
            )
            owned.append(evaluation_method)
            backend_builder = (
                backends._libero_robot_backend
                if backend_resource.type == "libero"
                else backends._robocasa_robot_backend
            )
            backend_identity = {
                "type": backend_resource.type,
                "benchmark_revision": profile.benchmark_revision,
                "camera_height": profile.camera_height,
                "camera_width": profile.camera_width,
                "environment_version": backend_resource.options.get("environment_version"),
                "enable_depth": backend_resource.options.get("enable_depth", False),
                **native_options,
            }
            if backend_resource.type == "libero":
                from alphaapollo.common.execution.robotics.backends.harness import REVISION

                backend_identity.update(
                    adapter="harness",
                    harness_revision=REVISION,
                    diagnostic_only=False,
                    assets_verified=False,
                    verification_stage="reset",
                )
            return RobotEvaluationResources(
                driver=evaluation_method,
                method=method,
                adapter_identity={"type": "none"},
                deployment_identity={"type": "none"},
                backend_identity=backend_identity,
                checkpoint_identity_verified=False,
                _backend_factory=lambda: backend_builder(
                    config.environment.options["backend"],
                    artifact_store=store,
                    camera_height=profile.camera_height,
                    camera_width=profile.camera_width,
                    **native_options,
                ),
                _owned=owned,
            )
        except BaseException:
            lifecycle_resources._shutdown_resources(owned)
            raise
    owned: list[object] = []
    finish_episode = None
    try:
        if backend_resource.type == "robodojo":
            from alphaapollo.common.execution.robotics.backends import harness
            from alphaapollo.common.execution.robotics.backends.robodojo.contracts import (
                ACTION_LAYOUT,
                GPT_AS_POLICY_REVISION,
                OPENPI_REVISION,
                ROBODOJO_REVISION,
            )
            from alphaapollo.common.execution.robotics.backends.robodojo.session import (
                ManagedRoboDojoBackend,
            )
            from alphaapollo.common.execution.workspace import ArtifactStore
            from alphaapollo.common.generation.vla.serving.robodojo import RoboDojoPolicy
            from alphaapollo.reasoning.robotics.robodojo import finalize_robodojo
            from alphaapollo.workflows._robotics.robodojo import validate_config

            worker, policy_options = validate_config(config)
            store = ArtifactStore(Path(str(config.environment.options["artifact_root"])))
            policy = RoboDojoPolicy(options=policy_options, load_artifact=store.get)
            owned.append(policy)
            backend = ManagedRoboDojoBackend(
                worker=worker,
                policy=policy,
                root=root or config.output.directory,
                artifact_root=config.environment.options["artifact_root"],
                eval_seed=profile.simulator_seed,
            )
            owned.append(backend)
            backend_factory = lambda: backend  # noqa: E731
            fatal_adapter = RunScopedVLAAdapter(policy, close_policy=policy.close_transport)
            adapter_identity_dict = {
                "type": "robodojo_native",
                "action_layout": ACTION_LAYOUT.to_dict(),
                "openpi_source_revision": OPENPI_REVISION,
            }
            deployment_identity = {
                "type": "fresh_pair_per_episode",
                "checkpoint_sha256": policy_options["checkpoint_sha256"],
                "checkpoint_identity_verified": False,
                "policy_rng_seed": 0,
                "configuration_sha256": hashlib.sha256(
                    json.dumps(
                        {"worker": worker, "policy": policy_options}, sort_keys=True
                    ).encode()
                ).hexdigest(),
            }
            backend_identity = {
                "type": "robodojo",
                "adapter": "harness",
                "harness_revision": harness.REVISION,
                "benchmark_revision": ROBODOJO_REVISION,
                "gpt_as_policy_revision": GPT_AS_POLICY_REVISION,
                "panel_sha256": backend.panel["panel_sha256"],
                "diagnostic_only": True,
            }
            verified = False

            def finish_episode(result):
                return finalize_robodojo(result, backend.finish_episode())
        else:
            adapter_identity, adapter_class = deployment_resources._openpi_adapter_for_benchmark(
                config.evaluation_profile.benchmark
            )
            deployment = deployment_resources._openpi_deployment_spec(
                config.deployment, adapter_identity=adapter_identity
            )
            api_key = deployment_resources._deployment_api_key(deployment)
            managed = deployment_resources._start_managed_openpi(deployment)
            if managed is not None:
                owned.append(managed)
            from alphaapollo.common.execution.workspace import ArtifactStore
            from alphaapollo.common.generation.vla import OpenPIClientPolicy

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
                **native_options,
            }
            if backend_resource.type == "libero":
                from alphaapollo.common.execution.robotics.backends.harness import REVISION

                backend_identity.update(
                    adapter="harness",
                    harness_revision=REVISION,
                    diagnostic_only=False,
                    assets_verified=False,
                    verification_stage="reset",
                )
                backend_factory = lambda: backends._libero_robot_backend(  # noqa: E731
                    config.environment.options["backend"],
                    artifact_store=store,
                    camera_height=profile.camera_height,
                    camera_width=profile.camera_width,
                    **native_options,
                )
            elif backend_resource.type == "robocasa":
                from alphaapollo.common.execution.robotics.backends.harness import REVISION

                backend_identity.update(
                    adapter="harness", harness_revision=REVISION, diagnostic_only=True
                )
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
            adapter_identity_dict = adapter_identity.to_dict()

        evaluation_method, method = methods._build_evaluation_method(
            config,
            method_spec=method_spec,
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
            adapter_identity=adapter_identity_dict,
            deployment_identity=deployment_identity,
            backend_identity=backend_identity,
            checkpoint_identity_verified=verified,
            _backend_factory=backend_factory,
            _owned=owned,
            _fatal_adapter=fatal_adapter,
            finish_episode=finish_episode,
        )
    except BaseException:
        lifecycle_resources._shutdown_resources(owned)
        raise
