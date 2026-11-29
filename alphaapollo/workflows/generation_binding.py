"""Explicit process-local generation resource injection for ordinary Workflows.

New Core execution interfaces are imported only for an opted-in binding, so
unbound execution retains its existing package compatibility and defaults.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from alphacore.generation.base import BackendCapabilities, GenerationBackend, GenerationResponse

from alphaapollo.reasoning.agents.native_scheduling import NativeSchedulingOptions
from alphaapollo.workflows.config import ConfigError

if TYPE_CHECKING:
    from alphacore.execution.concurrency import ResourceOwner


@dataclass(frozen=True)
class WorkflowGenerationBinding:
    """Borrow one owner; map every referenced Native runtime to a resource ID."""

    owner: ResourceOwner
    runtimes: Mapping[str, str]
    scheduling: Mapping[str, NativeSchedulingOptions] = field(default_factory=dict)
    role_resource: str | None = None

    def __post_init__(self):
        try:
            from alphacore.execution.concurrency import ResourceOwner
            from alphacore.generation.dispatch import GenerationDispatcher  # noqa: F401
        except ImportError as error:
            raise ConfigError(
                "Generation binding requires Core managed-dispatch support"
            ) from error
        if not isinstance(self.owner, ResourceOwner):
            raise TypeError("generation binding owner must be a ResourceOwner")
        if not isinstance(self.runtimes, Mapping) or not self.runtimes:
            raise ConfigError("generation binding requires a nonempty runtime/resource mapping")
        copied = dict(self.runtimes)
        for runtime, resource in copied.items():
            if not isinstance(runtime, str) or not runtime.strip():
                raise ConfigError("generation binding runtime names must be nonempty strings")
            try:
                self.owner.resource_limits(resource)
            except ValueError as error:
                raise ConfigError(str(error)) from error
        object.__setattr__(self, "runtimes", MappingProxyType(copied))
        if self.role_resource is not None:
            try:
                self.owner.resource_limits(self.role_resource)
            except ValueError as error:
                raise ConfigError(str(error)) from error
            if self.role_resource in copied.values():
                raise ConfigError(
                    "role and generation resources must be distinct to avoid deadlock"
                )
        if not isinstance(self.scheduling, Mapping):
            raise ConfigError("generation binding scheduling must be a runtime/options mapping")
        scheduling = dict(self.scheduling)
        if set(scheduling).difference(copied) or any(
            not isinstance(value, NativeSchedulingOptions) for value in scheduling.values()
        ):
            raise ConfigError("scheduling must name bound runtimes and use NativeSchedulingOptions")
        object.__setattr__(self, "scheduling", MappingProxyType(scheduling))

    def validate(self, config, resolved_runtimes):
        native = {
            name for name, spec in resolved_runtimes.items() if spec.resource.type == "alphaapollo"
        }
        if config.workflow.parallel is not None:
            if self.role_resource is None:
                raise ConfigError("parallel workflow requires a shared role_resource")
            self.owner.resource_limits(self.role_resource)
            if self.role_resource in self.runtimes.values():
                raise ConfigError(
                    "role and generation resources must be distinct to avoid deadlock"
                )
            if any(spec.resource.type != "alphaapollo" for spec in resolved_runtimes.values()):
                raise ConfigError("parallel workflow currently requires Native runtimes")
            if any(
                self.scheduling.get(name, NativeSchedulingOptions()).mode != "independent"
                for name in native
            ):
                raise ConfigError("parallel workflow requires independent Native scheduling")
            if config.memory is not None:
                raise ConfigError("parallel workflow requires isolated fresh state without memory")
        if set(self.runtimes) != native:
            raise ConfigError(
                "generation binding must cover exactly the referenced Native runtimes"
            )
        if config.memory is not None:
            raise ConfigError(
                "generation binding requires fresh execution without persistent memory"
            )
        for name in native:
            spec = resolved_runtimes[name].backend
            if spec.type not in {"fake", "openai_compatible"}:
                raise ConfigError(f"runtime {name!r} backend does not support generation binding")
            if spec.options.get("local_profile") is not None:
                raise ConfigError("local profiles do not support managed generation binding")
            configured_backend = config.runtimes[name].options["backend"]
            if configured_backend.get("options", {}).get("transient_retries", 0):
                raise ConfigError("managed generation does not support transient_retries")
            if spec.type == "openai_compatible" and spec.options["max_retries"] != 0:
                raise ConfigError("generation binding requires OpenAI max_retries=0")

    def session(self, execution_control=None):
        return _GenerationSession(self, execution_control)


class _FakeGenerationBackend(GenerationBackend):
    """Declare Apollo's deterministic fake as local, without changing its legacy API."""

    def __init__(self, raw):
        self._raw = raw

    @property
    def capabilities(self):
        return BackendCapabilities(False, False, True, "local_engine")

    @property
    def dispatch_capabilities(self):
        from alphacore.generation.base import GenerationDispatchCapabilities

        return GenerationDispatchCapabilities("thread", remote=False)

    def _generate_batch(self, requests):
        return [
            GenerationResponse(
                request_id=r.request_id,
                group_id=r.group_id,
                sample_id=r.sample_id,
                content=r.content,
                reasoning_content=r.reasoning_content,
                finish_reason=r.finish_reason,
                tool_calls=r.tool_calls,
                usage=r.usage,
                backend_metadata=r.backend_metadata,
            )
            for r in self._raw.generate_batch(requests)
        ]

    def close(self):
        self._raw.close()


class _GenerationSession:
    def __init__(self, binding, execution_control):
        from alphacore.execution.cancellation import OperationControl

        if execution_control is not None and not callable(
            getattr(execution_control, "add_callback", None)
        ):
            raise ConfigError("managed generation requires a subscribable execution control")
        self.binding, self.execution_control = binding, execution_control
        self.control = OperationControl(
            "apollo-generation", deadline=getattr(execution_control, "deadline", None)
        )
        self.unsubscribe = (
            None
            if execution_control is None
            else execution_control.add_callback(
                lambda: self.control.cancel("Apollo execution stopped")
            )
        )
        self.closed = False

    def wrap(self, name, backend, *, fake=False):
        from alphacore.generation.dispatch import GenerationDispatcher

        dispatcher = GenerationDispatcher(
            _FakeGenerationBackend(backend) if fake else backend,
            owner=self.binding.owner,
            resource=self.binding.runtimes[name],
            control=self.control,
            owns_backend=True,
        )
        bound = _ApolloGenerationBackend(
            dispatcher,
            self.execution_control,
            scheduling=self.binding.scheduling.get(name),
            role_identity=(
                None
                if self.binding.role_resource is None
                else {
                    "resource": self.binding.role_resource,
                    **asdict(self.binding.owner.resource_limits(self.binding.role_resource)),
                }
            ),
        )
        return bound

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.control.cancel("Apollo generation session closed")
        if self.unsubscribe is not None:
            self.unsubscribe()
        self.control.close()
        # The composition owns the bound backends; the injected owner remains
        # available to other invocations even if one invocation stops.


class _ApolloGenerationBackend:
    def __init__(self, dispatcher, execution_control, *, scheduling=None, role_identity=None):
        self.dispatcher = dispatcher
        self.backend = dispatcher.backend
        self.control = execution_control
        self.scheduling = scheduling
        self.role_identity = role_identity

    @property
    def capabilities(self):
        return self.backend.capabilities

    @property
    def run_identity(self):
        identity = self.backend.run_identity
        if self.scheduling is not None:
            identity = {**identity, "native_scheduling": asdict(self.scheduling)}
        if self.role_identity is not None:
            identity = {**identity, "workflow_role_admission": dict(self.role_identity)}
        return identity

    def generate(self, request):
        return self.generate_batch([request])[0]

    def generate_batch(self, requests):
        from alphacore.execution.cancellation import OperationCancelled

        from alphaapollo.tool_execution.control import StopRequested

        try:
            return self.backend.generate_batch(requests)
        except OperationCancelled as error:
            raise StopRequested(str(error)) from error

    async def agenerate_batch(self, requests):
        from alphacore.execution.cancellation import OperationCancelled

        from alphaapollo.tool_execution.control import StopRequested

        try:
            return await self.backend.agenerate_batch(requests)
        except OperationCancelled as error:
            raise StopRequested(str(error)) from error

    async def agenerate(self, request):
        return (await self.agenerate_batch([request]))[0]

    def submit(self, request, *, control=None):
        return self.backend.submit(request, control=control)

    def terminate(self, reason="workflow_shutdown"):
        self.backend.terminate(reason)

    def close(self):
        from alphacore.generation.dispatch import GenerationCleanupError

        try:
            self.backend.close()
        except GenerationCleanupError as error:
            if self.control is not None:
                self.control.cleanup_unknown.extend(
                    operation_id
                    for operation_id in error.report.unresolved_operation_ids
                    if operation_id not in self.control.cleanup_unknown
                )
                self.control.cleanup_errors.extend(
                    str(e.error) for e in error.report.cleanup_errors
                )
            raise
