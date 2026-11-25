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


"""Validate and build generic Environments and adapt their responses."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from alphaapollo.reasoning.agents.evidence import (
    generation_provenance_record as _generation_provenance_record,
)
from alphaapollo.reasoning.agents.evidence import (
    json_value as _json_value,
)
from alphaapollo.reasoning.agents.evidence import (
    wire_generation_tool_call as _wire_generation_tool_call,
)
from alphaapollo.tool_execution.environments.base import EnvironmentCleanupPending
from alphaapollo.tool_execution.tools import ToolCatalog, ToolSpec
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    _closed_options,
    _non_empty_string,
    _positive_int,
)

if TYPE_CHECKING:
    from alphaapollo.tool_execution.environments.default import ToolBridge


@dataclass(frozen=True, slots=True)
class _TextInit:
    observation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _TextTransition:
    observation: str
    reward: float
    done: bool
    success: bool | None
    response_format_valid: bool
    env_action_valid: bool
    termination_reason: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


class _TextOnlyEnvironment:
    """Portable no-tool Environment used by the offline composition test path."""

    def __init__(self) -> None:
        self._closed = False

    def init(self, _context: object) -> _TextInit:
        if self._closed:
            raise RuntimeError("text-only Environment is closed")
        return _TextInit()

    def step(self, _action: object) -> _TextTransition:
        if self._closed:
            raise RuntimeError("text-only Environment is closed")
        return _TextTransition(
            observation="",
            reward=0.0,
            done=True,
            success=None,
            response_format_valid=True,
            env_action_valid=True,
            termination_reason="model_output",
        )

    def project_response(self, response: object) -> str:
        """Project a text-only Generation response without teaching Runtime its shape."""

        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be a string")
        return content

    def continuation_messages(
        self, _response: object, transition: object
    ) -> tuple[Mapping[str, Any], ...]:
        if not bool(getattr(transition, "done", False)):
            raise RuntimeError("text-only Environment returned a non-terminal transition")
        return ()

    def terminate(self, _reason: str = "workflow_shutdown") -> None:
        return None

    def close(self) -> None:
        self._closed = True


class _OwnedEnvironment:
    """Make Runtime-owned Environment cleanup observable and idempotent."""

    def __init__(self, environment: object, execution_control=None) -> None:
        self._environment = environment
        self._closed = False
        self._execution_control = execution_control
        self._strict_cleanup = False
        self._close_error = None

    def tool_specs(self) -> tuple[ToolSpec, ...] | None:
        """Preserve the wrapped Environment's optional, possibly dynamic catalog."""
        describe = getattr(self._environment, "tool_specs", None)
        return describe() if callable(describe) else None

    def init(self, context: object) -> object:
        if self._execution_control is not None:
            self._execution_control.check()
        return self._environment.init(context)  # type: ignore[attr-defined, no-any-return]

    def bind_execution_control(self, control):
        bind = getattr(self._environment, "bind_execution_control", None)
        if callable(bind):
            bind(control)

    def step(self, action: object) -> object:
        if self._execution_control is not None:
            self._execution_control.check()
        return self._environment.step(action)  # type: ignore[attr-defined, no-any-return]

    def project_response(self, response: object) -> object:
        projector = getattr(self._environment, "project_response", None)
        if callable(projector):
            return projector(response)
        return _provider_response_action(response)

    def continuation_messages(
        self, response: object, transition: object
    ) -> tuple[Mapping[str, Any], ...]:
        continuation = getattr(self._environment, "continuation_messages", None)
        if callable(continuation):
            messages = continuation(response, transition)
            return _validate_continuation_messages(messages)
        return _default_continuation_messages(response, transition)

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        if self._closed:
            return
        terminate = getattr(self._environment, "terminate", None)
        if callable(terminate):
            terminate(reason)

    def close(self) -> None:
        if self._closed:
            if self._strict_cleanup and self._close_error is not None:
                raise self._close_error
            return
        self._closed = True
        close = getattr(self._environment, "close", None)
        try:
            if callable(close):
                close()
        except EnvironmentCleanupPending:
            self._closed = False
            raise
        except Exception as error:
            self._close_error = error
            if self._execution_control is not None:
                self._execution_control.cleanup_errors.append("Environment close failed.")
            raise
        finally:
            if self._execution_control is not None:
                session = getattr(self._environment, "_session", None)
                self._execution_control.cleanup_errors.extend(
                    getattr(session, "cleanup_errors", ())
                )
        if self._strict_cleanup:
            session = getattr(self._environment, "_session", None)
            if getattr(session, "cleanup_errors", ()):
                self._close_error = RuntimeError(
                    "Environment reported unacknowledged cleanup errors"
                )
                raise self._close_error


def _provider_response_action(response: object) -> dict[str, Any]:
    """Losslessly project #185's response into #175's provider-response ingress."""

    message = _generation_response_message(response)
    action: dict[str, Any] = {
        "id": getattr(response, "request_id", None),
        "choices": [
            {
                "message": message,
                "finish_reason": getattr(response, "finish_reason", None),
            }
        ],
        "usage": dict(getattr(response, "usage", {}) or {}),
        "backend_metadata": dict(getattr(response, "backend_metadata", {}) or {}),
    }
    for name in (
        "prompt_token_ids",
        "response_token_ids",
        "response_logprobs",
        "provenance",
    ):
        value = getattr(response, name, None)
        if value is not None:
            action[name] = (
                _generation_provenance_record(value) if name == "provenance" else _json_value(value)
            )
    return action


def _generation_response_message(response: object) -> dict[str, Any]:
    content = getattr(response, "content", None)
    if not isinstance(content, str):
        raise TypeError("Generation response content must be a string")
    message: dict[str, Any] = {"role": "assistant", "content": content}
    reasoning = getattr(response, "reasoning_content", None)
    if isinstance(reasoning, str):
        message["reasoning_content"] = reasoning
    raw_calls = getattr(response, "tool_calls", ()) or ()
    if isinstance(raw_calls, (str, bytes)) or not isinstance(raw_calls, Sequence):
        raise TypeError("Generation response tool_calls must be a sequence")
    if raw_calls:
        message["tool_calls"] = [_wire_generation_tool_call(call) for call in raw_calls]
    return message


def _default_continuation_messages(
    response: object, transition: object
) -> tuple[Mapping[str, Any], ...]:
    if bool(getattr(transition, "done", False)):
        return ()
    observation = str(getattr(transition, "observation", "") or "")
    assistant = _generation_response_message(response)
    calls = assistant.get("tool_calls", [])
    metadata = getattr(transition, "metadata", {}) or {}
    if metadata.get("tool_invocations_schema_version") == 2:
        from alphaapollo.tool_execution.environments.default.turn import turn_continuation

        return turn_continuation(assistant, transition)
    request = metadata.get("tool_request") if isinstance(metadata, Mapping) else None
    call_id = request.get("call_id") if isinstance(request, Mapping) else None
    matching = [call for call in calls if call.get("id") == call_id]
    if len(matching) == 1 and isinstance(call_id, str) and call_id:
        assistant["tool_calls"] = matching
        return (
            assistant,
            {"role": "tool", "tool_call_id": call_id, "content": observation},
        )
    assistant.pop("tool_calls", None)
    return (assistant, {"role": "user", "content": observation})


def _validate_continuation_messages(value: object) -> tuple[Mapping[str, Any], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("Environment continuation_messages must return a sequence")
    messages: list[Mapping[str, Any]] = []
    for message in value:
        if not isinstance(message, Mapping):
            raise TypeError("Environment continuation messages must be mappings")
        messages.append(dict(message))
    return tuple(messages)


def _validate_environment_resource(resource: ResourceConfig) -> None:
    if resource.type in {"local_readonly", "local_scoped", "local_python"}:
        from alphaapollo.tool_execution.tools.readonly import validate_workspace

        options = _closed_options(
            resource.options,
            allowed={"workspace_root", "files", "max_tool_calls"}
            | ({"edit_file", "test_file"} if resource.type == "local_scoped" else set())
            | ({"python_image"} if resource.type == "local_python" else set()),
            required={"workspace_root", "files"},
            where="environment.options",
        )
        try:
            validate_workspace(options["workspace_root"], options["files"])
            if resource.type == "local_python":
                from alphaapollo.tool_execution.sandbox.approved_python import validate_image

                validate_image(options.get("python_image"))
            if resource.type == "local_scoped":
                from alphaapollo.tool_execution.tools.scoped import validate_scoped

                validate_scoped(options)
            count = options.get("max_tool_calls", 3)
            if type(count) is not int or not 1 <= count <= 3:
                raise ValueError("local_readonly max_tool_calls must be 1–3")
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        return
    if resource.type in {"text_only", "none"}:
        _closed_options(
            resource.options,
            allowed=set(),
            required=set(),
            where="environment.options",
        )
        return
    if resource.type == "circle_packing":
        from alphaapollo.workflows.setup.math.resources import validate_circle_packing

        validate_circle_packing(resource)
        return
    if resource.type == "appworld":
        options = _closed_options(
            resource.options,
            allowed={
                "root",
                "python_executable",
                "experiment_prefix",
                "max_steps",
                "execution_timeout_s",
                "startup_timeout_s",
                "safety_checks",
            },
            required={"root", "python_executable", "experiment_prefix"},
            where="environment.options",
        )
        for field in ("root", "python_executable", "experiment_prefix"):
            _non_empty_string(options[field], f"environment.options.{field}")
        _positive_int(options.get("max_steps", 40), "environment.options.max_steps")
        for field, default in (("execution_timeout_s", 100.0), ("startup_timeout_s", 60.0)):
            value = options.get(field, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ConfigError(f"environment.options.{field} must be finite and positive")
        if options.get("safety_checks", True) is not True:
            raise ConfigError("environment.options.safety_checks must be true")
        return
    if resource.type != "default":
        raise ConfigError(
            "environment.type must be 'appworld', 'circle_packing', 'default', "
            "'text_only', or 'none', "
            f"got {resource.type!r}"
        )
    options = _closed_options(
        resource.options,
        allowed={
            "max_steps",
            "max_tool_calls",
            "max_observation_stream_bytes",
            "tool_timeout_s",
            "execution_mode",
            "feedback_mode",
            "enable_python_code",
            "tool_executor",
        },
        required=set(),
        where="environment.options",
    )
    max_steps = options.get("max_steps")
    if max_steps is not None:
        _positive_int(max_steps, "environment.options.max_steps")
    max_tool_calls = options.get("max_tool_calls")
    if max_tool_calls is not None:
        _positive_int(max_tool_calls, "environment.options.max_tool_calls")
    if "max_observation_stream_bytes" in options:
        stream_bytes = options["max_observation_stream_bytes"]
        _positive_int(stream_bytes, "environment.options.max_observation_stream_bytes")
        if stream_bytes > 2 * 1024 * 1024:
            raise ConfigError("environment.options.max_observation_stream_bytes must be <= 2097152")
    timeout = options.get("tool_timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError("environment.options.tool_timeout_s must be finite and positive")
    _non_empty_string(
        options.get("execution_mode", "default"), "environment.options.execution_mode"
    )
    feedback_mode = options.get("feedback_mode", "differentiated")
    _non_empty_string(feedback_mode, "environment.options.feedback_mode")
    if feedback_mode not in {"differentiated", "generic", "missing"}:
        raise ConfigError(
            "environment.options.feedback_mode must be differentiated, generic, or missing"
        )
    enable_python_code = options.get("enable_python_code", False)
    if not isinstance(enable_python_code, bool):
        raise ConfigError("environment.options.enable_python_code must be a bool")
    tool_executor = options.get("tool_executor")
    if tool_executor is not None and tool_executor != "regina":
        raise ConfigError("environment.options.tool_executor must be 'regina' when set")
    if tool_executor == "regina" and enable_python_code:
        raise ConfigError(
            "environment.options.enable_python_code cannot be combined with tool_executor='regina'"
        )


def _build_environment(
    environment_type: str, options: Mapping[str, Any], task: object, *, execution_control=None
) -> object:
    if environment_type == "none":
        raise ConfigError(
            "environment.type 'none' was selected, but a runtime asked for an Environment"
        )
    if environment_type in {"local_readonly", "local_scoped", "local_python"}:
        from alphaapollo.tool_execution.environments.default import (
            DefaultEnvironment,
            ExecutorToolBridge,
        )
        from alphaapollo.tool_execution.tools.readonly import ReadOnlyWorkspaceExecutor

        if environment_type == "local_python":
            from alphaapollo.tool_execution.tools.approved_python import ApprovedPythonExecutor

            executor = ApprovedPythonExecutor(
                options["workspace_root"],
                options["files"],
                options["python_image"],
                execution_control,
            )
        elif environment_type == "local_scoped":
            from alphaapollo.tool_execution.tools.scoped import ScopedWorkspaceExecutor

            executor = ScopedWorkspaceExecutor(
                options["workspace_root"],
                options["files"],
                options["edit_file"],
                options["test_file"],
                execution_control,
            )
        else:
            executor = ReadOnlyWorkspaceExecutor(
                options["workspace_root"], options["files"], execution_control
            )
        return DefaultEnvironment(
            tool_bridge=ExecutorToolBridge(
                executor,
                max_tool_calls=options.get("max_tool_calls", 3),
                allowed_tool_ids=getattr(task, "tools", ()),
            ),
            max_steps=4,
            max_observation_stream_bytes=1024,
        )
    if environment_type == "text_only":
        environment: object = _TextOnlyEnvironment()
    elif environment_type == "appworld":
        from alphaapollo.tool_execution.environments.appworld import AppWorldEnvironment

        environment = AppWorldEnvironment(
            root=options["root"],
            python_executable=options["python_executable"],
            experiment_prefix=options["experiment_prefix"],
            max_steps=options.get("max_steps", 40),
            execution_timeout_s=options.get("execution_timeout_s", 100.0),
            startup_timeout_s=options.get("startup_timeout_s", 60.0),
            safety_checks=options.get("safety_checks", True),
        )
    elif environment_type == "circle_packing":
        from alphaapollo.workflows.setup.math.resources import build_circle_packing

        environment = build_circle_packing(options, execution_control=execution_control)
    else:
        from alphaapollo.tool_execution.environments.default import (
            DefaultEnvironment,
            TextOnlyToolBridge,
        )
        from alphaapollo.tool_execution.environments.default.projection import (
            MAX_OBSERVATION_STREAM_BYTES,
        )
        from alphaapollo.tool_execution.tools import INTERNAL_PYTHON_TOOL_ID

        allowed_tools = list(getattr(task, "tools", ()) or ())
        if options.get("enable_python_code", False):
            allowed_tools.append(INTERNAL_PYTHON_TOOL_ID)
        allowed_tools = list(dict.fromkeys(allowed_tools))
        if allowed_tools and options.get("tool_executor") == "regina":
            from alphaapollo.domains.math.tools import ReginaToolExecutor
            from alphaapollo.tool_execution.environments.default import ExecutorToolBridge

            tool_bridge = ExecutorToolBridge(
                ReginaToolExecutor(),
                max_tool_calls=options.get("max_tool_calls"),
                allowed_tool_ids=allowed_tools,
            )
        elif allowed_tools:
            tool_bridge = _default_tool_bridge(
                allowed_tools,
                max_tool_calls=options.get("max_tool_calls"),
                allow_internal_tools=options.get("enable_python_code", False),
            )
        else:
            tool_bridge = TextOnlyToolBridge()

        # ``DefaultEnvironment.grader_id`` is deliberately not wired here.
        # It makes the Environment produce reward from the gold answer, which
        # puts gold inside the process running the model -- a training
        # affordance, and the opposite of what this package guarantees. So
        # ``_validate_environment_resource`` does not list ``grader_id`` among
        # the accepted ``environment.options`` at all, with or without a
        # ``scoring`` block, and passing it through here would be reading a key
        # that composition has already refused. Granting it later is a
        # deliberate change that has to answer the leak question first.
        environment = DefaultEnvironment(
            tool_bridge=tool_bridge,
            max_steps=options.get("max_steps"),
            tool_timeout_s=options.get("tool_timeout_s"),
            execution_mode=options.get("execution_mode", "default"),
            feedback_mode=options.get("feedback_mode", "differentiated"),
            max_observation_stream_bytes=options.get(
                "max_observation_stream_bytes", MAX_OBSERVATION_STREAM_BYTES
            ),
        )
    return environment


def _default_tool_bridge(
    tool_ids: Sequence[str], *, max_tool_calls: int | None, allow_internal_tools: bool = False
) -> ToolBridge:
    """Keep sandbox and network execution separate under one role-owned budget."""
    from contextlib import ExitStack

    from alphaapollo.domains.math.tools import (
        PYTHON_EXECUTE_SPEC,
        PYTHON_EXECUTE_TOOL_ID,
        PythonExecuteTool,
    )
    from alphaapollo.tool_execution import ExecutionRuntime, ToolGateway
    from alphaapollo.tool_execution.environments.default import (
        ExecutorToolBridge,
        GatewayToolBridge,
        RoutedToolBridge,
    )
    from alphaapollo.tool_execution.tools import ToolCatalog, list_tool_specs
    from alphaapollo.tool_execution.tools.web import (
        WEB_TOOL_IDS,
        WEB_TOOL_SPECS,
        WebToolExecutor,
    )

    web_ids = tuple(tool_id for tool_id in tool_ids if tool_id in WEB_TOOL_IDS)
    sandbox_ids = tuple(tool_id for tool_id in tool_ids if tool_id not in WEB_TOOL_IDS)
    with ExitStack() as cleanup:
        routes: dict[str, ToolBridge] = {}
        if web_ids:
            web_bridge = ExecutorToolBridge(
                WebToolExecutor.from_environment(web_ids), allowed_tool_ids=web_ids
            )
            cleanup.callback(web_bridge.close)
            routes.update({tool_id: web_bridge for tool_id in web_ids})
        if sandbox_ids:
            if PYTHON_EXECUTE_TOOL_ID in sandbox_ids:
                runtime = ExecutionRuntime(
                    catalog=ToolCatalog(
                        (*list_tool_specs(include_internal=True), PYTHON_EXECUTE_SPEC)
                    ),
                    additional_tools=(PythonExecuteTool(),),
                )
            else:
                runtime = ExecutionRuntime()
            sandbox_bridge = GatewayToolBridge(
                ToolGateway(runtime=runtime),
                max_tool_calls=None if web_ids else max_tool_calls,
                allowed_tool_ids=sandbox_ids,
            )
            cleanup.callback(sandbox_bridge.close)
            if not web_ids:
                cleanup.pop_all()
                return sandbox_bridge
            routes.update({tool_id: sandbox_bridge for tool_id in sandbox_ids})
        bridge = RoutedToolBridge(
            routes,
            catalog=ToolCatalog(
                (*list_tool_specs(include_internal=True), PYTHON_EXECUTE_SPEC, *WEB_TOOL_SPECS)
            ),
            max_tool_calls=max_tool_calls,
            allow_internal_tools=allow_internal_tools,
        )
        cleanup.pop_all()
        return bridge


def _tool_schemas(
    catalog: ToolCatalog, tool_ids: Sequence[str], *, runtime_name: str
) -> tuple[Mapping[str, Any], ...]:
    schemas: list[Mapping[str, Any]] = []
    for tool_id in tool_ids:
        try:
            spec = catalog.get(tool_id)
        except KeyError as exc:
            raise ConfigError(
                f"runtime {runtime_name!r} references unknown tool {tool_id!r}"
            ) from exc
        if not spec.model_visible:
            raise ConfigError(
                f"runtime {runtime_name!r} tool {tool_id!r} is not a native model tool"
            )
        schemas.append(spec.to_openai_tool())
    return tuple(schemas)
