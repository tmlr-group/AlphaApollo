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

"""Runtime tool binding and concrete native/external Runtime construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from alphaapollo.reasoning.agents import AlphaApolloAgentRuntime
from alphaapollo.records._json import _freeze_json_mapping, _thaw_json
from alphaapollo.workflows.setup import lifecycle as lifecycle_resources
from alphaapollo.workflows.setup._runtime.backends import _build_backend
from alphaapollo.workflows.setup._runtime.external_session import (
    _external_session_options,
    _probe_external_session,
)
from alphaapollo.workflows.setup._runtime.specs import _facade_override, _ResolvedRuntime


def _bind_runtime_tools(
    name: str,
    spec: _ResolvedRuntime,
    tool_ids: Sequence[str],
    *,
    environment_backed: bool,
    where: str | None = None,
) -> _ResolvedRuntime:
    if spec.resource.type != "external":
        return spec
    where = f"runtime {name!r}" if where is None else where
    session_options_fn = _facade_override("_external_session_options", _external_session_options)
    probe_session_fn = _facade_override("_probe_external_session", _probe_external_session)
    session = session_options_fn(
        spec.resource, tool_ids, where=where, environment_backed=environment_backed
    )
    probe_session_fn(spec.options["agent"], session, where=f"{where}.options.session")
    return replace(
        spec,
        tool_ids=tuple(tool_ids),
        session_options=_freeze_json_mapping(session, f"{where}.options.session"),
    )


def _build_runtime(
    resolved: _ResolvedRuntime,
    *,
    environment_factory: Any,
    verifier_formats: Mapping[str, str],
    tools: Sequence[Mapping[str, Any]],
    event_observer=None,
    execution_control=None,
    generation_factory=None,
    scheduling=None,
) -> tuple[object, object | None]:
    options = _thaw_json(resolved.options)
    if resolved.resource.type == "external":
        return (
            _build_external_runtime(
                resolved,
                environment_factory=environment_factory,
            ),
            None,
        )
    assert resolved.backend is not None
    build_backend_fn = _facade_override("_build_backend", _build_backend)
    backend = build_backend_fn(
        resolved.backend,
        verifier_formats=verifier_formats,
        **({"event_observer": event_observer} if event_observer is not None else {}),
        **({"execution_control": execution_control} if execution_control is not None else {}),
        **({"managed": True} if generation_factory is not None else {}),
    )
    sampling = options["sampling"]
    try:
        if generation_factory is not None:
            backend = generation_factory(backend)
        runtime = AlphaApolloAgentRuntime(
            backend,
            model=options["model"],
            environment_factory=environment_factory,
            temperature=float(sampling["temperature"]),
            max_tokens=sampling["max_tokens"],
            top_p=float(sampling["top_p"]),
            max_turns=options["max_turns"],
            seed=sampling["seed"],
            tools=tools,
            tool_choice=sampling["tool_choice"],
            provider_options=sampling["provider_options"],
            image_history_messages=options["image_history_messages"],
            **({"event_observer": event_observer} if event_observer is not None else {}),
            **({"execution_control": execution_control} if execution_control is not None else {}),
            **(
                {
                    "scheduling": scheduling,
                    "generation_dispatcher": (
                        backend.dispatcher if scheduling.mode == "independent" else None
                    ),
                }
                if scheduling is not None
                else {}
            ),
        )
    except BaseException:
        lifecycle_resources._shutdown_resources((backend,))
        raise
    return runtime, backend


def _build_external_runtime(
    spec: _ResolvedRuntime,
    *,
    environment_factory: Any = None,
) -> object:
    from alphaapollo.reasoning.agents.external import session_factory
    from alphaapollo.reasoning.agents.external.bridge.tool_socket import open_runtime_tool_socket
    from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime

    options = spec.options
    assert spec.session_options is not None
    agent = options["agent"]
    tool_factory = None
    if options.get("environment_mode") == "final_response_with_tools":
        tool_factory = partial(open_runtime_tool_socket, spec.tool_ids)
    return ExternalAgentRuntime(
        session_factory(agent, _thaw_json(spec.session_options)),
        agent=agent,
        model=options["model"],
        workspace_root=options["workspace_root"],
        keep_workspaces=options["keep_workspaces"],
        candidate_file=options.get("candidate_file"),
        reuse_workspace=options["reuse_workspace"],
        concurrency=options["concurrency"],
        environment_factory=environment_factory,
        post_termination_grace_s=options["post_termination_grace_s"],
        reuse_session=options["reuse_session"],
        environment_mode=options["environment_mode"],
        tool_bridge_factory=tool_factory,
    )
