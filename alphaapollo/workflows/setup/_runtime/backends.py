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

"""Generation backend option validation and backend construction."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    _closed_options,
    _non_empty_string,
    _positive_int,
)
from alphaapollo.workflows.setup._runtime.specs import _facade_override
from alphaapollo.workflows.setup._runtime.transport import (
    _FakeBackend,
    _OwnedGenerationBackend,
)


def _validate_fake_backend_options(raw_options: object, *, where: str) -> ResourceConfig:
    options = _closed_options(
        raw_options,
        allowed={"text", "verdict", "feedback"},
        required=set(),
        where=f"{where}.options",
    )
    text = options.get("text")
    if text is not None and not isinstance(text, str):
        raise ConfigError(f"{where}.options.text must be a string or null")
    verdict = options.get("verdict", "pass")
    _non_empty_string(verdict, f"{where}.options.verdict")
    if verdict not in {"pass", "fail", "inconclusive"}:
        raise ConfigError(f"{where}.options.verdict must be pass, fail, or inconclusive")
    feedback = options.get("feedback", "fake verifier accepted")
    _non_empty_string(feedback, f"{where}.options.feedback")
    options.update(text=text, verdict=verdict, feedback=feedback)
    return ResourceConfig("fake", options)


def _validate_codex_subscription_backend_options(
    raw_options: object, *, where: str
) -> ResourceConfig:
    options = _closed_options(
        raw_options,
        allowed={"timeout_s", "max_retries", "max_concurrency", "reasoning_effort"},
        required=set(),
        where=f"{where}.options",
    )
    timeout = options.get("timeout_s", 1200.0)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout_s must be finite and positive")
    retries = options.get("max_retries", 0)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ConfigError(f"{where}.options.max_retries must be a non-negative int")
    max_concurrency = _positive_int(
        options.get("max_concurrency", 1), f"{where}.options.max_concurrency"
    )
    reasoning_effort = options.get("reasoning_effort", "medium")
    if reasoning_effort not in {
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
        "ultra",
    }:
        raise ConfigError(f"{where}.options.reasoning_effort is invalid")
    options.update(
        timeout_s=timeout,
        max_retries=retries,
        max_concurrency=max_concurrency,
        reasoning_effort=reasoning_effort,
    )
    return ResourceConfig("codex_subscription", options)


def _validate_openai_compatible_backend_options(
    raw_options: object, *, where: str
) -> ResourceConfig:
    options = _closed_options(
        raw_options,
        allowed={
            "base_url",
            "api_key",
            "max_retries",
            "timeout",
            "return_token_ids",
            "context_limit",
            "max_concurrency",
            "local_profile",
            "stream",
            "transient_retries",
        },
        required={"base_url"},
        where=f"{where}.options",
    )
    _non_empty_string(options["base_url"], f"{where}.options.base_url")
    _non_empty_string(options.get("api_key", "EMPTY"), f"{where}.options.api_key")
    max_retries = options.get("max_retries", 3)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ConfigError(f"{where}.options.max_retries must be a non-negative int")
    timeout = options.get("timeout", 300)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout must be finite and positive")
    context_limit = options.get("context_limit")
    if context_limit is not None:
        _positive_int(context_limit, f"{where}.options.context_limit")
    return_token_ids = options.get("return_token_ids", False)
    if not isinstance(return_token_ids, bool):
        raise ConfigError(f"{where}.options.return_token_ids must be a bool")
    stream = options.get("stream", False)
    if type(stream) is not bool or (stream and (return_token_ids or max_retries != 0)):
        raise ConfigError(
            "stream must be boolean and requires return_token_ids=false, max_retries=0"
        )
    # Recorded, clock-bounded retries replace the SDK's hidden ones when those are
    # off; a stream is never retried because a partial generation may exist.
    transient_retries = options.get(
        "transient_retries", 3 if max_retries == 0 and not stream else 0
    )
    if (
        isinstance(transient_retries, bool)
        or not isinstance(transient_retries, int)
        or transient_retries < 0
        or (stream and transient_retries)
    ):
        raise ConfigError(
            f"{where}.options.transient_retries must be a non-negative int, 0 for a stream"
        )
    max_concurrency = options.get("max_concurrency", 1)
    if (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ConfigError(f"{where}.options.max_concurrency must be a positive int")
    canonical_type_fn = _facade_override(
        "_canonical_openai_backend_type", _canonical_openai_backend_type
    )
    if return_token_ids and canonical_type_fn() is None:
        raise ConfigError(
            f"{where}.options.return_token_ids=true requires the canonical "
            "OpenAICompatibleGenerationBackend from #189; the legacy backend cannot "
            "return token-native generation data"
        )

    options.update(
        api_key=options.get("api_key", "EMPTY"),
        max_retries=max_retries,
        timeout=timeout,
        return_token_ids=return_token_ids,
        max_concurrency=max_concurrency,
        transient_retries=transient_retries,
    )
    if "local_profile" in options:
        from alphaapollo.reasoning.agents.model.local import validate_transport

        try:
            validate_transport(options["local_profile"], options)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    return ResourceConfig("openai_compatible", options)


def _validate_backend_options(value: object, *, where: str) -> ResourceConfig:
    raw = _closed_options(
        value,
        allowed={"type", "options"},
        required={"type"},
        where=where,
    )
    backend_type = raw["type"]
    _non_empty_string(backend_type, f"{where}.type")
    if backend_type not in {"codex_subscription", "fake", "openai_compatible"}:
        raise ConfigError(
            f"{where}.type must be 'codex_subscription', 'fake', or "
            f"'openai_compatible', got {backend_type!r}"
        )
    raw_options = raw.get("options", {})
    if backend_type == "fake":
        return _validate_fake_backend_options(raw_options, where=where)
    if backend_type == "codex_subscription":
        return _validate_codex_subscription_backend_options(raw_options, where=where)
    return _validate_openai_compatible_backend_options(raw_options, where=where)


def _build_backend(
    value: object,
    *,
    verifier_formats: Mapping[str, str],
    event_observer=None,
    execution_control=None,
    managed=False,
) -> object:
    spec = (
        value
        if isinstance(value, ResourceConfig)
        else _validate_backend_options(value, where="generation backend")
    )
    backend_type = spec.type
    options = spec.options
    if backend_type == "fake":
        return _FakeBackend(
            verifier_formats=verifier_formats,
            text=options["text"],
            verdict=options["verdict"],
            feedback=options["feedback"],
        )
    if backend_type == "codex_subscription":
        from alphaapollo.reasoning.agents.model import CodexSubscriptionGenerationBackend

        return _OwnedGenerationBackend(
            CodexSubscriptionGenerationBackend(
                timeout_s=float(options["timeout_s"]),
                max_retries=options["max_retries"],
                max_concurrency=options["max_concurrency"],
                reasoning_effort=options["reasoning_effort"],
            )
        )
    canonical_type_fn = _facade_override(
        "_canonical_openai_backend_type", _canonical_openai_backend_type
    )
    canonical_backend_type = canonical_type_fn()
    backend = canonical_backend_type(
        base_url=options["base_url"],
        api_key=options["api_key"],
        max_retries=options["max_retries"],
        timeout=float(options["timeout"]),
        return_token_ids=options["return_token_ids"],
        **(
            {"context_limit": options["context_limit"]}
            if options.get("context_limit") is not None
            else {}
        ),
        max_concurrency=options["max_concurrency"],
        **({"local_profile": options["local_profile"]} if "local_profile" in options else {}),
        **({"stream": options["stream"]} if "stream" in options else {}),
        **({"event_observer": event_observer} if event_observer is not None else {}),
        **({"execution_control": execution_control} if execution_control is not None else {}),
    )
    if managed:
        return backend
    return _OwnedGenerationBackend(
        backend,
        transient_retries=options.get("transient_retries", 0),
        execution_control=execution_control,
    )


def _canonical_openai_backend_type() -> Any:
    from alphaapollo.reasoning.agents.model import OpenAICompatibleGenerationBackend

    return OpenAICompatibleGenerationBackend
