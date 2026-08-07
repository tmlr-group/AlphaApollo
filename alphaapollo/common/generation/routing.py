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

"""Capability-aware fleet routing behind the ``GenerationBackend`` protocol.

``FleetBackend`` routes each ``GenerationRequest`` in two levels:

  * **L1** — pick the *model* deterministically from
    ``request.context.capabilities`` via :class:`fleet.ModelRegistry.select`.
  * **L2** — pick a *replica* for that model from live in-flight/EWMA-latency
    signals (least-load for prioritised requests, power-of-two choices
    otherwise), with 30-second circuits and bounded failover (at most
    ``_MAX_ATTEMPTS`` total attempts, final fallback to the default model).

The external L2 router remains the deployment default; in-process raw-replica
balancing is an explicit opt-in (``balance_replicas=True``). Without a fleet
registry, callers keep using ``OpenAICompatibleBackend`` unchanged — this class
never activates implicitly.
"""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from collections.abc import Callable
from math import ceil
from typing import Any

from alphaapollo.common.generation.api import GenerationError
from alphaapollo.common.generation.fleet import ModelEndpoint, ModelRegistry
from alphaapollo.common.generation.types import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
    RequestContext,
)

_EWMA_ALPHA = 0.2
_CIRCUIT_COOLDOWN_S = 30.0
_LATENCY_WINDOW_SIZE = 1000
_MAX_ATTEMPTS = 3

_STANDARD_REQUEST_KEYS = frozenset({"model", "messages", "temperature", "max_tokens", "n"})


def _default_client_factory(endpoint: str, api_key: str):
    from openai import OpenAI

    return OpenAI(
        base_url=endpoint,
        api_key=api_key,
        max_retries=3,
        timeout=300.0,
    )


class FleetBackend:
    """Route each generation to a model selected from request capabilities.

    Implements :class:`~alphaapollo.common.generation.protocol.GenerationBackend`.
    ``request.model`` is treated as advisory; the registry's L1 selection
    (driven by ``request.context``) decides the served model, which is reported
    back in ``backend_metadata``.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        api_key: str = "EMPTY",
        balance_replicas: bool = False,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.registry = registry
        self._client_factory = client_factory or (
            lambda endpoint: _default_client_factory(endpoint, api_key)
        )
        self._clients_by_url = {
            model.endpoint: self._client_factory(model.endpoint) for model in registry.models
        }
        self._lock = threading.Lock()
        # url -> [in_flight, ewma_latency_s, circuit_open_until]
        self._load: dict[str, list] = {}
        # url -> {requests, errors, failovers, latencies_s}
        self._metrics: dict[str, dict] = {}
        # The external L2 router remains the deployment default. In-process
        # raw-replica balancing is an explicit opt-in.
        self._balance = balance_replicas
        self._now: Callable[[], float] | None = None
        self._rng: random.Random | None = None

    def _pick(self, ctx: RequestContext | None) -> ModelEndpoint:
        capabilities = list(ctx.capabilities) if ctx else []
        return self.registry.select(capabilities)

    def _clock(self) -> float:
        return (self._now or time.monotonic)()

    def _candidate_urls(
        self,
        model: ModelEndpoint,
        excluded: set[str],
    ) -> list[str]:
        urls = list(model.replicas) if self._balance and model.replicas else [model.endpoint]
        remaining = [url for url in urls if url not in excluded]
        if not remaining:
            return []
        now = self._clock()
        with self._lock:
            live = [url for url in remaining if self._load.get(url, [0, 0.0, 0.0])[2] <= now]
        # If every remaining circuit is open, make a bounded best-effort call.
        return live or remaining

    def _pick_replica(
        self,
        model: ModelEndpoint,
        priority: int,
        *,
        excluded: set[str] | None = None,
    ) -> str | None:
        urls = self._candidate_urls(model, excluded or set())
        if not urls:
            return None
        if len(urls) == 1:
            return urls[0]
        with self._lock:
            load = {url: tuple(self._load.get(url, [0, 0.0, 0.0])) for url in urls}
            if priority > 0:
                return min(
                    urls,
                    key=lambda url: (load[url][0], load[url][1], url),
                )
            rng = self._rng or random
            first, second = rng.sample(urls, 2)
        return (
            first
            if (load[first][0], load[first][1]) <= (load[second][0], load[second][1])
            else second
        )

    def _client_for(self, url: str):
        with self._lock:
            client = self._clients_by_url.get(url)
            if client is None:
                client = self._client_factory(url)
                self._clients_by_url[url] = client
            return client

    def _begin_call(self, url: str, *, is_failover: bool) -> float:
        started = self._clock()
        with self._lock:
            state = self._load.setdefault(url, [0, 0.0, 0.0])
            state[0] += 1
            metrics = self._metrics.setdefault(
                url,
                {
                    "requests": 0,
                    "errors": 0,
                    "failovers": 0,
                    "latencies_s": deque(maxlen=_LATENCY_WINDOW_SIZE),
                },
            )
            metrics["requests"] += 1
            if is_failover:
                metrics["failovers"] += 1
        return started

    def _finish_call(self, url: str, started: float, *, failed: bool) -> None:
        finished = self._clock()
        latency = max(0.0, finished - started)
        with self._lock:
            state = self._load.setdefault(url, [0, 0.0, 0.0])
            state[0] = max(0, state[0] - 1)
            metrics = self._metrics.setdefault(
                url,
                {
                    "requests": 0,
                    "errors": 0,
                    "failovers": 0,
                    "latencies_s": deque(maxlen=_LATENCY_WINDOW_SIZE),
                },
            )
            metrics["latencies_s"].append(latency)
            if failed:
                state[2] = finished + _CIRCUIT_COOLDOWN_S
                metrics["errors"] += 1
            else:
                previous = state[1]
                state[1] = (
                    latency
                    if previous == 0.0
                    else (1.0 - _EWMA_ALPHA) * previous + _EWMA_ALPHA * latency
                )
                # Do not let a success that was already in flight erase a
                # circuit opened by a concurrent failure.
                if state[2] <= finished:
                    state[2] = 0.0

    def _request_kwargs(
        self,
        model: ModelEndpoint,
        request: GenerationRequest,
    ) -> dict[str, Any]:
        conflicts = _STANDARD_REQUEST_KEYS.intersection(request.provider_options)
        if conflicts:
            names = ", ".join(sorted(conflicts))
            raise GenerationError(f"provider_options cannot override standard keys: {names}")

        kwargs: dict[str, Any] = {
            "model": model.name,
            "messages": request.messages,
            "temperature": request.sampling.temperature,
            "max_tokens": request.sampling.max_tokens,
            "n": request.sampling.n,
        }
        kwargs.update(request.provider_options)

        ctx = request.context
        if ctx and self.registry.session_affinity and ctx.routing_key and "user" not in kwargs:
            # Stable affinity forwarding through the OpenAI-compatible field.
            kwargs["user"] = ctx.routing_key
        return kwargs

    def _generate_at(
        self,
        model: ModelEndpoint,
        url: str,
        request: GenerationRequest,
        *,
        is_failover: bool = False,
    ) -> GenerationResponse:
        kwargs = self._request_kwargs(model, request)
        started = self._begin_call(url, is_failover=is_failover)
        try:
            raw = self._client_for(url).chat.completions.create(**kwargs)
        except Exception:
            self._finish_call(url, started, failed=True)
            raise
        self._finish_call(url, started, failed=False)
        return _response_from_raw(raw, model_name=model.name, endpoint=url)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        ctx = request.context
        primary = self._pick(ctx)
        priority = ctx.priority if ctx else 0
        default = self.registry.by_name(self.registry.default_model)
        can_fail_over = self.registry.failover and primary.name != default.name
        primary_limit = _MAX_ATTEMPTS - 1 if can_fail_over else _MAX_ATTEMPTS
        attempted: set[str] = set()
        last_error: Exception | None = None
        attempts = 0

        for _ in range(primary_limit):
            url = self._pick_replica(primary, priority, excluded=attempted)
            if url is None:
                break
            attempted.add(url)
            try:
                return self._generate_at(
                    primary,
                    url,
                    request,
                    is_failover=attempts > 0,
                )
            except GenerationError:
                raise  # a malformed request will not become valid on another replica
            except Exception as exc:
                last_error = exc
                attempts += 1

        if can_fail_over:
            fallback_url = self._pick_replica(default, priority)
            if fallback_url is not None:
                try:
                    return self._generate_at(
                        default,
                        fallback_url,
                        request,
                        is_failover=True,
                    )
                except GenerationError:
                    raise
                except Exception as exc:
                    last_error = exc

        if last_error is not None:
            raise last_error
        raise RuntimeError(f"no endpoint available for model {primary.name!r}")

    def reset_stats(self) -> None:
        """Drop accumulated counters, latencies, and circuit state.

        For benchmark harnesses that warm caches before measuring: warm-up
        traffic should not appear in the reported p50/p95. Call this only
        between phases with no calls in flight -- it clears the in-flight
        counters too, so a concurrent call would decrement below zero.
        """
        with self._lock:
            self._load.clear()
            self._metrics.clear()

    def stats(self) -> dict[str, dict[str, int | float]]:
        """Return a thread-safe snapshot of per-endpoint routing metrics."""
        configured_urls = {
            url for model in self.registry.models for url in [model.endpoint, *model.replicas]
        }
        with self._lock:
            urls = sorted(configured_urls | set(self._load) | set(self._metrics))
            snapshot = {}
            for url in urls:
                load = self._load.get(url, [0, 0.0, 0.0])
                metrics = self._metrics.get(
                    url,
                    {
                        "requests": 0,
                        "errors": 0,
                        "failovers": 0,
                        "latencies_s": deque(maxlen=_LATENCY_WINDOW_SIZE),
                    },
                )
                snapshot[url] = {
                    "requests": int(metrics["requests"]),
                    "in_flight": int(load[0]),
                    "errors": int(metrics["errors"]),
                    "failovers": int(metrics["failovers"]),
                    "latencies_s": list(metrics["latencies_s"]),
                }

        result = {}
        for url, values in snapshot.items():
            latencies = sorted(values.pop("latencies_s"))
            values["p50_ms"] = _percentile_ms(latencies, 0.50)
            values["p95_ms"] = _percentile_ms(latencies, 0.95)
            values["p99_ms"] = _percentile_ms(latencies, 0.99)
            result[url] = values
        return result


def _response_from_raw(raw, *, model_name: str, endpoint: str) -> GenerationResponse:
    raw_choices = getattr(raw, "choices", None)
    if not raw_choices:
        raise GenerationError("generation response contained no choices")

    candidates: list[GenerationCandidate] = []
    for choice in raw_choices:
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        reasoning = getattr(message, "reasoning_content", None) or getattr(
            message, "reasoning", None
        )
        candidates.append(
            GenerationCandidate(
                content=content if isinstance(content, str) else "",
                reasoning_content=reasoning if isinstance(reasoning, str) else None,
                finish_reason=getattr(choice, "finish_reason", None),
            )
        )

    usage_obj = getattr(raw, "usage", None)
    usage: dict[str, Any] = {}
    if usage_obj is not None:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = getattr(usage_obj, key, None)
            if value is not None:
                usage[key] = int(value)

    return GenerationResponse(
        candidates=tuple(candidates),
        usage=usage,
        backend_metadata={"served_model": model_name, "endpoint": endpoint},
    )


def _percentile_ms(sorted_seconds: list[float], quantile: float) -> float:
    if not sorted_seconds:
        return 0.0
    index = max(0, ceil(quantile * len(sorted_seconds)) - 1)
    return round(sorted_seconds[index] * 1000.0, 3)
