"""Model and option boundary for the shared VLA service.

Implement ``predict_batch(requests)`` for a batched model. Requests are ordered
``(session, observation)`` pairs; return exactly one response per pair in the
same order. No simulator, dataset, JAX or wire-format dependency belongs here,
so option validation can run before any model or harness import.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field


@dataclass
class SessionContext:
    """Default per-connection session; a model may return its own from new_session()."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: dict = field(default_factory=dict)


class PredictPolicy:
    """Override either inference method; session state belongs to the model.

    The service serializes calls through one model thread. Each connection has
    at most one outstanding request. A model may override ``new_session()`` to
    return its own context with an ``id``; it must not share mutable state
    across sessions.
    """

    def new_session(self) -> SessionContext:
        return SessionContext()

    def predict(self, observation, session):
        responses = list(self.predict_batch([(session, observation)]))
        if len(responses) != 1:
            raise RuntimeError("Batch model returned the wrong number of responses")
        return responses[0]

    def predict_batch(self, requests):
        raise NotImplementedError("Override predict_batch to enable real model batching")


def _positive_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_batch_options(
    max_batch: int, window_ms: float, max_pending: int, request_timeout_s: float = 300.0
) -> None:
    if type(max_batch) is not int or max_batch < 1:
        raise ValueError("max_batch must be a positive integer")
    if type(max_pending) is not int or max_pending < max_batch:
        raise ValueError("max_pending must be an integer >= max_batch")
    if type(window_ms) not in (int, float) or not math.isfinite(window_ms) or window_ms < 0:
        raise ValueError("window_ms must be finite and nonnegative")
    if not _positive_finite(request_timeout_s):
        raise ValueError("request_timeout_s must be finite and positive")


def validate_service_options(
    *, max_batch, window_ms, max_pending, request_timeout_s, port, harness_port
) -> None:
    """Reject a shared service that could fall back to the single-request path.

    With ``max_batch == 1`` the upstream dispatcher serves requests under one
    lock; a cancelled request releases that lock while its model thread keeps
    running, and no deadline is enforced. ``max_batch >= 2`` keeps every request
    on the upstream batched dispatch path.
    """
    validate_batch_options(max_batch, window_ms, max_pending, request_timeout_s)
    if max_batch < 2:
        raise ValueError("shared policy service requires max_batch >= 2")
    for name, value in (("port", port), ("harness_port", harness_port)):
        if type(value) is not int or not 1 <= value <= 65535:
            raise ValueError(f"shared policy service requires a valid {name} in [1, 65535]")
    if harness_port == port:
        raise ValueError("harness_port must differ from port")


def prediction_callable(policy, max_batch: int):
    """Reject missing capabilities before the service opens a socket or thread.

    A single-only model is never advertised as batched by looping over predict.
    """
    if type(max_batch) is not int or max_batch < 1:
        raise ValueError("max_batch must be a positive integer")
    if not callable(getattr(policy, "new_session", None)):
        raise TypeError("Policy must implement new_session()")
    batch = getattr(policy, "predict_batch", None)
    single = getattr(policy, "predict", None)
    has_batch = (
        callable(batch) and getattr(batch, "__func__", None) is not PredictPolicy.predict_batch
    )
    has_single = callable(single) and getattr(single, "__func__", None) is not PredictPolicy.predict
    if max_batch > 1 and not has_batch:
        raise ValueError("max_batch > 1 requires a model implementation of predict_batch")
    if max_batch == 1 and has_single:

        def predict_one(requests):
            if len(requests) != 1:
                raise ValueError("Single prediction requires exactly one request")
            session, observation = requests[0]
            return [single(observation, session)]

        return predict_one
    if has_batch:
        return batch
    raise TypeError("Policy must implement predict or predict_batch")
