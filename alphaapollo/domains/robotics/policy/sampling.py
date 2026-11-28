"""Explicit episode sampling context, independent of simulator and worker layout.

The evaluator binds stable public episode coordinates. Adapters send them only
to servers advertising this opt-in protocol; other servers keep connection-scoped
sampling.
No run ID, process ID, connection ID or simulator RNG participates.
"""

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

PROTOCOL = "episode_v1"
REQUEST_KEY = "alphaapollo_sampling"


@dataclass
class _EpisodeSampling:
    key: str
    index: int = 0


_current: ContextVar[_EpisodeSampling | None] = ContextVar("vla_sampling", default=None)


@contextmanager
def episode_sampling(*, suite: str, task_uid: str, rollout_index: int, seed: int):
    """Bind once per scored episode, outside all of its policy calls."""
    coordinates = [PROTOCOL, suite, task_uid, rollout_index, seed]
    key = hashlib.sha256(json.dumps(coordinates, separators=(",", ":")).encode()).hexdigest()
    token = _current.set(_EpisodeSampling(key))
    try:
        yield
    finally:
        _current.reset(token)


def infer_with_sampling(policy, inputs, server_metadata):
    prediction = prediction_request(inputs, server_metadata)
    try:
        request = next(prediction)
        try:
            result = policy.infer(request)
        except Exception as exc:
            prediction.throw(exc)
            raise
        try:
            prediction.send(result)
        except StopIteration as finished:
            return finished.value
        raise RuntimeError("A prediction must produce exactly one request")
    finally:
        prediction.close()


def prediction_request(inputs, server_metadata):
    """Attach and verify sampling coordinates without exposing them to transforms."""
    protocol = server_metadata.get("alphaapollo", {}).get("sampling")
    if protocol is None:
        return (yield inputs)
    if protocol != PROTOCOL:
        raise ValueError(f"Unsupported policy sampling protocol: {protocol!r}")
    context = _current.get()
    if context is None:
        raise ValueError("episode_v1 policy requires an evaluator episode sampling context")
    if REQUEST_KEY in inputs:
        raise ValueError("Model inputs already contain reserved sampling coordinates")
    request = {"protocol": PROTOCOL, "key": context.key, "index": context.index}
    result = yield {**inputs, REQUEST_KEY: request}
    if result.get(REQUEST_KEY) != request:
        raise ValueError("Policy sampling receipt does not match the requested episode/draw")
    context.index += 1
    return result
