# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Wall-clock deadline ownership and model-call clock pausing for robot episodes."""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Callable
from types import ModuleType

from alphacore.environments.robotics.protocol import RobotEvidenceError

from alphaapollo.domains.robotics.planning._controller import resolve_override
from alphaapollo.domains.robotics.planning._controller.schemas import EpisodeResult, EpisodeSpec
from alphaapollo.domains.robotics.planning.interaction import _EpisodeDeadline
from alphaapollo.reasoning.model_call_clock import ModelCallClock, activate_model_call_clock

_DEFAULT_SIGNAL = signal


def run_with_episode_deadline(
    spec: EpisodeSpec,
    callback: Callable[[float | None, ModelCallClock | None], EpisodeResult],
) -> EpisodeResult:
    """Arm and disarm the POSIX wall-clock alarm around one synchronous Episode."""

    if spec.episode_timeout_s is None:
        return callback(None, None)
    sig = resolve_override("signal", signal, _DEFAULT_SIGNAL)
    if threading.current_thread() is not threading.main_thread() or not hasattr(sig, "setitimer"):
        raise ValueError("episode_timeout_s requires a POSIX main-thread worker")
    if sig.getitimer(sig.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("episode_timeout_s cannot share an existing real-time alarm")
    previous = sig.getsignal(sig.SIGALRM)

    def expire(signum, frame):
        raise _EpisodeDeadline("episode wall-clock budget exhausted")

    sig.signal(sig.SIGALRM, expire)
    started = time.monotonic()
    try:
        sig.setitimer(sig.ITIMER_REAL, spec.episode_timeout_s)
        if not spec.episode_timeout_excludes_model_calls:
            return callback(started, None)
        # Leaving the activation resumes any open call before the finally below disarms.
        with activate_model_call_clock(_pausing_model_call_clock(sig)) as model_calls:
            return callback(started, model_calls)
    except _EpisodeDeadline as exc:
        # Native-phase expiry is handled inside the controller with a complete
        # action ledger. An interrupt during setup or evidence construction has
        # no complete EpisodeResult and must not manufacture a scored failure.
        raise RobotEvidenceError(
            "episode wall-clock budget expired outside the tracked native phases; "
            "episode evidence is incomplete"
        ) from exc
    finally:
        sig.setitimer(sig.ITIMER_REAL, 0)
        sig.signal(sig.SIGALRM, previous)


def _pausing_model_call_clock(sig: ModuleType = signal) -> ModelCallClock:
    """Suspend the armed Episode alarm for the duration of each model call."""

    remaining_s = 0.0

    def pause() -> None:
        nonlocal remaining_s
        remaining_s, _interval = sig.getitimer(sig.ITIMER_REAL)
        if remaining_s > 0:
            sig.setitimer(sig.ITIMER_REAL, 0)

    def resume() -> None:
        # Zero means the alarm had already fired; its exception is in flight.
        if remaining_s > 0:
            sig.setitimer(sig.ITIMER_REAL, remaining_s)

    return ModelCallClock(on_pause=pause, on_resume=resume)


def _wall_time_evidence(
    spec: EpisodeSpec,
    started: float,
    model_calls: ModelCallClock | None,
    *,
    exhausted: bool,
) -> dict[str, object]:
    elapsed = time.monotonic() - started
    evidence: dict[str, object] = {
        "limit_s": spec.episode_timeout_s,
        "elapsed_s": elapsed,
        "exhausted": exhausted,
    }
    if model_calls is not None:
        excluded = model_calls.excluded_s()
        evidence.update(
            excluded_model_call_s=excluded,
            charged_s=max(0.0, elapsed - excluded),
            model_calls=model_calls.calls,
        )
    return evidence
