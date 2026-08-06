"""Backend-agnostic WebShop success and reward adaptation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def resolve_success_threshold(configured: Any, default: float = 1.0) -> float:
    """Return a finite WebShop task-score threshold in ``[0, 1]``."""

    threshold = float(default if configured is None else configured)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"env.webshop.success_threshold must be finite and in [0, 1]; got {threshold!r}"
        )
    return threshold


def adapt_webshop_outcome(
    *,
    raw_reward: float,
    done: bool,
    info: Mapping[str, Any] | None,
    success_threshold: float,
    reward_scale: float,
    binary_reward: bool,
) -> tuple[float, dict[str, Any]]:
    """Apply one success-terminal contract to either WebShop backend.

    A trajectory succeeds exactly when it is terminal and its task score meets
    the configured threshold. A backend-provided ``info["won"]`` is overwritten
    so changing the transport cannot change AlphaApollo's success semantics.
    Raw-reward mode changes only the returned reward, never ``info["won"]``.
    """

    normalized_info = dict(info or {})
    task_score = float(normalized_info.get("task_score", raw_reward))
    success_threshold = resolve_success_threshold(success_threshold)
    won = bool(done and task_score >= success_threshold)
    normalized_info["task_score"] = task_score
    normalized_info["won"] = won
    reward = reward_scale * float(won) if binary_reward else float(raw_reward)
    return float(reward), normalized_info
