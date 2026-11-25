"""Opt-in Native scheduling policy; legacy batch rounds remain the default."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class NativeSchedulingOptions:
    mode: str = "batch_rounds"
    max_active_trajectories: int | None = None
    cleanup_timeout_s: float = 1.0

    def __post_init__(self):
        if not isinstance(self.mode, str) or self.mode not in {"batch_rounds", "independent"}:
            raise ValueError("Native scheduling mode must be batch_rounds or independent")
        if self.mode == "independent":
            if type(self.max_active_trajectories) is not int or self.max_active_trajectories < 1:
                raise ValueError("independent scheduling requires positive max_active_trajectories")
        elif self.max_active_trajectories is not None:
            raise ValueError("max_active_trajectories requires independent scheduling")
        if (
            type(self.cleanup_timeout_s) not in {float, int}
            or not math.isfinite(self.cleanup_timeout_s)
            or self.cleanup_timeout_s <= 0
        ):
            raise ValueError("cleanup_timeout_s must be finite and positive")


class NativeCleanupError(RuntimeError):
    """Owned rollout work/cleanup remains unresolved; the runtime retains it."""

    def __init__(self, report):
        self.report = report
        super().__init__(
            f"Native cleanup incomplete: {report.unresolved_operation_ids}; "
            f"{len(report.cleanup_errors)} cleanup error(s)"
        )
