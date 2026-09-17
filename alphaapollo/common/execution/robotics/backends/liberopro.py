"""LIBERO-Pro adapter using the actual pinned LIBEROProBenchmark."""

from __future__ import annotations

from typing import Any

from alphaapollo.common.execution.robotics.backends.harness import create as _load
from alphaapollo.common.execution.robotics.backends.libero.episode import Episode
from alphaapollo.common.execution.robotics.backends.libero.tasks import (
    _LiberoProtocolValueError,
    validate_libero_task,
)


def load(**options: Any) -> Any:
    return _load("vla_eval.benchmarks.libero_pro.benchmark", "LIBEROProBenchmark", **options)


def validate(task):
    validate_libero_task(task)
    if task.benchmark != "liberopro":
        raise _LiberoProtocolValueError("LIBERO-Pro adapter requires benchmark='liberopro'")


class LiberoProBackend(Episode):
    """Pro shares LIBERO features while binding perturbed assets by hash."""

    benchmark = "liberopro"

    def __init__(self, *, factory=None, **options):
        super().__init__(factory=factory or load, verified=factory is None, **options)

    def _options(self, task, context):
        # This upstream constructor has no env_seed argument; seed is inherited.
        return dict(
            suite=task.backend_metadata["suite"], seed=context.simulator_seed, num_steps_wait=0
        )
