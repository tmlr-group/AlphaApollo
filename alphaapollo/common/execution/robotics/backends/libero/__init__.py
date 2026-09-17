"""LIBERO adapter; upstream owns reset/step, AlphaApollo owns optional features."""

from __future__ import annotations

from typing import Any

from alphaapollo.common.execution.robotics.backends.harness import create as _load
from alphaapollo.common.execution.robotics.backends.libero.episode import Episode
from alphaapollo.common.execution.robotics.backends.libero.observation import (
    _encode_png as _encode_png,
)
from alphaapollo.common.execution.robotics.backends.libero.observation import (
    _native_episode_done as _native_episode_done,
)
from alphaapollo.common.execution.robotics.backends.libero.observation import (
    _resolve_success_oracle as _resolve_success_oracle,
)
from alphaapollo.common.execution.robotics.backends.libero.observation import (
    _to_json as _to_json,
)
from alphaapollo.common.execution.robotics.backends.libero.tasks import (
    LiberoConformanceError as LiberoConformanceError,
)
from alphaapollo.common.execution.robotics.backends.libero.tasks import (
    _LiberoProtocolValueError as _ValidationError,
)
from alphaapollo.common.execution.robotics.backends.libero.tasks import (
    validate_libero_task as validate_libero_task,
)


def load(**options: Any) -> Any:
    return _load("vla_eval.benchmarks.libero.benchmark", "LIBEROBenchmark", **options)


def validate(task):
    validate_libero_task(task)
    if task.benchmark != "libero":
        raise _ValidationError("LIBERO adapter requires benchmark='libero'")


class LiberoBackend(Episode):
    """Official LIBERO tasks, with explicit seed and gripper protocols."""

    benchmark = "libero"

    def __init__(self, *, factory=None, **options):
        super().__init__(factory=factory or load, verified=factory is None, **options)

    def _options(self, task, context):
        return dict(
            suite=task.backend_metadata["suite"],
            seed=context.simulator_seed,
            env_seed=context.simulator_seed,
            num_steps_wait=0,
            absolute_action=False,
        )
