# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""The benchmark capabilities consumed by the LIBERO RobotBackend.

This module does not import a simulator or the optional harness package.
Native and injected benchmarks implement the same reset, step and cleanup
contract; checks run before the first episode starts.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, Protocol

from alphaapollo.common.execution.robotics.protocol import RobotProtocolError


class BenchmarkStep(Protocol):
    obs: Any
    reward: float
    done: bool
    info: dict[str, Any]


class BenchmarkSession(Protocol):
    def task_identity(self, task_id: int) -> dict[str, Any]: ...

    def get_tasks(self) -> list[dict[str, Any]]: ...

    def initial_states_available(self, task_id: int) -> int: ...

    def current_task_id(self) -> int | None: ...

    async def start_episode(self, task: dict[str, Any]) -> None: ...

    def result(self) -> BenchmarkStep: ...

    def execute_action(self, action: dict[str, Any]) -> BenchmarkStep: ...

    def horizon(self) -> int: ...

    def steps(self) -> int: ...

    def native_env(self) -> Any: ...

    def cleanup(self) -> None: ...


BenchmarkFactory = Callable[..., BenchmarkSession]


def require_benchmark_contract(benchmark: BenchmarkSession) -> None:
    """Reject missing or incompatible capabilities before simulator reset.

    Signature checks use the actual call shapes below; they do not execute
    methods or claim to validate their behavior. Native integration tests
    cover reset reuse, action semantics, recording and cleanup.
    """

    calls = {
        "task_identity": (0,),
        "get_tasks": (),
        "initial_states_available": (0,),
        "current_task_id": (),
        "start_episode": ({},),
        "result": (),
        "execute_action": ({"actions": [0.0] * 7},),
        "horizon": (),
        "steps": (),
        "native_env": (),
        "cleanup": (),
    }
    for name, arguments in calls.items():
        method = getattr(benchmark, name, None)
        if not callable(method):
            raise RobotProtocolError(f"LIBERO benchmark requires callable {name}")
        try:
            inspect.signature(method).bind(*arguments)
        except (TypeError, ValueError) as exc:
            raise RobotProtocolError(f"LIBERO benchmark has incompatible {name} signature") from exc
        if name == "start_episode" and not inspect.iscoroutinefunction(method):
            raise RobotProtocolError("LIBERO benchmark start_episode must be async")


__all__ = ["BenchmarkFactory", "BenchmarkSession", "BenchmarkStep", "require_benchmark_contract"]
