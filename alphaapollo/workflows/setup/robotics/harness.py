"""Native harness execution with AlphaApollo protocol and result adapters.

Orchestrator owns sharding and SyncEpisodeRunner owns the request/action loop.
The benchmark adapter retains canonical resets, action budgets and scoring; it
never runs a second evaluation loop or makes model calls itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextlib import ExitStack
from contextvars import ContextVar
from pathlib import Path

from alphaapollo.domains.robotics.planning import RoboticsEvaluator
from alphaapollo.domains.robotics.planning.controller import iterate_robot_episode
from alphaapollo.domains.robotics.runtime.backends.harness import resolve
from alphaapollo.workflows.setup.robotics.jobs import (
    WorkerJob,
    load_job,
    resource_identity,
    task_groups,
)

# Orchestrator constructs the benchmark from an import string. Keep the verified
# job in this invocation's context rather than serializing it into recorder metadata.
_active_job: ContextVar[tuple[WorkerJob, list[BaseException]] | None] = ContextVar(
    "harness_worker_job", default=None
)

HarnessBenchmark = resolve("vla_eval.benchmarks.base", "Benchmark")


class AlphaApolloBenchmark(HarnessBenchmark):
    """Expose canonical episodes as tasks so upstream sorting preserves reset order."""

    def __init__(self, request_path: str):
        path = Path(request_path)
        active = _active_job.get()
        if active is not None and active[0].request_path == path:
            job, self._fatal_errors = active
        else:
            job, self._fatal_errors = load_job(path), []
        self.config = job.config
        if self.config.evaluation_profile.numpy_seed is not None:
            import numpy as np

            np.random.seed(self.config.evaluation_profile.numpy_seed)
        self.episodes = job.episodes
        self._groups = task_groups(self.episodes)
        self._assigned = set(job.assignment.indices)
        self._next_rollout = {}
        self._episode = self._prediction = self._request = self._result = None
        self._index = None
        self._started = 0.0
        self._scope = ExitStack()
        self.storage = job.storage
        try:
            self.resources = self._scope.enter_context(job.open_resources())
            if not callable(getattr(self.resources.evaluation_method, "iter_decide", None)):
                raise TypeError("Direct method must expose iter_decide for harness execution")
        except BaseException:
            self._scope.close()
            raise

    def get_tasks(self):
        tasks = []
        backend = self.config.environment.options["backend"]["type"]
        task_policy = backend == "robocasa" or (
            backend == "robodojo" and self.config.deployment.options.get("reuse_for_task")
        )
        for index, spec in enumerate(self.episodes):
            if self.config.execution.parallel_unit != "episode" and index not in self._assigned:
                continue
            task = {"name": spec.episode_id, "suite": spec.suite, "index": index}
            if task_policy:
                task.update(alphaapollo_policy_task=spec.task_uid, rollout_index=spec.rollout_index)
            tasks.append(task)
        return tasks

    def get_metadata(self):
        # A model may return fewer actions than the replanning limit. The
        # canonical controller owns the physical budget; do not truncate it.
        return {"max_steps": max(spec.policy_horizon for spec in self.episodes)}

    async def start_episode(self, task, recorder=None):
        self._abort_pending(RuntimeError("harness ended the preceding episode before completion"))
        index = task["index"]
        if type(index) is not int or index not in self._assigned:
            raise ValueError("harness assignment differs from the canonical shard")
        if self.resources.fatal_error is not None:
            raise RuntimeError(
                "harness worker policy is quarantined"
            ) from self.resources.fatal_error
        self._index, self._result = index, None
        self._started = time.monotonic()
        spec = self.episodes[index]
        backend = self.resources.activate_backend()
        if self.config.environment.options["backend"]["type"] == "libero":
            key = (spec.suite, spec.task_uid)
            first = self._next_rollout.get(key, 0)
            if spec.rollout_index < first:
                raise ValueError("harness reordered a task's initial-state stream")
            group = next(indices for indices in self._groups if index in indices)
            for omitted in group[first : spec.rollout_index]:
                preceding = self.episodes[omitted]
                RoboticsEvaluator._prime_cached_task_environment(
                    backend,
                    preceding,
                    episode_id=f"reset-prefix:{spec.episode_id}:{preceding.episode_id}",
                )
                if self.resources.fatal_error is not None:
                    raise RuntimeError(
                        "harness reset replay failed"
                    ) from self.resources.fatal_error
            self._next_rollout[key] = spec.rollout_index + 1
        self._episode = iterate_robot_episode(spec, self.resources.evaluation_method, backend)
        try:
            self._request = next(self._episode)
        except StopIteration as completed:
            self._finish(completed.value)

    async def get_observation(self):
        if self._result is not None:
            raise RuntimeError(self._result.error or "episode ended before model inference")
        if self._prediction is not None:
            raise RuntimeError("harness requested a second observation before applying an action")
        self._prediction = self.resources.evaluation_method.iter_decide(self._request)
        try:
            return next(self._prediction)
        except Exception as exc:
            self._abort_pending(exc)
            raise

    async def apply_action(self, action):
        if self._prediction is None:
            raise RuntimeError("harness supplied an action without a prediction request")
        try:
            try:
                self._prediction.send(action)
            except StopIteration as completed:
                decision = completed.value
            else:
                raise RuntimeError("Direct adapter produced more than one model request")
            self._prediction = None
            try:
                self._request = self._episode.send(decision)
            except StopIteration as completed:
                self._finish(completed.value)
        except Exception as exc:
            self._abort_pending(exc)
            raise

    async def is_done(self):
        return self._result is not None

    async def get_time(self):
        return time.monotonic() - self._started

    async def get_result(self):
        if self._result is None:
            raise RuntimeError("harness stopped before the canonical episode terminated")
        if self._result.correct is None:
            raise RuntimeError(self._result.error or self._result.terminal_reason)
        return {
            "success": self._result.correct,
            "episode_id": self._result.spec.episode_id,
            "policy_steps": self._result.policy_steps,
        }

    def _finish(self, result):
        self._episode = None
        if self.resources.finish_episode is not None:
            result = self.resources.finish_episode(result)
        self._result = result
        self.storage.persist(
            self._index, result.spec, result, lambda: time.monotonic() - self._started
        )

    def _abort_pending(self, error):
        if self._prediction is not None:
            prediction, self._prediction = self._prediction, None
            try:
                prediction.throw(error)
            except Exception:
                pass
            finally:
                prediction.close()
        if self._episode is not None:
            episode, self._episode = self._episode, None
            try:
                episode.throw(error)
            except StopIteration as completed:
                self._finish(completed.value)
            finally:
                episode.close()

    def cleanup(self):
        try:
            self._abort_pending(RuntimeError("harness worker closed before episode completion"))
        finally:
            if self.resources.fatal_error is not None:
                self._fatal_errors.append(self.resources.fatal_error)
            self._scope.close()


def run_worker(job: WorkerJob):
    """Invoke the upstream entry point; the process owner only bounds its lifetime."""
    import anyio

    Orchestrator = resolve("vla_eval.orchestrator", "Orchestrator")
    config = job.config
    episode_shards = config.execution.parallel_unit == "episode"
    output = job.storage.root / "harness"
    if not episode_shards and config.execution.concurrency > 1:
        # Whole task streams cannot be re-sharded without changing reset/RNG
        # semantics. Each task job has a separate upstream result store.
        output /= f"task-{job.job_index}"
    native = {
        "server": {
            "url": config.execution.harness_endpoint,
            "timeout": config.deployment.options.get("infer_timeout_s", 300)
            if config.deployment
            else 300,
        },
        "output_dir": str(output),
        "benchmarks": [
            {
                "name": "alphaapollo",
                "benchmark": f"{__name__}:AlphaApolloBenchmark",
                "params": {"request_path": str(job.request_path)},
                "episodes_per_task": 1,
                "mode": "sync",
            }
        ],
    }
    run_id = config.execution.run_id
    # Existing filename-safe IDs keep their SQLite names. Reserve "~" for the
    # encoded namespace, keeping paths bounded even for long or Unicode IDs.
    store_id = (
        run_id
        if re.fullmatch(r"[a-zA-Z0-9_.-]{1,120}", run_id)
        else ("~" + hashlib.sha256(run_id.encode()).hexdigest())
    )
    orchestrator = Orchestrator(
        native,
        shard_id=job.job_index if episode_shards else None,
        num_shards=config.execution.concurrency if episode_shards else None,
        eval_id=store_id,
    )
    fatal_errors: list[BaseException] = []
    token = _active_job.set((job, fatal_errors))
    try:
        result = anyio.run(orchestrator.run)
        if fatal_errors:
            raise RuntimeError("harness worker policy is quarantined") from fatal_errors[0]
        return result
    finally:
        _active_job.reset(token)


def evaluate_serial(config, episodes, storage, resources):
    """Use the same upstream executor for the matched single-shard baseline."""
    import tempfile
    from dataclasses import replace

    from alphaapollo.workflows.config import _jsonable

    with tempfile.TemporaryDirectory(prefix=".harness-", dir=storage.root) as directory:
        request = Path(directory) / "request.json"
        request.touch(mode=0o600)
        os.chmod(request, 0o600)
        request.write_text(
            json.dumps(
                {
                    "config": _jsonable(config),
                    "root": str(storage.root.resolve()),
                    "indices": list(range(len(episodes))),
                    "expected_resources": resource_identity(resources),
                },
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        run_worker(load_job(request))
    readback = replace(storage, resume=True)
    records = [readback.load_cached(i, spec) for i, spec in enumerate(episodes)]
    if any(record is None or record.evaluation.validity == "SYSTEM_INVALID" for record in records):
        raise RuntimeError("harness evaluation has missing or invalid episode records")
    return [replace(record, resumed=False) for record in records]
