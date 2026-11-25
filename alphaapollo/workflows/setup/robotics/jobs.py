"""Plan ordered task jobs or episode shards and verify a worker's input before use."""

from __future__ import annotations

import json
import os
import random
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from alphaapollo.domains.robotics.planning import EpisodeSpec
from alphaapollo.domains.robotics.runtime import RobotAction, RobotTask
from alphaapollo.workflows.config import ConfigError, _jsonable
from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig, parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.persistence import EpisodePersistence
from alphaapollo.workflows.setup.robotics.records import read_robotics_episode_plan
from alphaapollo.workflows.setup.robotics.robodojo import RoboDojoWorkerAssignment

if TYPE_CHECKING:
    from alphaapollo.workflows.setup.robotics.resources import RobotEvaluationResources


SHUFFLE_SEED = 42


def uses_harness(config: RoboticsRunConfig) -> bool:
    return config.driver.type == "direct" and config.execution.engine == "harness"


def parallel_identity(config: RoboticsRunConfig) -> dict:
    """Bind the assignment and restoration contract to parent and child evidence."""
    native = uses_harness(config)
    unit = config.execution.parallel_unit
    identity = {
        "unit": unit,
        "processes": config.execution.concurrency,
        "task_timeout_s" if unit == "task" else "worker_timeout_s": config.execution.job_timeout_s,
    }
    if native:
        from alphaapollo.domains.robotics.runtime.backends.harness import REVISION

        identity["engine"] = "vla_eval.Orchestrator"
        identity["harness_revision"] = REVISION
    if unit == "episode":
        libero = config.environment.options["backend"]["type"] == "libero"
        identity["reset_replay"] = "libero_ordered_prefix_v1" if libero else "independent_fake_v1"
        if native or config.execution.episode_assignment == "shuffled":
            identity.update(
                episode_assignment="shuffled",
                shuffle_seed=SHUFFLE_SEED,
                reset_replay="libero_ordered_gaps_v1" if libero else "independent_fake_v1",
            )
    return identity


def validate_parallel_config(config: RoboticsRunConfig) -> None:
    """Reject unsupported ownership/semantics before constructing resources."""
    native = uses_harness(config)
    if native and config.evaluation_profile.episode_timeout_s is not None:
        raise ConfigError(
            "harness execution does not support episode_timeout_s; "
            "use engine='alphaapollo' for the existing wall-clock episode budget"
        )
    if not native and config.execution.harness_endpoint:
        raise ConfigError("execution.harness_endpoint supports Direct VLA only")
    if native and not config.execution.harness_endpoint:
        raise ConfigError(
            "Direct VLA uses the harness executor; set execution.harness_endpoint to its "
            "native model-service URL, or engine='alphaapollo' for the legacy executor"
        )
    if config.execution.concurrency == 1 and not native:
        return
    unit = config.execution.parallel_unit
    if native and unit == "episode" and config.execution.episode_assignment != "shuffled":
        raise ConfigError(
            "harness episode execution requires episode_assignment='shuffled'; "
            "use parallel_unit='task' to retain whole task streams, or "
            "engine='alphaapollo' for contiguous episode segments"
        )
    if config.execution.job_timeout_s is None and config.execution.concurrency > 1:
        field = "task_timeout_s" if unit == "task" else "worker_timeout_s"
        raise ConfigError(f"parallel robotics evaluation requires execution.{field}")
    if config.execution.scope != "diagnostic" or config.execution.resume:
        raise ConfigError("parallel robotics evaluation requires diagnostic scope and resume=false")
    if config.driver.type not in {"direct", "fake"} or config.memory or config.workflow:
        raise ConfigError("parallel robotics evaluation supports Direct only, without Agent/memory")
    backend = config.environment.options["backend"]["type"]
    if unit == "episode":
        if backend not in {"libero", "fake"}:
            raise ConfigError(
                f"episode parallelism cannot preserve {backend} reset streams: "
                "RoboCasa requires simulator/RNG restoration and RoboDojo requires "
                "a verified layout-skip state; use parallel_unit='task'"
            )
    if backend == "libero" and (native or unit == "episode"):
        profile = config.evaluation_profile
        if (
            profile.benchmark not in {"libero", "liberopro"}
            or profile.initial_state_selection != "task_stream"
            or profile.simulator_seed_scope != "task_environment"
        ):
            raise ConfigError(
                "LIBERO harness/episode execution requires the fixed-state task stream"
            )
    if native and backend == "robodojo":
        from alphaapollo.workflows.setup.robotics.robodojo import validate_native

        validate_native(config)
    if backend not in {"libero", "robocasa", "fake", "robodojo"}:
        raise ConfigError(
            "parallel task processes support LIBERO, LIBERO-Pro, RoboCasa and RoboDojo; "
            "remote backends require independent worker endpoints"
        )
    if config.evaluation_profile.invalid_episode_retries:
        raise ConfigError("parallel task streams require invalid_episode_retries=0")
    if backend == "robodojo":
        if (
            config.deployment is None
            or config.deployment.type != "robodojo_native"
            or config.deployment.options.get("shared") is not True
        ):
            raise ConfigError("Parallel RoboDojo requires deployment.options.shared=true")
    elif config.deployment is not None:
        if (
            config.deployment.type != "openpi"
            or config.deployment.options.get("lifecycle") != "external"
        ):
            raise ConfigError("parallel Direct requires an external shared OpenPI deployment")
    elif config.policy is not None and config.policy.type != "fake":
        raise ConfigError("parallel Direct requires an external OpenPI deployment or fake policy")
    if config.execution.concurrency > 1 and (
        os.name != "posix"
        or not hasattr(os, "WNOWAIT")
        or not callable(getattr(os, "waitid", None))
    ):
        raise ConfigError(
            "parallel robotics workers require POSIX process groups and waitid/WNOWAIT"
        )


def task_groups(episodes: Sequence[EpisodeSpec]) -> tuple[tuple[int, ...], ...]:
    """Partition a canonical plan without splitting or reordering task streams."""
    groups: dict[tuple[str, str], list[int]] = {}
    seen_ids: set[str] = set()
    for index, spec in enumerate(episodes):
        if spec.episode_id in seen_ids:
            raise ValueError(f"duplicate scheduled Episode {spec.episode_id!r}")
        seen_ids.add(spec.episode_id)
        group = groups.setdefault((spec.suite, spec.task_uid), [])
        if spec.rollout_index != len(group):
            raise ValueError(f"task {spec.task_uid!r} requires contiguous rollouts from zero")
        group.append(index)
    if not groups:
        raise ValueError("parallel robotics evaluation requires a nonempty schedule")
    return tuple(tuple(indices) for indices in groups.values())


@dataclass(frozen=True)
class JobAssignment:
    indices: tuple[int, ...]
    reset_prefix_indices: tuple[int, ...] = ()
    reset_only_indices: tuple[int, ...] = ()

    def request_indices(self, config):
        fields = {
            "indices": list(self.indices),
            "reset_prefix_indices": list(self.reset_prefix_indices),
        }
        if config.execution.episode_assignment == "shuffled":
            fields["reset_only_indices"] = list(self.reset_only_indices)
        return fields


def plan_jobs(
    config: RoboticsRunConfig, episodes: Sequence[EpisodeSpec]
) -> tuple[JobAssignment, ...]:
    """Assign ordered task segments or harness-style shuffled episode shards."""
    groups = task_groups(episodes)
    if config.execution.parallel_unit == "task":
        return tuple(JobAssignment(indices) for indices in groups)
    replay = config.environment.options["backend"]["type"] == "libero"
    jobs = []
    for indices in groups:
        first = episodes[indices[0]]
        for offset, index in enumerate(indices):
            spec = episodes[index]
            if replay and (
                spec.initial_state_index != offset
                or spec.reset_seed != first.reset_seed
                or spec.task != first.task
                or spec.simulator_seed_scope != "task_environment"
            ):
                raise ValueError(
                    "LIBERO episode jobs require unchanged seeds and ordered fixed states"
                )
    if uses_harness(config):
        from alphaapollo.domains.robotics.runtime.backends.harness import resolve

        shard_items = resolve("vla_eval.orchestrator", "_shard_work_items")
        work = [(index, spec, 0) for index, spec in enumerate(episodes)]
        return tuple(
            JobAssignment(
                tuple(item[0] for item in shard_items(work, config.execution.concurrency, i))
            )
            for i in range(config.execution.concurrency)
        )
    if config.execution.episode_assignment == "shuffled":
        # Match the pinned harness's fixed-seed shuffle and round-robin membership.
        # Restore rollout order within each task so omitted resets can be replayed.
        shuffled = [index for indices in groups for index in indices]
        random.Random(SHUFFLE_SEED).shuffle(shuffled)
        for shard in range(min(config.execution.concurrency, len(shuffled))):
            assigned = set(shuffled[shard :: config.execution.concurrency])
            scored, reset_only = [], []
            for indices in groups:
                selected = [i for i in indices if i in assigned]
                scored.extend(selected)
                if replay and selected:
                    last = indices.index(selected[-1])
                    reset_only.extend(i for i in indices[:last] if i not in assigned)
            jobs.append(JobAssignment(tuple(scored), reset_only_indices=tuple(reset_only)))
        return tuple(jobs)
    for indices in groups:
        size = (len(indices) + config.execution.concurrency - 1) // config.execution.concurrency
        for start in range(0, len(indices), size):
            jobs.append(
                JobAssignment(indices[start : start + size], indices[:start] if replay else ())
            )
    return tuple(jobs)


def resource_identity(resources: RobotEvaluationResources) -> dict:
    return {
        name: _jsonable(getattr(resources, name))
        for name in (
            "method_identity",
            "adapter_identity",
            "deployment_identity",
            "backend_identity",
        )
    }


@dataclass(frozen=True)
class WorkerJob:
    """Verified inputs shared by both executors in this worker process."""

    request_path: Path
    config: RoboticsRunConfig
    episodes: tuple[EpisodeSpec, ...]
    job_index: int
    assignment: JobAssignment
    storage: EpisodePersistence
    expected_resources: dict
    robodojo_worker: RoboDojoWorkerAssignment | None

    @contextmanager
    def open_resources(self):
        from alphaapollo.workflows.setup.robotics.resources import (
            compose_robotics_evaluation_resources,
        )

        with compose_robotics_evaluation_resources(
            self.config, root=self.storage.root, robodojo_worker=self.robodojo_worker
        ) as resources:
            if resource_identity(resources) != self.expected_resources:
                raise RuntimeError("worker resource identity differs from the RunManifest")
            yield resources


def load_job(request_path: Path) -> WorkerJob:
    """Decode the canonical plan once and check the assignment before acquiring resources."""
    payload = json.loads(request_path.read_bytes())
    config = parse_robotics_run_config(payload["config"])
    validate_parallel_config(config)
    root = Path(payload["root"])
    manifest, plan = read_robotics_episode_plan(root)
    episodes = tuple(_episode_spec(entry["episode"]) for entry in plan["entries"])
    if config.execution.concurrency == 1 and "job_index" not in payload:
        # The serial harness baseline evaluates the entire canonical schedule.
        index = 0
        assignment = JobAssignment(tuple(range(len(episodes))))
    else:
        jobs = plan_jobs(config, episodes)
        index = payload["job_index"]
        if type(index) is not int or not 0 <= index < len(jobs):
            raise ValueError("parallel worker has an invalid job index")
        assignment = jobs[index]
        if "reset_prefix_indices" not in payload:
            raise ValueError("parallel worker assignment differs from the canonical episode plan")
    if (
        payload["indices"] != list(assignment.indices)
        or payload.get("reset_prefix_indices", []) != list(assignment.reset_prefix_indices)
        or payload.get("reset_only_indices", []) != list(assignment.reset_only_indices)
    ):
        raise ValueError("parallel worker assignment differs from the canonical episode plan")
    if manifest["backend"].get("parallel_execution") != parallel_identity(config):
        raise ValueError("parallel worker configuration differs from the RunManifest")
    storage = EpisodePersistence(
        root=root,
        profile=config.evaluation_profile,
        run_identity=plan["run_manifest_digest"],
        evaluator_identity=manifest["evaluator"]["identity"],
        formal_suites=tuple(plan["entries"][0]["formal_suites"]),
    )
    worker = (
        RoboDojoWorkerAssignment(**payload["robodojo_worker"])
        if "robodojo_worker" in payload
        else None
    )
    return WorkerJob(
        request_path=request_path,
        config=config,
        episodes=episodes,
        job_index=index,
        assignment=assignment,
        storage=storage,
        expected_resources=payload["expected_resources"],
        robodojo_worker=worker,
    )


def _episode_spec(data: dict) -> EpisodeSpec:
    return EpisodeSpec(
        **{
            **data,
            "task": RobotTask(**data["task"]),
            "settling_action": RobotAction(**data["settling_action"]),
        }
    )
