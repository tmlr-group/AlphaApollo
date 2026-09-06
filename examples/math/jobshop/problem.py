#!/usr/bin/env python3
"""Trusted instances, validation, scoring, and replay export for job-shop scheduling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 2
GENERATOR_VERSION = "released-flexible-factory-v2"
OPERATIONS_PER_JOB = 10
_TIME_EPSILON = 1e-8


class ScheduleDataError(ValueError):
    """An instance or optimizer output violates the scheduling contract."""


@dataclass(frozen=True, slots=True)
class Operation:
    eligible: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ScheduleCase:
    id: str
    operation_count: int
    machine_count: int
    seed: int
    split: str
    display: bool


@dataclass(frozen=True, slots=True)
class ScheduleSuite:
    task_id: str
    statement: str
    generator_version: str
    cases: tuple[ScheduleCase, ...]

    @property
    def training_cases(self) -> tuple[ScheduleCase, ...]:
        return tuple(case for case in self.cases if case.split == "training")

    @property
    def evaluation_cases(self) -> tuple[ScheduleCase, ...]:
        return tuple(case for case in self.cases if case.split == "evaluation")

    @property
    def display_cases(self) -> tuple[ScheduleCase, ...]:
        return tuple(case for case in self.evaluation_cases if case.display)


@dataclass(frozen=True, slots=True)
class Assignment:
    job: int
    operation: int
    machine: int
    start: float
    duration: int

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass(frozen=True, slots=True)
class ScoredSchedule:
    iteration: int
    label: str
    assignments: tuple[Assignment, ...]
    makespan: float
    total_idle: float
    load_deviation: float
    critical: tuple[tuple[int, int], ...]

    @property
    def rank(self) -> tuple[float, float, float]:
        return self.makespan, self.total_idle, self.load_deviation


@dataclass(frozen=True, slots=True)
class ScheduleCaseResult:
    case_id: str
    status: str
    candidate: ScoredSchedule | None
    best: ScoredSchedule


@dataclass(frozen=True, slots=True)
class ScheduleRound:
    iteration: int
    agent_summary: str
    algorithm: str
    algorithm_sha256: str
    code_changed: bool
    agent_seconds: float | None
    evaluation_seconds: float
    cases: tuple[ScheduleCaseResult, ...]
    error: str | None = None


def _positive_int(value: object, *, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ScheduleDataError(f"{where} must be a positive integer")
    return value


def load_suite(path: Path) -> ScheduleSuite:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScheduleDataError(f"could not load scheduling suite: {exc}") from exc
    if not isinstance(payload, dict):
        raise ScheduleDataError("scheduling suite must be one JSON object")
    required = {"task_id", "statement", "generator_version", "cases"}
    if set(payload) != required:
        raise ScheduleDataError(f"suite fields must be exactly {sorted(required)}")
    if payload["generator_version"] != GENERATOR_VERSION:
        raise ScheduleDataError(f"unsupported generator {payload['generator_version']!r}")
    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ScheduleDataError("cases must be a non-empty array")
    fields = {"id", "operation_count", "machine_count", "seed", "split", "display"}
    cases: list[ScheduleCase] = []
    for index, raw in enumerate(raw_cases):
        where = f"cases[{index}]"
        if not isinstance(raw, dict) or set(raw) != fields:
            raise ScheduleDataError(f"{where} fields must be exactly {sorted(fields)}")
        if not isinstance(raw["id"], str) or not raw["id"].strip():
            raise ScheduleDataError(f"{where}.id must be a non-empty string")
        split = raw["split"]
        if split not in {"training", "evaluation"}:
            raise ScheduleDataError(f"{where}.split must be training or evaluation")
        display = raw["display"]
        if not isinstance(display, bool) or display and split != "evaluation":
            raise ScheduleDataError(f"{where}.display must identify an evaluation case")
        operation_count = _positive_int(raw["operation_count"], where=f"{where}.operation_count")
        if operation_count % OPERATIONS_PER_JOB:
            raise ScheduleDataError(
                f"{where}.operation_count must be divisible by {OPERATIONS_PER_JOB}"
            )
        cases.append(
            ScheduleCase(
                id=raw["id"].strip(),
                operation_count=operation_count,
                machine_count=_positive_int(raw["machine_count"], where=f"{where}.machine_count"),
                seed=_positive_int(raw["seed"], where=f"{where}.seed"),
                split=split,
                display=display,
            )
        )
    if len({case.id for case in cases}) != len(cases):
        raise ScheduleDataError("case ids must be unique")
    suite = ScheduleSuite(
        task_id=str(payload["task_id"]),
        statement=str(payload["statement"]),
        generator_version=payload["generator_version"],
        cases=tuple(cases),
    )
    for count in sorted({case.operation_count for case in cases}):
        if sum(case.operation_count == count for case in suite.training_cases) != 1:
            raise ScheduleDataError(f"{count} operations needs one training case")
        evaluations = tuple(
            case for case in suite.evaluation_cases if case.operation_count == count
        )
        if len(evaluations) < 2 or sum(case.display for case in evaluations) != 1:
            raise ScheduleDataError(f"{count} operations needs evaluations and one display case")
    return suite


def generate_jobs(case: ScheduleCase) -> tuple[tuple[Operation, ...], ...]:
    """Generate longer flexible routes with alternate machines and correlated durations."""

    rng = np.random.default_rng(case.seed)
    machine_speed = rng.uniform(0.78, 1.30, size=case.machine_count)
    jobs: list[tuple[Operation, ...]] = []
    for job_index in range(case.operation_count // OPERATIONS_PER_JOB):
        operations: list[Operation] = []
        route_offset = int(rng.integers(0, case.machine_count))
        for operation_index in range(OPERATIONS_PER_JOB):
            primary = (route_offset + operation_index * 3 + job_index) % case.machine_count
            eligible = {primary}
            while len(eligible) < min(4, case.machine_count):
                eligible.add(int(rng.integers(0, case.machine_count)))
            work = int(rng.integers(9, 34))
            options = tuple(
                sorted(
                    (
                        machine,
                        max(
                            2,
                            int(
                                round(
                                    work
                                    * float(machine_speed[machine])
                                    * (0.88 + 0.28 * float(rng.random()))
                                )
                            ),
                        ),
                    )
                    for machine in eligible
                )
            )
            operations.append(Operation(options))
        jobs.append(tuple(operations))
    if sum(len(job) for job in jobs) != case.operation_count:
        raise RuntimeError("job generator produced the wrong operation count")
    return tuple(jobs)


def generate_release_times(case: ScheduleCase) -> tuple[int, ...]:
    """Generate deterministic times when each job becomes available to the factory."""

    rng = np.random.default_rng(case.seed ^ 0x5A17)
    job_count = case.operation_count // OPERATIONS_PER_JOB
    release_limit = max(12, int(round(math.sqrt(case.operation_count) * 3.0)))
    releases = [int(rng.integers(0, release_limit + 1)) for _ in range(job_count)]
    for index in range(max(1, job_count // 5)):
        releases[index] = 0
    return tuple(releases)


def _duration(operation: Operation, machine: int, *, where: str) -> int:
    durations = dict(operation.eligible)
    if machine not in durations:
        raise ScheduleDataError(f"{where} selects an ineligible machine")
    return durations[machine]


def _critical_chain(assignments: tuple[Assignment, ...]) -> tuple[tuple[int, int], ...]:
    by_key = {(item.job, item.operation): item for item in assignments}
    by_machine: dict[int, list[Assignment]] = {}
    for item in assignments:
        by_machine.setdefault(item.machine, []).append(item)
    previous_machine: dict[tuple[int, int], Assignment] = {}
    for items in by_machine.values():
        items.sort(key=lambda item: (item.start, item.end, item.job, item.operation))
        for previous, current in zip(items, items[1:], strict=False):
            previous_machine[(current.job, current.operation)] = previous
    current = max(assignments, key=lambda item: (item.end, item.start))
    chain: list[tuple[int, int]] = []
    while True:
        key = (current.job, current.operation)
        chain.append(key)
        predecessors: list[Assignment] = []
        if current.operation > 0:
            predecessors.append(by_key[(current.job, current.operation - 1)])
        machine_predecessor = previous_machine.get(key)
        if machine_predecessor is not None:
            predecessors.append(machine_predecessor)
        tight = [item for item in predecessors if abs(item.end - current.start) <= _TIME_EPSILON]
        if not tight:
            break
        current = max(tight, key=lambda item: item.end)
    chain.reverse()
    return tuple(chain)


def score_schedule(
    case: ScheduleCase,
    jobs: tuple[tuple[Operation, ...], ...],
    *,
    iteration: int,
    label: str,
    assignments: tuple[Assignment, ...],
) -> ScoredSchedule:
    expected_keys = {
        (job_index, operation_index)
        for job_index, job in enumerate(jobs)
        for operation_index in range(len(job))
    }
    by_key = {(item.job, item.operation): item for item in assignments}
    if len(by_key) != len(assignments) or set(by_key) != expected_keys:
        raise ScheduleDataError("assignments must schedule every operation exactly once")
    release_times = generate_release_times(case)
    for job_index, job in enumerate(jobs):
        if by_key[(job_index, 0)].start + _TIME_EPSILON < release_times[job_index]:
            raise ScheduleDataError("an assignment starts before its job is released")
        for operation_index in range(1, len(job)):
            previous = by_key[(job_index, operation_index - 1)]
            current = by_key[(job_index, operation_index)]
            if current.start + _TIME_EPSILON < previous.end:
                raise ScheduleDataError("an assignment violates job precedence")
    machines: dict[int, list[Assignment]] = {index: [] for index in range(case.machine_count)}
    for item in assignments:
        machines[item.machine].append(item)
    for items in machines.values():
        items.sort(key=lambda item: (item.start, item.end, item.job, item.operation))
        for previous, current in zip(items, items[1:], strict=False):
            if current.start + _TIME_EPSILON < previous.end:
                raise ScheduleDataError("assignments overlap on a machine")
    makespan = max(item.end for item in assignments)
    loads = [math.fsum(item.duration for item in machines[index]) for index in machines]
    mean_load = math.fsum(loads) / len(loads)
    return ScoredSchedule(
        iteration=iteration,
        label=label,
        assignments=assignments,
        makespan=makespan,
        total_idle=makespan * case.machine_count - math.fsum(loads),
        load_deviation=math.sqrt(math.fsum((load - mean_load) ** 2 for load in loads) / len(loads)),
        critical=_critical_chain(assignments),
    )


def baseline_schedule(case: ScheduleCase, *, iteration: int = 0) -> ScoredSchedule:
    jobs = generate_jobs(case)
    release_times = generate_release_times(case)
    machine_ready = [0.0] * case.machine_count
    assignments: list[Assignment] = []
    for job_index, job in enumerate(jobs):
        job_ready = float(release_times[job_index])
        for operation_index, operation in enumerate(job):
            choices = []
            for machine, duration in operation.eligible:
                start = max(job_ready, machine_ready[machine])
                choices.append((start + duration, start, duration, machine))
            _, start, duration, machine = min(choices)
            item = Assignment(job_index, operation_index, machine, start, duration)
            assignments.append(item)
            job_ready = item.end
            machine_ready[machine] = item.end
    return score_schedule(
        case,
        jobs,
        iteration=iteration,
        label="Sequential first-fit baseline",
        assignments=tuple(assignments),
    )


def baseline_schedules(cases: tuple[ScheduleCase, ...]) -> dict[str, ScoredSchedule]:
    return {case.id: baseline_schedule(case) for case in cases}


def parse_and_score_candidate(
    cases: tuple[ScheduleCase, ...], payload: object, *, iteration: int
) -> tuple[str, dict[str, ScoredSchedule]]:
    if not isinstance(payload, dict) or set(payload) != {"algorithm", "cases"}:
        raise ScheduleDataError("optimizer output fields must be exactly algorithm and cases")
    algorithm = payload["algorithm"]
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise ScheduleDataError("algorithm must be a non-empty string")
    raw_cases = payload["cases"]
    if not isinstance(raw_cases, list) or len(raw_cases) != len(cases):
        raise ScheduleDataError("optimizer must return every requested case exactly once")
    expected = {case.id: case for case in cases}
    scored: dict[str, ScoredSchedule] = {}
    for case_index, raw_case in enumerate(raw_cases):
        where = f"cases[{case_index}]"
        if not isinstance(raw_case, dict) or set(raw_case) != {"id", "assignments"}:
            raise ScheduleDataError(f"{where} fields must be exactly id and assignments")
        case_id = raw_case["id"]
        if not isinstance(case_id, str) or case_id not in expected or case_id in scored:
            raise ScheduleDataError(f"unknown or duplicate case id {case_id!r}")
        case = expected[case_id]
        jobs = generate_jobs(case)
        raw_assignments = raw_case["assignments"]
        if not isinstance(raw_assignments, list) or len(raw_assignments) != case.operation_count:
            raise ScheduleDataError(f"{where}.assignments must contain every operation")
        assignments: list[Assignment] = []
        fields = {"job", "operation", "machine", "start"}
        for index, raw in enumerate(raw_assignments):
            item_where = f"{where}.assignments[{index}]"
            if not isinstance(raw, dict) or set(raw) != fields:
                raise ScheduleDataError(f"{item_where} fields must be exactly {sorted(fields)}")
            job = raw["job"]
            operation_index = raw["operation"]
            machine = raw["machine"]
            start = raw["start"]
            indices = (job, operation_index, machine)
            if any(isinstance(value, bool) or not isinstance(value, int) for value in indices):
                raise ScheduleDataError(f"{item_where} indices must be integers")
            if not 0 <= job < len(jobs) or not 0 <= operation_index < len(jobs[job]):
                raise ScheduleDataError(f"{item_where} references an unknown operation")
            if not 0 <= machine < case.machine_count:
                raise ScheduleDataError(f"{item_where}.machine is out of range")
            if isinstance(start, bool) or not isinstance(start, (int, float)):
                raise ScheduleDataError(f"{item_where}.start must be a number")
            start_value = float(start)
            if not math.isfinite(start_value) or start_value < 0.0:
                raise ScheduleDataError(f"{item_where}.start must be finite and non-negative")
            assignments.append(
                Assignment(
                    job,
                    operation_index,
                    machine,
                    start_value,
                    _duration(jobs[job][operation_index], machine, where=item_where),
                )
            )
        scored[case_id] = score_schedule(
            case,
            jobs,
            iteration=iteration,
            label=algorithm.strip(),
            assignments=tuple(assignments),
        )
    return algorithm.strip(), scored


def candidate_status(candidate: ScoredSchedule, best: ScoredSchedule) -> str:
    if candidate.rank < best.rank:
        return "improved"
    if candidate.rank > best.rank:
        return "regressed"
    return "matched-best"


def _schedule_payload(schedule: ScoredSchedule, baseline: ScoredSchedule) -> dict[str, Any]:
    critical = set(schedule.critical)
    return {
        "assignments": [
            {
                "job": item.job,
                "operation": item.operation,
                "machine": item.machine,
                "start": item.start,
                "duration": item.duration,
                "critical": (item.job, item.operation) in critical,
            }
            for item in schedule.assignments
        ],
        "makespan": schedule.makespan,
        "total_idle": schedule.total_idle,
        "load_deviation": schedule.load_deviation,
        "improvement_percent": (baseline.makespan - schedule.makespan) / baseline.makespan * 100.0,
    }


def demo_payload(
    suite: ScheduleSuite,
    *,
    rounds: tuple[ScheduleRound, ...],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    if tuple(round_.iteration for round_ in rounds) != tuple(range(1, len(rounds) + 1)):
        raise ScheduleDataError("rounds must be consecutive and start at one")
    baselines = baseline_schedules(suite.evaluation_cases)
    cases: list[dict[str, Any]] = []
    for display_case in _richest_display_cases(suite, rounds):
        family = tuple(
            case
            for case in suite.evaluation_cases
            if case.operation_count == display_case.operation_count
        )
        baseline = baselines[display_case.id]
        frames: list[dict[str, Any]] = [
            {
                "iteration": 0,
                "status": "unanswered",
                "candidate": None,
                "best": _schedule_payload(baseline, baseline),
                "aggregate": {"best_normalized_makespan": 1.0, "case_count": len(family)},
            }
        ]
        for round_ in rounds:
            by_id = {result.case_id: result for result in round_.cases}
            result = by_id[display_case.id]
            normalized = math.fsum(
                by_id[case.id].best.makespan / baselines[case.id].makespan for case in family
            ) / len(family)
            frames.append(
                {
                    "iteration": round_.iteration,
                    "status": result.status,
                    "candidate": (
                        None
                        if result.candidate is None
                        else _schedule_payload(result.candidate, baseline)
                    ),
                    "best": _schedule_payload(result.best, baseline),
                    "aggregate": {
                        "best_normalized_makespan": normalized,
                        "best_improvement_percent": (1.0 - normalized) * 100.0,
                        "case_count": len(family),
                    },
                }
            )
        cases.append(
            {
                "id": display_case.id,
                "operation_count": display_case.operation_count,
                "machine_count": display_case.machine_count,
                "job_count": display_case.operation_count // OPERATIONS_PER_JOB,
                "evaluation_case_count": len(family),
                "solutions": frames,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "alphaapollo_feedback_loop_external_codex",
        "suite": {
            "task_id": suite.task_id,
            "generator_version": suite.generator_version,
            "objective": "makespan",
        },
        "run": {
            "algorithm": rounds[-1].algorithm if rounds else "no submitted solution",
            "iterations": [
                {
                    "iteration": round_.iteration,
                    "agent_summary": round_.agent_summary,
                    "algorithm": round_.algorithm,
                    "code_changed": round_.code_changed,
                    "agent_seconds": round_.agent_seconds,
                    "evaluation_seconds": round_.evaluation_seconds,
                    "valid": round_.error is None,
                    "error": round_.error,
                }
                for round_ in rounds
            ],
            **provenance,
        },
        "cases": cases,
    }


def write_demo_javascript(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(f"window.JOBSHOP_SCALE_RUN={encoded};\n", encoding="utf-8")


def _richest_display_cases(
    suite: ScheduleSuite, rounds: tuple[ScheduleRound, ...]
) -> tuple[ScheduleCase, ...]:
    """Choose the held-out case that makes the recorded evolution easiest to see."""

    selected: list[ScheduleCase] = []
    for operation_count in sorted({case.operation_count for case in suite.evaluation_cases}):
        family = tuple(
            case for case in suite.evaluation_cases if case.operation_count == operation_count
        )

        def richness(case: ScheduleCase) -> tuple[int, int, int, bool]:
            values: list[float] = []
            improvements = 0
            latest_improvement = 0
            for round_ in rounds:
                result = next(item for item in round_.cases if item.case_id == case.id)
                if result.candidate is not None:
                    values.append(result.candidate.makespan)
                if result.status == "improved":
                    improvements += 1
                    latest_improvement = round_.iteration
            return len(set(values)), improvements, latest_improvement, case.display

        selected.append(max(family, key=richness))
    return tuple(selected)
