"""Source-grounded dynamic batch controller for ComBEE.

ComBEE §3.3 profiles one trial at candidate batch sizes, estimates
``T_epoch(bs) = d(bs) * N_train / bs``, fits ``A * bs**(-alpha)``, and chooses
the latency plateau. The paper uses a plateau slope threshold equal to 1.6% of
the peak fitted slope magnitude; this module exposes that constant explicitly.
"""

from __future__ import annotations

import json
import math
import statistics
import threading
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from alphahebe.prompt_search.compute import ComputeBudgetExceeded, ComputeMeter
from alphahebe.prompt_search.sampling import BATCH_EXECUTION_SEQUENTIAL

_SOURCE_IDENTITY = {
    "paper": "arXiv:2604.04247#section-3.3",
    "plateau_fraction": 0.016,
    "upstream_reference": "gepa-ai/gepa@67da814e33328e6714c3636428d03c86adb66cd7",
}


@dataclass(frozen=True, slots=True)
class BatchControllerConfig:
    mode: str = "fixed"
    fixed_size: int = 4
    candidate_sizes: tuple[int, ...] = (4, 9, 16, 25)
    warmup_repeats: int = 1
    plateau_fraction: float = 0.016

    def __post_init__(self) -> None:
        if self.mode not in {"fixed", "adaptive"}:
            raise ValueError("batch controller mode must be 'fixed' or 'adaptive'")
        for name in ("fixed_size", "warmup_repeats"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.candidate_sizes:
            raise ValueError("candidate_sizes must not be empty")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in self.candidate_sizes
        ):
            raise ValueError("candidate_sizes must contain positive integers")
        if tuple(sorted(set(self.candidate_sizes))) != self.candidate_sizes:
            raise ValueError("candidate_sizes must be strictly increasing and unique")
        if self.mode == "adaptive" and self.candidate_sizes[0] < 4:
            raise ValueError("adaptive candidate_sizes must be at least 4 for Map/Reduce")
        if (
            isinstance(self.plateau_fraction, bool)
            or not isinstance(self.plateau_fraction, (int, float))
            or not math.isfinite(self.plateau_fraction)
            or not 0 < self.plateau_fraction < 1
        ):
            raise ValueError("plateau_fraction must be finite and in (0, 1)")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> BatchControllerConfig:
        options = dict(value or {})
        allowed = {
            "candidate_sizes",
            "fixed_size",
            "mode",
            "plateau_fraction",
            "warmup_repeats",
        }
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"unknown ComBEE batch_controller fields: {sorted(unknown)}")
        if "candidate_sizes" in options:
            raw = options["candidate_sizes"]
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
                raise TypeError("candidate_sizes must be a sequence of integers")
            options["candidate_sizes"] = tuple(raw)
        return cls(**options)


@dataclass(frozen=True, slots=True)
class BatchTimingObservation:
    batch_size: int
    trainset_size: int
    queue_s: float
    map_makespan_s: float
    aggregate_service_s: float
    reduce_s: float
    observed_concurrency: int
    transport_mode: str
    success: bool = True

    @property
    def delay_s(self) -> float:
        return self.map_makespan_s + self.reduce_s


@dataclass(frozen=True, slots=True)
class BatchFailureObservation:
    """A failed controller trial; unavailable timing is recorded honestly."""

    batch_size: int
    trainset_size: int
    phase: str
    transport_mode: str
    error_type: str
    queue_s: str = "UNKNOWN"
    map_makespan_s: str = "UNKNOWN"
    aggregate_service_s: str = "UNKNOWN"
    reduce_s: str = "UNKNOWN"
    success: bool = False

    def __post_init__(self) -> None:
        for name in ("batch_size", "trainset_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("phase", "transport_mode", "error_type"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in (
            "queue_s",
            "map_makespan_s",
            "aggregate_service_s",
            "reduce_s",
        ):
            if getattr(self, name) != "UNKNOWN":
                raise ValueError(f"failed attempt {name} must be UNKNOWN")
        if self.success is not False:
            raise ValueError("failed controller attempt must have success=false")


class ComBEEBatchController:
    """Profile candidate sizes, fit the paper curve, and persist each decision."""

    def __init__(
        self,
        config: BatchControllerConfig,
        *,
        backend_identity: str,
        meter: ComputeMeter,
        state_path: Path | None = None,
        resume: bool = False,
    ) -> None:
        if not backend_identity.strip():
            raise ValueError("batch controller requires a non-empty backend identity")
        self.config = config
        self._backend_identity = backend_identity
        self._meter = meter
        self._state_path = state_path
        self._lock = threading.RLock()
        self._observations: list[BatchTimingObservation] = []
        self._failures: list[BatchFailureObservation] = []
        self._selected_size: int | None = None
        self._fit: dict[str, float] | None = None
        if resume:
            self._load()
        else:
            self._persist()

    def next_batch_size(self, *, available_examples: int) -> int:
        """Choose a size that fits data, hard calls, and remaining wall time."""

        if isinstance(available_examples, bool) or not isinstance(available_examples, int):
            raise TypeError("available_examples must be an integer")
        if available_examples < 1:
            raise ValueError("available_examples must be positive")
        with self._lock:
            affordable = self._affordable_sizes(available_examples)
            if not affordable:
                raise ComputeBudgetExceeded("no ComBEE batch size fits the remaining hard budget")
            if self.config.mode == "fixed":
                return max(size for size in affordable if size <= self.config.fixed_size)
            counts = {
                size: sum(obs.batch_size == size and obs.success for obs in self._observations)
                for size in affordable
            }
            for size in affordable:
                if counts[size] < self.config.warmup_repeats:
                    return size
            if self._selected_size not in affordable:
                self._fit_and_select(affordable)
            assert self._selected_size is not None
            return self._selected_size

    def observe(self, observation: BatchTimingObservation) -> None:
        """Record one real trial and update the plateau after profiling completes."""

        if self.config.mode != "adaptive":
            return
        self._validate_observation(observation)
        with self._lock:
            self._observations.append(observation)
            eligible = [
                size
                for size in self.config.candidate_sizes
                if sum(obs.batch_size == size and obs.success for obs in self._observations)
                >= self.config.warmup_repeats
            ]
            if len(eligible) == len(self.config.candidate_sizes):
                self._fit_and_select(eligible)
            self._persist()

    def _validate_observation(self, observation: BatchTimingObservation) -> None:
        if observation.batch_size not in self.config.candidate_sizes:
            raise ValueError("adaptive observation batch_size is not a configured candidate")
        if (
            isinstance(observation.trainset_size, bool)
            or not isinstance(observation.trainset_size, int)
            or observation.trainset_size < observation.batch_size
        ):
            raise ValueError("trainset_size must be an integer at least as large as batch_size")
        if observation.success is not True:
            raise ValueError("successful controller observation must have success=true")
        if observation.transport_mode == BATCH_EXECUTION_SEQUENTIAL:
            raise RuntimeError("adaptive ComBEE requires genuine concurrent transport")
        if (
            isinstance(observation.observed_concurrency, bool)
            or not isinstance(observation.observed_concurrency, int)
            or observation.observed_concurrency < 2
        ):
            raise RuntimeError("adaptive ComBEE observed no overlapping Map requests")
        for name in (
            "queue_s",
            "map_makespan_s",
            "aggregate_service_s",
            "reduce_s",
        ):
            value = getattr(observation, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a real non-negative timing")
        if observation.delay_s <= 0:
            raise ValueError("adaptive ComBEE requires a positive observed delay")

    def record_failure(
        self,
        *,
        batch_size: int,
        trainset_size: int,
        phase: str,
        transport_mode: str,
        error_type: str,
    ) -> None:
        """Persist one failed adaptive trial without inventing missing timings."""

        if self.config.mode != "adaptive":
            return
        for name, value in (("batch_size", batch_size), ("trainset_size", trainset_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in (
            ("phase", phase),
            ("transport_mode", transport_mode),
            ("error_type", error_type),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        with self._lock:
            self._failures.append(
                BatchFailureObservation(
                    batch_size=batch_size,
                    trainset_size=trainset_size,
                    phase=phase,
                    transport_mode=transport_mode,
                    error_type=error_type,
                )
            )
            self._persist()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "source": dict(_SOURCE_IDENTITY),
                "config": _config_record(self.config),
                "backend_identity": self._backend_identity,
                "selected_size": self._selected_size,
                "fit": dict(self._fit) if self._fit is not None else None,
                "observations": [asdict(observation) for observation in self._observations],
                "failed_attempts": [asdict(failure) for failure in self._failures],
            }

    def _affordable_sizes(self, available: int) -> list[int]:
        task_remaining = self._meter.remaining_calls("task")
        verify_remaining = self._meter.remaining_calls("verify")
        reflection_remaining = self._meter.remaining_calls("reflection")
        remaining_wall = self._meter.remaining_wall_time_s()
        sizes = (
            tuple(range(1, min(self.config.fixed_size, available) + 1))
            if self.config.mode == "fixed"
            else self.config.candidate_sizes
        )
        affordable: list[int] = []
        for size in sizes:
            if size > available:
                continue
            # GEPA evaluates a parent and child on the sampled minibatch.
            if 2 * size > task_remaining or 2 * size > verify_remaining:
                continue
            reflection_calls = 1 if size < 4 else int(math.sqrt(size)) + 1
            if reflection_calls > reflection_remaining:
                continue
            delays = [obs.delay_s for obs in self._observations if obs.batch_size == size]
            if delays and statistics.median(delays) > remaining_wall:
                continue
            affordable.append(size)
        return affordable

    def _fit_and_select(self, sizes: Sequence[int]) -> None:
        points: list[tuple[float, float]] = []
        for size in sizes:
            matching = [obs for obs in self._observations if obs.batch_size == size and obs.success]
            if not matching:
                continue
            delay = statistics.mean(obs.delay_s for obs in matching)
            trainset_size = matching[-1].trainset_size
            epoch_time = delay * trainset_size / size
            points.append((math.log(size), math.log(epoch_time)))
        if len(points) < 2:
            self._selected_size = min(sizes)
            self._fit = {"alpha": 0.0, "A": math.exp(points[0][1]) if points else 0.0}
            return
        mean_x = statistics.mean(x for x, _ in points)
        mean_y = statistics.mean(y for _, y in points)
        denominator = sum((x - mean_x) ** 2 for x, _ in points)
        slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / denominator
        alpha = max(0.0, -slope)
        coefficient = math.exp(mean_y + alpha * mean_x)
        if alpha == 0:
            plateau = float(min(sizes))
        else:
            smallest = float(min(sizes))
            peak_slope = alpha * coefficient * smallest ** (-alpha - 1)
            tau = self.config.plateau_fraction * peak_slope
            plateau = (alpha * coefficient / tau) ** (1 / (alpha + 1))
        selected = [size for size in sizes if size <= plateau]
        self._selected_size = max(selected, default=min(sizes))
        self._fit = {
            "alpha": alpha,
            "A": coefficient,
            "plateau_batch_size": plateau,
            "selected_batch_size": float(self._selected_size),
        }

    def _persist(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.snapshot(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self._state_path)

    def _load(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            raise ValueError("ComBEE controller resume state is missing")
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("ComBEE controller resume state is unreadable") from exc
        expected = {
            "source": _SOURCE_IDENTITY,
            "config": _config_record(self.config),
            "backend_identity": self._backend_identity,
        }
        if any(payload.get(key) != value for key, value in expected.items()):
            raise ValueError("ComBEE controller resume identity does not match this run")
        selected_size = payload.get("selected_size")
        if selected_size is not None and selected_size not in self.config.candidate_sizes:
            raise ValueError("ComBEE controller state has an invalid selected_size")
        fit = payload.get("fit")
        if fit is not None and (
            not isinstance(fit, Mapping)
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in fit.values()
            )
        ):
            raise ValueError("ComBEE controller state has an invalid fit")
        observations = [
            BatchTimingObservation(**observation) for observation in payload.get("observations", [])
        ]
        for observation in observations:
            self._validate_observation(observation)
        failures = [
            BatchFailureObservation(**failure) for failure in payload.get("failed_attempts", [])
        ]
        self._selected_size = selected_size
        self._fit = dict(fit) if fit is not None else None
        self._observations = observations
        self._failures = failures


def _config_record(config: BatchControllerConfig) -> dict[str, Any]:
    record = asdict(config)
    record["candidate_sizes"] = list(config.candidate_sizes)
    return record


__all__ = [
    "BatchControllerConfig",
    "BatchFailureObservation",
    "BatchTimingObservation",
    "ComBEEBatchController",
]
