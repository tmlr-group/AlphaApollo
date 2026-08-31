"""Frozen MATLAB topology problem and bounded agent strategy contract."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUITE_VERSION = "fixed-material-multiload-topology-v1"
STRATEGIES = (
    "redistribute",
    "filter_checkerboard",
    "strengthen_wind",
    "reduce_gray",
    "recover_islands",
)
MATERIAL_TOLERANCE = 5e-4


class MatlabTopologyDataError(ValueError):
    """The suite or model-authored strategy violates the task contract."""


@dataclass(frozen=True, slots=True)
class MatlabTopologySuite:
    task_id: str
    statement: str
    suite_version: str
    nelx: int
    nely: int
    volume_fraction: float
    penalization: float
    filter_radius: float
    load_weights: list[float]

    @property
    def problem(self) -> dict[str, Any]:
        return {
            "nelx": self.nelx,
            "nely": self.nely,
            "volume_fraction": self.volume_fraction,
            "penalization": self.penalization,
            "filter_radius": self.filter_radius,
            "load_weights": list(self.load_weights),
        }


def load_suite(path: Path) -> MatlabTopologySuite:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MatlabTopologyDataError(f"could not load MATLAB suite: {exc}") from exc
    fields = {
        "task_id",
        "statement",
        "suite_version",
        "nelx",
        "nely",
        "volume_fraction",
        "penalization",
        "filter_radius",
        "load_weights",
    }
    if not isinstance(payload, dict) or set(payload) != fields:
        raise MatlabTopologyDataError(f"MATLAB suite fields must be exactly {sorted(fields)}")
    for name in ("task_id", "statement", "suite_version"):
        if not isinstance(payload[name], str) or not payload[name].strip():
            raise MatlabTopologyDataError(f"MATLAB suite {name} must be non-empty")
    if payload["suite_version"] != SUITE_VERSION:
        raise MatlabTopologyDataError(f"unsupported MATLAB suite {payload['suite_version']!r}")
    if isinstance(payload["nelx"], bool) or not isinstance(payload["nelx"], int):
        raise MatlabTopologyDataError("MATLAB nelx must be an integer")
    if isinstance(payload["nely"], bool) or not isinstance(payload["nely"], int):
        raise MatlabTopologyDataError("MATLAB nely must be an integer")
    if not 4 <= payload["nelx"] <= 500 or not 4 <= payload["nely"] <= 200:
        raise MatlabTopologyDataError("MATLAB grid dimensions are outside the tool bounds")
    for name in ("volume_fraction", "penalization", "filter_radius"):
        value = payload[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise MatlabTopologyDataError(f"MATLAB {name} must be finite and numeric")
    weights = payload["load_weights"]
    if (
        not isinstance(weights, list)
        or len(weights) != 3
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in weights
        )
        or not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise MatlabTopologyDataError(
            "MATLAB load_weights must be three positive values summing to one"
        )
    return MatlabTopologySuite(**payload)


def parse_strategy(payload: object) -> dict[str, Any]:
    fields = {
        "algorithm",
        "strategy",
        "penalization",
        "filter_radius",
        "move_limit",
        "projection_beta",
    }
    if not isinstance(payload, dict) or set(payload) != fields:
        raise MatlabTopologyDataError(f"strategy fields must be exactly {sorted(fields)}")
    algorithm = payload["algorithm"]
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise MatlabTopologyDataError("strategy algorithm must be a non-empty string")
    if payload["strategy"] not in STRATEGIES:
        raise MatlabTopologyDataError(f"strategy must be one of {STRATEGIES}")
    bounds = {
        "penalization": (1.0, 5.0),
        "filter_radius": (1.0, 12.0),
        "move_limit": (0.0, 0.5),
        "projection_beta": (0.0, 32.0),
    }
    result = {"algorithm": algorithm.strip(), "strategy": payload["strategy"]}
    for name, (lower, upper) in bounds.items():
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise MatlabTopologyDataError(f"{name} must be numeric")
        value = float(value)
        lower_ok = value > lower if name == "move_limit" else value >= lower
        if not math.isfinite(value) or not lower_ok or value > upper:
            comparator = "greater than 0" if name == "move_limit" else f"at least {lower}"
            raise MatlabTopologyDataError(f"{name} must be {comparator} and at most {upper}")
        result[name] = value
    return result


def public_problem(suite: MatlabTopologySuite) -> dict[str, Any]:
    return {
        "task_id": suite.task_id,
        "objective": "minimize weighted compliance under fixed material and three load cases",
        "grid": {"nelx": suite.nelx, "nely": suite.nely},
        "volume_fraction": suite.volume_fraction,
        "load_weights": suite.load_weights,
        "strategy_values": list(STRATEGIES),
        "penalization": {"minimum": 1.0, "maximum": 5.0},
        "filter_radius": {"minimum": 1.0, "maximum": 12.0},
        "move_limit": {"exclusive_minimum": 0.0, "maximum": 0.5},
        "projection_beta": {"minimum": 0.0, "maximum": 32.0},
    }


def baseline_state(suite: MatlabTopologySuite) -> dict[str, Any]:
    """Return the complete uniform incumbent before trusted MATLAB scoring."""

    density = [[suite.volume_fraction for _ in range(suite.nelx)] for _ in range(suite.nely)]
    return {
        "kind": "matlab_topology_state",
        "problem": suite.problem,
        "iteration": 0,
        "density": density,
        "metrics": {},
        "action": {},
    }


def validate_candidate_state(
    payload: object,
    suite: MatlabTopologySuite,
    *,
    expected_iteration: int,
    expected_action: dict[str, Any],
) -> dict[str, Any]:
    """Validate the complete Agent-produced state without trusting its score."""

    fields = {"kind", "problem", "iteration", "density", "metrics", "action"}
    if not isinstance(payload, dict) or set(payload) != fields:
        raise MatlabTopologyDataError(f"candidate fields must be exactly {sorted(fields)}")
    if payload["kind"] != "matlab_topology_state":
        raise MatlabTopologyDataError("candidate kind must be matlab_topology_state")
    if payload["problem"] != suite.problem:
        raise MatlabTopologyDataError("candidate changed the frozen MATLAB problem")
    if payload["iteration"] != expected_iteration:
        raise MatlabTopologyDataError("candidate iteration does not match the Workflow round")
    if payload["action"] != expected_action:
        raise MatlabTopologyDataError("candidate action does not match strategy.json")
    if not isinstance(payload["metrics"], dict):
        raise MatlabTopologyDataError("candidate metrics must be an object")

    density = payload["density"]
    if not isinstance(density, list) or len(density) != suite.nely:
        raise MatlabTopologyDataError("candidate density height does not match nely")
    normalized: list[list[float]] = []
    flattened: list[float] = []
    for row in density:
        if not isinstance(row, list) or len(row) != suite.nelx:
            raise MatlabTopologyDataError("candidate density width does not match nelx")
        normalized_row: list[float] = []
        for value in row:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise MatlabTopologyDataError("candidate density values must be finite in [0, 1]")
            number = float(value)
            normalized_row.append(number)
            flattened.append(number)
        normalized.append(normalized_row)
    volume = math.fsum(flattened) / len(flattened)
    if abs(volume - suite.volume_fraction) > MATERIAL_TOLERANCE:
        raise MatlabTopologyDataError("candidate violated the fixed material fraction")

    candidate = deepcopy(payload)
    candidate["density"] = normalized
    candidate["metrics"] = {}
    candidate["constraints"] = {
        "dimensions_ok": True,
        "load_case_count": 3,
        "material_ok": True,
    }
    return candidate


def validate_trusted_metrics(payload: object, *, actual_volume: float) -> dict[str, Any]:
    """Validate the small metric record returned by trusted MATLAB task code."""

    fields = {
        "compliance",
        "load_compliances",
        "max_displacement",
        "volume_fraction",
        "gray_fraction",
    }
    if not isinstance(payload, dict) or set(payload) != fields:
        raise MatlabTopologyDataError(f"MATLAB metric fields must be exactly {sorted(fields)}")
    compliance = _positive_metric(payload["compliance"], "compliance")
    loads = payload["load_compliances"]
    if not isinstance(loads, list) or len(loads) != 3:
        raise MatlabTopologyDataError("MATLAB must report exactly three load compliances")
    load_compliances = [_positive_metric(value, "load_compliances") for value in loads]
    displacement = _nonnegative_metric(payload["max_displacement"], "max_displacement")
    volume = _finite_metric(payload["volume_fraction"], "volume_fraction")
    if abs(volume - actual_volume) > MATERIAL_TOLERANCE:
        raise MatlabTopologyDataError("MATLAB volume metric disagrees with candidate density")
    gray = _finite_metric(payload["gray_fraction"], "gray_fraction")
    if not 0.0 <= gray <= 1.0:
        raise MatlabTopologyDataError("MATLAB gray_fraction must be in [0, 1]")
    return {
        "compliance": compliance,
        "load_compliances": load_compliances,
        "max_displacement": displacement,
        "volume_fraction": actual_volume,
        "gray_fraction": gray,
    }


def _finite_metric(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise MatlabTopologyDataError(f"MATLAB {name} must be finite and numeric")
    return float(value)


def _positive_metric(value: object, name: str) -> float:
    result = _finite_metric(value, name)
    if result <= 0:
        raise MatlabTopologyDataError(f"MATLAB {name} must be positive")
    return result


def _nonnegative_metric(value: object, name: str) -> float:
    result = _finite_metric(value, name)
    if result < 0:
        raise MatlabTopologyDataError(f"MATLAB {name} must be non-negative")
    return result


def write_demo_javascript(payload: dict[str, Any], path: Path) -> None:
    public_payload = deepcopy(payload)
    for round_ in public_payload.get("rounds", ()):
        if isinstance(round_, dict) and isinstance(round_.get("agent_summary"), str):
            round_["agent_summary"] = _public_agent_summary(round_["agent_summary"])
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(public_payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(f"window.ALPHAAPOLLO_MATH_RUN={encoded};\n", encoding="utf-8")


def _public_agent_summary(summary: str) -> str:
    """Keep model prose while dropping machine-local Markdown link targets."""

    return re.sub(r"\[([^\]\n]+)\]\(/[^)\n]+\)", r"\1", summary)


__all__ = [
    "MatlabTopologyDataError",
    "MatlabTopologySuite",
    "MATERIAL_TOLERANCE",
    "baseline_state",
    "load_suite",
    "parse_strategy",
    "public_problem",
    "validate_candidate_state",
    "validate_trusted_metrics",
    "write_demo_javascript",
]
