# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared constants, primitive validation guards, and template/route hooks."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from string import Formatter
from typing import Any, TypeVar

from alphaapollo.records._json import ConfigError
from alphaapollo.workflows.graph import (
    MAX_SEMANTIC_ROUTE_STATES,
    TRANSITION_CONDITIONS,
)
from alphaapollo.workflows.graph import (
    _validate_semantic_route_reachability as _graph_validate_semantic_route_reachability,
)

_FACADE_MODULE_NAME = "alphaapollo.workflows.config"
_T = TypeVar("_T")

CONFIG_VERSION = 1
_STEP_KINDS = frozenset({"agent", "verifier"})
_TRANSITION_CONDITIONS = TRANSITION_CONDITIONS
_AGENT_VERIFIER_OUTPUT_FORMATS = frozenset({"json", "verdict-line"})
_ENSEMBLE_STRATEGIES = frozenset({"first", "majority_vote"})
_ENSEMBLE_SELECTION_KEYS = frozenset({"exact_text", "declared_answer"})
_DATASET_FORMATS = frozenset({"json", "jsonl", "parquet"})
# ``direct`` is the v1 wire shape: decode the selected field as a JSON object
# and pass that object through unchanged.  ``robot_task`` is the canonical
# robotics envelope validated at the loader boundary.  The explicit
# discriminator is kept so a further envelope can be added there without
# guessing a schema from private data.
_TASK_PAYLOAD_ENVELOPES = frozenset({"direct", "robot_task"})
_OUTPUT_FORMATS = frozenset({"json", "jsonl"})
_MAX_LOOP_ITERATIONS = 100
_MAX_SEMANTIC_ROUTE_STATES = MAX_SEMANTIC_ROUTE_STATES
_MAX_ENSEMBLE_REPLICAS = 64
_TEMPLATE_FIELDS = frozenset(
    {
        "branch_index",
        "candidate",
        "feedback",
        "input_id",
        "inputs",
        "iteration",
        "metadata",
        "model",
        "previous_output",
        "problem",
        "request_id",
        "role",
        "tools",
    }
)


def _facade_override(name: str, default: _T) -> _T:
    """Resolve an attribute via the facade module when loaded so test overrides apply."""

    facade = sys.modules.get(_FACADE_MODULE_NAME)
    return getattr(facade, name, default) if facade is not None else default


def _template_uses_inputs(template: str) -> bool:
    return any(field_name == "inputs" for _, field_name, _, _ in Formatter().parse(template))


def _validate_template(template: str, *, where: str) -> None:
    _require_string(template, where)
    try:
        parsed = tuple(Formatter().parse(template))
    except ValueError as exc:
        raise ConfigError(f"{where} is not a valid template: {exc}") from exc
    for _literal, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if field_name not in _TEMPLATE_FIELDS:
            raise ConfigError(
                f"{where} uses unsupported placeholder {field_name!r}; expected one of "
                f"{sorted(_TEMPLATE_FIELDS)}"
            )
        if format_spec or conversion:
            raise ConfigError(f"{where} placeholders cannot use conversions or format specs")


# Kept as a private compatibility hook for callers that instrument config
# validation.  The implementation lives in ``workflows.graph``; this hook
# preserves the old patch point while allowing the semantic layer to be shared
# with the executor.
def _validate_semantic_route_reachability(
    entry: str,
    steps: Mapping[str, Any],
    outgoing: Mapping[str, Sequence[tuple[int, Any]]],
) -> None:
    max_states = _facade_override("_MAX_SEMANTIC_ROUTE_STATES", _MAX_SEMANTIC_ROUTE_STATES)
    _graph_validate_semantic_route_reachability(
        entry,
        steps,
        outgoing,
        ConfigError,
        max_states=max_states,
    )


def _resolve_path(value: Any, base_dir: Path, where: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise ConfigError(f"{where} must be a path string")
    if not str(value).strip():
        raise ConfigError(f"{where} must be non-empty")
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ConfigError(f"{where} keys must be strings")
    return dict(value)


def _sequence(value: Any, where: str) -> tuple[Any, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ConfigError(f"{where} must be a list")
    return tuple(value)


def _closed_options(
    value: object,
    *,
    allowed: set[str],
    required: set[str],
    where: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    raw = dict(value)
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"{where} contains unknown keys: {unknown}")
    missing = sorted(required - set(raw))
    if missing:
        raise ConfigError(f"{where} is missing required keys: {missing}")
    return raw


def _non_empty_string(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")
    return value


def _positive_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{where} must be a positive int")
    return value


def _positive_finite_number(value: object, where: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ConfigError(f"{where} must be finite and positive")
    return float(value)


def _non_empty_string_value(value: object, where: str) -> str:
    _non_empty_string(value, where)
    assert isinstance(value, str)
    return value


def _reject_unknown(raw: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"unknown {where} keys: {unknown}")


def _require_keys(raw: Mapping[str, Any], required: set[str], where: str) -> None:
    missing = sorted(required - set(raw))
    if missing:
        raise ConfigError(f"missing {where} keys: {missing}")


def _unique_by_id(values: Sequence[Any], noun: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for value in values:
        if value.id in result:
            raise ConfigError(f"duplicate {noun} id {value.id!r}")
        result[value.id] = value
    return result


def _typed_tuple(value: Any, expected: type, where: str) -> tuple[Any, ...]:
    if not isinstance(value, (tuple, list)):
        raise ConfigError(f"workflow.{where} must be a sequence")
    result = tuple(value)
    if not all(isinstance(item, expected) for item in result):
        raise ConfigError(f"workflow.{where} contains an invalid record")
    return result


def _raw_string(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string")
    return value


def _optional_string(value: Any, where: str) -> str | None:
    if value is None:
        return None
    return _raw_string(value, where)


def _raw_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer")
    return value


def _raw_string_tuple(value: Any, where: str) -> tuple[str, ...]:
    return _string_tuple(_sequence(value, where), where=where)


def _string_tuple(
    value: Any,
    *,
    where: str,
    identifiers: bool = False,
) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise ConfigError(f"{where} must be a list of strings")
    result = tuple(value)
    for item in result:
        if identifiers:
            _require_identifier(item, where)
        else:
            _require_non_empty_string(item, where)
    return result


def _require_string(value: Any, where: str) -> None:
    if not isinstance(value, str):
        raise ConfigError(f"{where} must be a string")


def _require_non_empty_string(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")


def _require_identifier(value: Any, where: str) -> None:
    _require_non_empty_string(value, where)
    if not value.replace("_", "").replace("-", "").isalnum():
        raise ConfigError(f"{where} must contain only letters, numbers, '_' or '-', got {value!r}")


def _require_positive_int(value: Any, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{where} must be a positive int")


def _require_int(
    value: Any,
    where: str,
    *,
    minimum: int,
    maximum: int,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be an integer")
    if not minimum <= value <= maximum:
        raise ConfigError(f"{where} must be between {minimum} and {maximum}")
