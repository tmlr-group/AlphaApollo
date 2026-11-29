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

"""Prepared public input readers, split filtering, and task-payload joining."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.config import RunConfig


class InputDataError(ValueError):
    """A prepared dataset does not satisfy its explicit public-field mapping."""


# Envelopes this decoder can actually shape. Kept separate from
# ``DatasetConfig``'s accepted set so a new envelope cannot reach the loader
# without a decoder for it.
_DECODABLE_ENVELOPES = frozenset({"direct", "robot_task"})


def load_prepared_inputs(config: RunConfig) -> tuple[WorkflowInput, ...]:
    """Load the public prepared dataset through ``RunConfig``'s field whitelist."""

    dataset = config.dataset
    records = _read_input_records(dataset.path, dataset.format, dataset.split)
    task_payloads: Mapping[str, Mapping[str, Any]] = {}
    if dataset.task_payload_path is not None:
        # A task-payload path already names one concrete private split file.
        # Prepared private rows intentionally have no public ``split`` column.
        private_records = _read_input_records(
            dataset.task_payload_path,
            dataset.task_payload_format or dataset.format,
            None,
        )
        task_payloads = _task_payloads(private_records, config)
    return _records_to_inputs(records, config, task_payloads=task_payloads)


def _read_input_records(path: Path, format_: str, split: str | None) -> list[Mapping[str, Any]]:
    if format_ == "json":
        return _read_json_records(path, split)
    if format_ == "jsonl":
        return _read_jsonl_records(path, split)
    return _read_parquet_records(path, split)


def _read_json_records(path: Path, split: str | None) -> list[Mapping[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise InputDataError(f"could not read prepared JSON dataset {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise InputDataError(f"invalid prepared JSON dataset {path}: {exc}") from exc
    selected_top_level_split = split is not None and isinstance(raw, Mapping)
    if selected_top_level_split:
        if split not in raw:
            raise InputDataError(f"prepared JSON dataset has no split {split!r}")
        raw = raw[split]
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise InputDataError("prepared JSON dataset must contain an array of records")
    records = _record_mappings(raw, where=f"prepared JSON dataset {path}")
    return records if selected_top_level_split else _filter_split(records, split)


def _read_jsonl_records(path: Path, split: str | None) -> list[Mapping[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InputDataError(f"could not read prepared JSONL dataset {path}: {exc}") from exc
    records: list[Mapping[str, Any]] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputDataError(
                f"invalid JSON on line {line_number} of prepared dataset {path}: {exc}"
            ) from exc
        if not isinstance(value, Mapping):
            raise InputDataError(f"line {line_number} of prepared dataset {path} must be an object")
        records.append(value)
    return _filter_split(records, split)


def _read_parquet_records(path: Path, split: str | None) -> list[Mapping[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise InputDataError("Parquet input requires the optional 'pyarrow' dependency") from exc
    try:
        records = parquet.read_table(path).to_pylist()
    except Exception as exc:
        raise InputDataError(f"could not read prepared Parquet dataset {path}: {exc}") from exc
    return _filter_split(_record_mappings(records, where=f"prepared Parquet dataset {path}"), split)


def _record_mappings(values: Sequence[object], *, where: str) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    for index, value in enumerate(values):
        if not isinstance(value, Mapping):
            raise InputDataError(f"{where} record {index} must be an object")
        records.append(value)
    return records


def _filter_split(records: list[Mapping[str, Any]], split: str | None) -> list[Mapping[str, Any]]:
    if split is None:
        return records
    missing = [index for index, record in enumerate(records) if "split" not in record]
    if missing:
        raise InputDataError(
            f"prepared dataset declares split {split!r}, but records have no complete "
            f"split field (first missing record: {missing[0]})"
        )
    selected = [record for record in records if record.get("split") == split]
    if not selected:
        raise InputDataError(f"prepared dataset contains no records for split {split!r}")
    return selected


def _records_to_inputs(
    records: Sequence[Mapping[str, Any]],
    config: RunConfig,
    *,
    task_payloads: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[WorkflowInput, ...]:
    dataset = config.dataset
    payloads = task_payloads or {}
    inputs: list[WorkflowInput] = []
    for index, record in enumerate(records):
        required = {dataset.input_key, *dataset.metadata_keys}
        if dataset.id_key is not None:
            required.add(dataset.id_key)
        missing = sorted(key for key in required if key not in record)
        if missing:
            raise InputDataError(f"prepared dataset record {index} is missing fields: {missing}")
        problem = record[dataset.input_key]
        if not isinstance(problem, str) or not problem.strip():
            raise InputDataError(
                f"prepared dataset record {index} field {dataset.input_key!r} "
                "must be a non-empty string"
            )
        raw_id = index if dataset.id_key is None else record[dataset.id_key]
        if raw_id is None or (
            isinstance(raw_id, (Mapping, Sequence)) and not isinstance(raw_id, (str, bytes))
        ):
            raise InputDataError(f"prepared dataset record {index} id must be a string or scalar")
        input_id = str(raw_id)
        if not input_id.strip():
            raise InputDataError(f"prepared dataset record {index} has an empty id")
        # Explicit anti-leak boundary: labels, answers, and reference solutions
        # are discarded unless a field was deliberately whitelisted as metadata.
        metadata = {key: record[key] for key in dataset.metadata_keys}
        try:
            task_payload = payloads.get(input_id, {})
            if dataset.task_payload_path is not None and input_id not in payloads:
                raise InputDataError(
                    f"prepared dataset record {index} has no task payload for id {input_id!r}"
                )
            if dataset.task_payload_envelope == "robot_task":
                # By contract the private env_payload names the robot benchmark and
                # simulator checkout itself; source_id stays dataset provenance
                # and must not be treated as an alias for either. Both identity
                # fields are required non-empty at load time: tolerating an
                # empty value only defers the failure to episode init, where it
                # aborts the whole batch instead of one record.
                payload = dict(task_payload)
                benchmark = payload.pop("benchmark", None)
                if not isinstance(benchmark, str) or not benchmark.strip():
                    raise InputDataError(
                        f"prepared robotics record {index} needs a non-empty "
                        "'benchmark' in its env_payload"
                    )
                environment_version = payload.pop("environment_version", "")
                if not isinstance(environment_version, str) or not environment_version.strip():
                    raise InputDataError(
                        f"prepared robotics record {index} needs a non-empty "
                        "'environment_version' in its env_payload"
                    )
                task_payload = {
                    "instruction": problem,
                    "benchmark": benchmark.strip(),
                    "environment_version": environment_version,
                    "backend_metadata": payload,
                }
            inputs.append(
                WorkflowInput(
                    input_id=input_id,
                    problem=problem,
                    metadata=metadata,
                    task_payload=task_payload,
                )
            )
        except (TypeError, ValueError) as exc:
            raise InputDataError(f"invalid prepared dataset record {index}: {exc}") from exc
    return validate_inputs(inputs)


def _task_payloads(
    records: Sequence[Mapping[str, Any]],
    config: RunConfig,
) -> Mapping[str, Mapping[str, Any]]:
    """Join private envelope rows without inferring a schema from private data."""

    dataset = config.dataset
    assert dataset.id_key is not None
    payloads: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records):
        missing = [key for key in (dataset.id_key, dataset.task_payload_key) if key not in record]
        if missing:
            raise InputDataError(f"task payload record {index} is missing fields: {missing}")
        raw_id = record[dataset.id_key]
        if raw_id is None or (
            isinstance(raw_id, (Mapping, Sequence)) and not isinstance(raw_id, (str, bytes))
        ):
            raise InputDataError(f"task payload record {index} id must be a string or scalar")
        input_id = str(raw_id)
        if not input_id.strip():
            raise InputDataError(f"task payload record {index} has an empty id")
        if input_id in payloads:
            raise InputDataError(f"duplicate task payload id {input_id!r}")
        payload = _decode_task_payload(
            record[dataset.task_payload_key],
            envelope=dataset.task_payload_envelope,
            index=index,
            key=dataset.task_payload_key,
        )
        payloads[input_id] = dict(payload)
    return payloads


def _decode_task_payload(
    payload: Any,
    *,
    envelope: str,
    index: int,
    key: str,
) -> Mapping[str, Any]:
    """Decode the explicit private-row envelope at its single extension point."""

    # Guarded by DatasetConfig; defensive for direct callers. ``robot_task``
    # shares ``direct``'s JSON-object wire shape and is reshaped against the
    # public problem text in ``_records_to_inputs``.
    if envelope not in _DECODABLE_ENVELOPES:
        raise InputDataError(f"unsupported task payload envelope {envelope!r}")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise InputDataError(
                f"task payload record {index} field {key!r} contains invalid JSON: {exc}"
            ) from exc
    if not isinstance(payload, Mapping):
        raise InputDataError(
            f"task payload record {index} field {key!r} must be an object or an encoded JSON object"
        )
    return payload


def validate_inputs(inputs: Sequence[WorkflowInput]) -> tuple[WorkflowInput, ...]:
    """Validate caller-injected inputs through the same public boundary."""

    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of WorkflowInput objects")
    materialized = tuple(inputs)
    for index, item in enumerate(materialized):
        if not isinstance(item, WorkflowInput):
            raise TypeError(f"inputs[{index}] must be a WorkflowInput")
    ids = [item.input_id for item in materialized]
    if len(set(ids)) != len(ids):
        raise ValueError("WorkflowInput ids must be unique")
    return materialized
