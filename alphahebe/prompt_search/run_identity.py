# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

"""Fail-closed identity binding for resumable prompt-search state."""

from __future__ import annotations

import hashlib
import json
import marshal
from collections.abc import Mapping
from pathlib import Path
from types import CodeType
from typing import Any

from alphahebe.prompt_search.compute import ComputeBudget
from alphahebe.prompt_search.scoring import PromptExample, PromptScorer

_MANIFEST_NAME = "alphahebe_run_manifest.json"


def _canonical_bytes(value: Any) -> bytes:
    try:
        payload = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise TypeError("resumable run identity must be deterministic JSON data") from exc
    return payload.encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _type_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def component_identity_digest(value: Any) -> str | None:
    """Hash an optional non-secret component identity for backend-local manifests."""

    identity = getattr(value, "run_identity", None)
    return None if identity is None else _digest(identity)


def _portable_code(code: CodeType) -> CodeType:
    constants = tuple(
        _portable_code(item) if isinstance(item, CodeType) else item for item in code.co_consts
    )
    return code.replace(co_filename="", co_firstlineno=0, co_consts=constants)


def _callable_descriptor(value: Any) -> dict[str, Any]:
    module = getattr(value, "__module__", type(value).__module__)
    qualname = getattr(value, "__qualname__", type(value).__qualname__)
    function = getattr(value, "__func__", value)
    code = getattr(function, "__code__", None)
    closure = getattr(function, "__closure__", None)
    closure_values: list[Any] | None = None
    if closure is not None:
        closure_values = []
        for cell in closure:
            try:
                closure_values.append(cell.cell_contents)
            except ValueError:
                closure_values.append("<empty-cell>")
    return {
        "name": f"{module}.{qualname}",
        "code_sha256": (
            hashlib.sha256(marshal.dumps(_portable_code(code))).hexdigest()
            if code is not None
            else None
        ),
        "defaults_sha256": _digest(getattr(function, "__defaults__", None)),
        "closure_sha256": _digest(closure_values),
    }


def build_run_manifest(
    *,
    backend: str,
    backend_version: str,
    seed_text: str,
    trainset: list[PromptExample],
    valset: list[PromptExample],
    task_llm: Any,
    reflection_llm: Any,
    score_fn: PromptScorer,
    budget: ComputeBudget,
    batch_size: int,
    optimizer_options: Mapping[str, Any],
    run_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a non-secret identity for state that may be resumed later."""

    if not isinstance(run_identity, Mapping):
        raise TypeError("run_identity must be a mapping")
    if not run_identity:
        raise ValueError("resumable runs require a non-empty run_identity")
    return {
        "schema_version": 2,
        "backend": backend,
        "backend_version": backend_version,
        "seed_text_sha256": _digest(seed_text),
        "trainset_sha256": _digest(trainset),
        "valset_sha256": _digest(valset),
        "task_sampler": _type_name(task_llm),
        "reflection_model": _type_name(reflection_llm),
        "score_fn_sha256": _digest(_callable_descriptor(score_fn)),
        "optimizer_options_sha256": _digest(dict(optimizer_options)),
        "run_identity_sha256": _digest(dict(run_identity)),
        "batch_size": batch_size,
        "budget": {
            "task_calls": budget.task_calls,
            "reflection_calls": budget.reflection_calls,
            "verify_calls": budget.verify_calls,
            "max_tokens": budget.max_tokens,
            "wall_time_s": budget.wall_time_s,
            "seed": budget.seed,
        },
        "max_tokens": budget.max_tokens,
        "seed": budget.seed,
    }


def prepare_run_directory(
    run_dir: Path,
    *,
    backend: str,
    resume: bool,
    manifest: Mapping[str, Any],
) -> None:
    """Create a new run manifest or require an exact identity match on resume."""

    if run_dir.exists() and not run_dir.is_dir():
        raise ValueError(f"{backend} run_dir is not a directory: {run_dir}")
    existing = run_dir.is_dir() and any(run_dir.iterdir())
    manifest_path = run_dir / _MANIFEST_NAME
    if existing:
        if not resume:
            raise ValueError(
                f"{backend} run_dir is not empty and may contain resumable optimizer "
                f"artifacts: {run_dir}. Use a fresh directory or set "
                "optimizer_config.resume=true."
            )
        if not manifest_path.is_file():
            raise ValueError(
                f"{backend} resume state has no AlphaHebe run manifest; refusing "
                "unbound optimizer state"
            )
        try:
            persisted = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ValueError(f"{backend} run manifest is unreadable") from None
        if persisted != dict(manifest):
            raise ValueError(f"{backend} resume state does not match the current run identity")
        return

    if resume:
        raise ValueError(f"{backend} resume=true requires existing optimizer state")
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(dict(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "build_run_manifest",
    "component_identity_digest",
    "prepare_run_directory",
]
