# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Validate persisted robotics evidence against a frozen parent plan.

Run with python -m alphaapollo.workflows._robotics.merge --help. The output
is a private diagnostic evidence index, not a score report or formal result:
it contains source file locations and canonical private EpisodeProjection
values. Original evidence is left intact; no timing, coverage, or metrics are
invented. An incomplete or inconsistent run produces no index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics import RobotAction, RobotTask
from alphaapollo.reasoning.robotics.controller import EpisodeSpec
from alphaapollo.reasoning.robotics.manifests import robot_episode_fingerprint
from alphaapollo.reasoning.robotics.sharding import EpisodePlan, merge


def run(*, plan: Path, evidence: Sequence[Path], output: Path) -> dict[str, Any]:
    """Validate all inputs, then atomically create a new diagnostic index."""

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    frozen, evaluator = load(plan)

    payloads = []
    sources = []
    for path in evidence:
        raw = path.read_bytes()
        payloads.append(_decode(raw))
        # Validate and hash the same read bytes, even if the source later changes.
        sources.append((path, hashlib.sha256(raw).hexdigest()))
    projections = merge(
        frozen,
        payloads,
        parent_digest=frozen.digest,
        evaluator_identity=evaluator,
    )
    locations = {
        payload["episode"]["episode_id"]: source
        for payload, source in zip(payloads, sources, strict=True)
    }
    index = {
        "version": 1,
        "scope": "diagnostic",
        "complete": True,
        "parent_digest": frozen.digest,
        "evaluator_identity": evaluator,
        "episodes": [
            {
                "evidence_path": str(locations[projection.episode_id][0].resolve()),
                "evidence_sha256": locations[projection.episode_id][1],
                "projection": asdict(projection),
            }
            for projection in projections
        ],
    }
    _save(output, index)
    return index


def load(path: Path) -> tuple[EpisodePlan, str]:
    """Read and verify the canonical frozen plan for merge and acceptance."""

    parent = _decode(path.read_bytes())
    if set(parent) != {"version", "digest", "evaluator_identity", "episodes"}:
        raise ValueError("plan must contain version, digest, evaluator_identity and episodes")
    if type(parent["version"]) is not int or parent["version"] != 1:
        raise ValueError("unsupported episode plan version")
    if not isinstance(parent["episodes"], list):
        raise ValueError("plan episodes must be a list")
    specs: list[EpisodeSpec] = []
    for item in parent["episodes"]:
        if not isinstance(item, dict):
            raise ValueError("each plan episode must be an object")
        fields = dict(item)
        try:
            fields["task"] = RobotTask(**fields["task"])
            fields["settling_action"] = RobotAction(**fields["settling_action"])
            spec = EpisodeSpec(**fields)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid episode specification: {exc}") from exc
        if robot_episode_fingerprint(spec.to_dict()) != robot_episode_fingerprint(item):
            raise ValueError("plan episode is not in canonical EpisodeSpec form")
        specs.append(spec)
    frozen = EpisodePlan(tuple(specs))

    if parent["digest"] != frozen.digest:
        raise ValueError("parent plan digest does not match the frozen episode plan")
    evaluator = parent["evaluator_identity"]
    if not isinstance(evaluator, str) or not evaluator.strip():
        raise ValueError("evaluator_identity must be a non-empty string")
    return frozen, evaluator


def _decode(raw: bytes) -> dict[str, Any]:
    value = json.loads(raw, object_pairs_hook=_object, parse_constant=_constant)
    if not isinstance(value, dict):
        raise ValueError("JSON document must be an object")
    json.dumps(value, allow_nan=False)  # Also reject finite JSON numbers overflowing to infinity.
    return value


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Linking is an atomic publish which refuses a concurrent creator.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Frozen parent episode plan")
    parser.add_argument(
        "--evidence", type=Path, nargs="+", required=True, help="Episode JSON files"
    )
    parser.add_argument("--output", type=Path, required=True, help="New private diagnostic index")
    args = parser.parse_args(argv)
    try:
        run(plan=args.plan, evidence=args.evidence, output=args.output)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
