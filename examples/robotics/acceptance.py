# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Audit diagnostic runs without replacing canonical scoring or evidence.

Commands compare, performance, planners and robomme read original plan/manifest/evidence.
Partial reports remain useful and exit nonzero. Fake backends never qualify as
real experiments; absent telemetry remains null. No command certifies formal
scope, Challenge results, statistical equivalence, or the paper reference score.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.robotics.manifests import (
    EpisodeProjection,
    RoboticsRunManifest,
    project_episode_evidence,
    robot_episode_fingerprint,
)
from alphaapollo.reasoning.robotics.sharding import EpisodePlan
from alphaapollo.workflows._robotics import merge


@dataclass
class Run:
    plan: EpisodePlan
    manifest: RoboticsRunManifest
    payloads: dict[str, dict[str, Any]]
    projections: dict[str, EpisodeProjection]
    issues: list[str]
    measurement: dict[str, Any] | None
    observed: set[str]
    sources: tuple[str, ...]

    @property
    def digest(self) -> str:
        digest = robot_episode_fingerprint(
            {
                "plan": self.plan.digest,
                "manifest": self.manifest.digest,
                "source_sha256": sorted(self.sources),
            }
        )
        assert digest is not None
        return digest

    @property
    def complete(self) -> bool:
        return not self.issues and len(self.projections) == len(self.plan.episodes)

    @property
    def real(self) -> bool:
        method = self.manifest.method
        generation = method.get("generation_backend", {})
        return (
            self.manifest.backend.get("type") not in (None, "fake")
            and self.manifest.deployment.get("type") not in (None, "fake", "none")
            and method.get("driver") in {"direct", "agent"}
            and (method.get("driver") == "direct" or generation.get("type") not in (None, "fake"))
        )

    def summary(self) -> dict[str, Any]:
        counts = Counter(item.validity for item in self.projections.values())
        return {
            "artifact_digest": self.digest,
            "plan_digest": self.plan.digest,
            "manifest_digest": self.manifest.digest,
            "method_identity": self.manifest.method_identity,
            "evaluator": dict(self.manifest.evaluator),
            "real_backend": self.real,
            "complete": self.complete,
            "expected": len(self.plan.episodes),
            "validated": len(self.projections),
            "success": sum(item.correct is True for item in self.projections.values()),
            "valid_failure": sum(item.correct is False for item in self.projections.values()),
            "validity": {
                name: counts[name]
                for name in (
                    "VALID",
                    "SYSTEM_INVALID",
                    "PROTOCOL_INVALID",
                    "EVIDENCE_INVALID",
                )
            },
            "missing": len({spec.episode_id for spec in self.plan.episodes} - self.observed),
            "unusable": len(self.observed - set(self.projections)),
            "missing_or_unusable": len(self.plan.episodes) - len(self.projections),
            "issues": self.issues,
        }


def load(root: Path) -> Run:
    owner = root if (root / "plan.json").exists() else root / "worker-0"
    plan, evaluator = merge.load(owner / "plan.json")
    stored = merge._decode((owner / "run_manifest.json").read_bytes())
    fields = {
        key: value
        for key, value in stored.items()
        if key not in {"run_manifest_schema_version", "method_identity"}
    }
    manifest = RoboticsRunManifest(**fields)
    if manifest.to_json() != stored or any(
        spec.run_manifest_digest != manifest.digest for spec in plan.episodes
    ):
        raise ValueError("RunManifest does not match the frozen plan")
    expected = {spec.episode_id: spec for spec in plan.episodes}
    paths = sorted(root.glob("episodes/*/episode.json"))
    paths += sorted(root.glob("worker-*/episodes/*/episode.json"))
    candidates: dict[str, list[tuple[dict, EpisodeProjection]]] = defaultdict(list)
    issues = []
    sources = []
    attempts: Counter[str] = Counter()
    for path in paths:
        try:
            raw = path.read_bytes()
            sources.append(hashlib.sha256(raw).hexdigest())
            payload = merge._decode(raw)
            episode = payload.get("episode")
            identifier = episode.get("episode_id") if isinstance(episode, Mapping) else None
            if not isinstance(identifier, str) or identifier not in expected:
                raise ValueError(f"unexpected episode identity {identifier!r}")
            attempts[identifier] += 1
            projection = project_episode_evidence(
                payload,
                expected_fingerprint=robot_episode_fingerprint(expected[identifier].to_dict()),
                evaluator_identity=evaluator,
            )
            if projection is None:
                raise ValueError(f"unusable evidence for {identifier}")
            candidates[identifier].append((payload, projection))
        except (OSError, TypeError, ValueError) as exc:
            issues.append(f"{path.relative_to(root)}: {exc}")
    payloads, projections = {}, {}
    for identifier in expected:
        found = candidates.get(identifier, [])
        if len(found) != 1 or attempts[identifier] != 1:
            reason = "duplicate" if attempts[identifier] > 1 else "missing or unusable"
            issues.append(f"{identifier}: {reason} evidence")
        else:
            payloads[identifier], projections[identifier] = found[0]
    index = root / "index.json"
    if index.exists():
        published = merge._decode(index.read_bytes())
        available = {path.resolve() for path in paths}
        for entry in published.get("episodes", []):
            if not isinstance(entry, Mapping):
                issues.append("published index entry must be an object")
                continue
            try:
                source = Path(entry["evidence_path"]).resolve()
                if source not in available:
                    raise ValueError("published source is missing or outside this run")
                if hashlib.sha256(source.read_bytes()).hexdigest() != entry["evidence_sha256"]:
                    raise ValueError("published evidence digest mismatch")
            except (OSError, KeyError, TypeError, ValueError) as exc:
                issues.append(str(exc))
                projection = entry.get("projection", {})
                identifier = (
                    projection.get("episode_id") if isinstance(projection, Mapping) else None
                )
                projections.pop(identifier, None)
                payloads.pop(identifier, None)
    measurement = root / "measurement.json"
    raw_measurement = measurement.read_bytes() if measurement.exists() else None
    if raw_measurement is not None:
        sources.append(hashlib.sha256(raw_measurement).hexdigest())
    return Run(
        plan,
        manifest,
        payloads,
        projections,
        issues,
        merge._decode(raw_measurement) if raw_measurement is not None else None,
        set(attempts),
        tuple(sources),
    )


def _conditions(run: Run) -> list[dict[str, Any]]:
    ignored = {
        "episode_id",
        "driver_identity",
        "run_manifest_digest",
        "requested_scope",
        "formal_scope",
    }
    return [
        {key: value for key, value in spec.to_dict().items() if key not in ignored}
        for spec in run.plan.episodes
    ]


def _model(run: Run) -> dict[str, Any]:
    record = run.manifest.to_json()
    return {key: record[key] for key in ("adapter", "deployment")}


def _report(mode: str, runs: Mapping[str, Run], reasons: Sequence[str]) -> dict[str, Any]:
    return {
        "version": 1,
        "mode": mode,
        "scope": "diagnostic",
        "accepted": not reasons,
        "reasons": list(reasons),
        "runs": {name: run.summary() for name, run in runs.items()},
        "formal_certification": False,
    }


def _equal(left: Any, right: Any, atol: float) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=0, abs_tol=atol)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_equal(left[key], right[key], atol) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _equal(a, b, atol) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _trace(payload: Mapping[str, Any]) -> dict[str, Any]:
    attempts = payload["action_attempts"]
    drivers = payload["driver_attempts"]
    return {
        "reset_context": None
        if payload["reset"] is None
        else payload["reset"].get("info", {}).get("reset_context"),
        "settling_actions": [row["action"] for row in attempts if row["phase"] == "settling"],
        "policy_actions": [row["action"] for row in attempts if row["phase"] == "policy"],
        "predicted_actions": [
            None if row["decision"] is None else row["decision"]["actions"] for row in drivers
        ],
        "model_observations": [row["request"]["observation"] for row in drivers],
        "policy_steps": payload["result"]["policy_steps"],
        "terminal_reason": payload["result"]["terminal_reason"],
        "validity": payload["result"]["validity"],
        "outcome": payload["result"]["outcome"],
    }


def compare(runs: Mapping[str, Run], *, atol: float = 0) -> dict[str, Any]:
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    reasons, rows = [], []
    if len(runs) < 2:
        reasons.append("at least two runs are required")
    reference = next(iter(runs.values()), None)
    for name, run in runs.items():
        if not run.complete:
            reasons.append(f"{name}: incomplete evidence")
        if any(item.validity != "VALID" for item in run.projections.values()):
            reasons.append(f"{name}: invalid episodes remain")
        if not run.real:
            reasons.append(f"{name}: synthetic backend; not a real comparison")
        if reference is not None and (
            _conditions(run) != _conditions(reference) or _model(run) != _model(reference)
        ):
            reasons.append(f"{name}: different conditions or model identity")
    if reference is not None:
        if not 20 <= len(reference.plan.episodes) <= 50:
            reasons.append("G1 requires a predeclared 20-50 condition diagnostic sample")
        for position, _spec in enumerate(reference.plan.episodes):
            traces = {}
            for name, run in runs.items():
                if position < len(run.plan.episodes):
                    payload = run.payloads.get(run.plan.episodes[position].episode_id)
                    traces[name] = None if payload is None else _trace(payload)
            complete = all(value is not None for value in traces.values()) and len(traces) == len(
                runs
            )
            values = list(traces.values())
            differences = (
                []
                if not complete
                else [
                    field
                    for field in values[0]
                    if any(not _equal(values[0][field], value[field], atol) for value in values[1:])
                ]
            )
            rows.append(
                {
                    "condition": _conditions(reference)[position],
                    "traces": traces,
                    "missing": not complete,
                    "differences": differences,
                }
            )
        if any(row["differences"] for row in rows):
            reasons.append("per-episode differences require explanation; no equivalence claim")
    report = _report("compare", runs, reasons)
    report.update(
        atol=atol,
        episodes=rows,
        pixel_tolerance=None,
        limitation=(
            "Artifact identities compare observations; pixel conversion and simulator "
            "parity need separate captured evidence."
        ),
    )
    return report


def performance(runs: Mapping[str, Run]) -> dict[str, Any]:
    reasons, rows, groups = [], [], defaultdict(list)
    reference = next(iter(runs.values()), None)
    orders = set()
    for name, run in runs.items():
        measurement = run.measurement
        if not run.complete or not run.real:
            reasons.append(f"{name}: incomplete or synthetic run")
        if reference is not None and (
            _conditions(run) != _conditions(reference)
            or run.manifest.method_identity != reference.manifest.method_identity
        ):
            reasons.append(f"{name}: conditions or method/model differ")
        context = None if measurement is None else measurement.get("context")
        seconds = None if measurement is None else measurement.get("wall_seconds")
        valid_clock = type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0
        workers = None if measurement is None else measurement.get("workers")
        if type(workers) is not int or workers not in (1, 2, 4, 8):
            reasons.append(f"{name}: missing/unsupported worker count")
        if not valid_clock:
            reasons.append(f"{name}: missing or invalid wall-clock measurement")
        if not isinstance(context, Mapping) or not context.get("reservation_id"):
            reasons.append(f"{name}: missing measurement context/resource reservation")
        else:
            if context.get("external_load") is not False:
                reasons.append(f"{name}: external load is present or unknown")
            if not context.get("warmup"):
                reasons.append(f"{name}: warmup policy is missing")
            order = context.get("order")
            repetition = context.get("repetition")
            if type(order) is not int or order < 1 or order in orders:
                reasons.append(f"{name}: missing/duplicate execution order")
            else:
                orders.add(order)
            if type(repetition) is not int or repetition < 1:
                reasons.append(f"{name}: missing repetition")
            else:
                groups[workers if type(workers) is int else None].append(repetition)
        counts = run.summary()
        rate = counts["validity"]["VALID"] * 3600 / seconds if valid_clock else None
        telemetry = (
            None
            if measurement is None
            else {
                key: measurement.get(key)
                for key in ("resources", "latency_seconds", "phase_seconds")
            }
        )
        required = {
            "resources": ("cpu_peak_percent", "ram_peak_bytes", "vram_peak_bytes"),
            "latency_seconds": (
                "queue",
                "inference",
                "rpc",
                "image_encoding",
                "planner",
                "simulator",
            ),
        }
        if telemetry is None or any(
            not isinstance(telemetry.get(group), Mapping)
            or any(
                type(telemetry[group].get(key)) not in (int, float)
                or not math.isfinite(telemetry[group][key])
                or telemetry[group][key] < 0
                for key in keys
            )
            for group, keys in required.items()
        ):
            reasons.append(f"{name}: required resource/latency telemetry is missing or invalid")
        if measurement is not None and (
            measurement.get("collection_complete") is not True
            or not measurement.get("timing_scope")
            or measurement.get("worker_exit_codes")
            != [0] * (workers if type(workers) is int else 0)
        ):
            reasons.append(f"{name}: timing scope or successful worker exits are unverified")
        if reference is not None and run.manifest.evaluator != reference.manifest.evaluator:
            reasons.append(f"{name}: evaluator source changed")
        rows.append(
            {
                "run": name,
                "workers": workers,
                "wall_seconds": seconds,
                "completed_valid_episodes_per_hour": rate,
                "counts": counts,
                "measurement": measurement,
            }
        )
    for workers in (1, 2, 4, 8):
        repeats = groups[workers]
        if len(set(repeats)) < 2 or len(repeats) != len(set(repeats)):
            reasons.append(f"{workers} workers: need at least two distinct repetitions")
    for row in rows:
        if row["counts"]["validity"]["VALID"] != row["counts"]["expected"]:
            reasons.append(f"{row['run']}: invalid or missing episodes prevent speedup claims")
    speedup = None
    if not reasons:
        medians = {
            workers: statistics.median(
                row["completed_valid_episodes_per_hour"]
                for row in rows
                if row["workers"] == workers
            )
            for workers in (1, 2, 4, 8)
        }
        if medians[1] > 0:
            speedup = {str(workers): rate / medians[1] for workers, rate in medians.items()}
    report = _report("performance", runs, reasons)
    report.update(
        measurements=rows,
        speedup=speedup,
        limitation=(
            "VALID throughput counts only validated completed episodes; no speedup claim "
            "without the full controlled measurement matrix."
        ),
    )
    return report


def _route(run: Run) -> str | None:
    method = run.manifest.method
    if method.get("driver") == "direct":
        return "direct"
    if method.get("driver") == "agent":
        if method.get("runtime_type") == "alphaapollo":
            return "alphaapollo"
        generation = method.get("generation_backend", {})
        if method.get("runtime_type") == "external" and generation.get("agent") == "pi":
            return "pi"
    return None


def planners(runs: Mapping[str, Run], *, grants: Sequence[str]) -> dict[str, Any]:
    reasons, configured = [], {}
    if set(runs) != {"direct", "alphaapollo", "pi"}:
        reasons.append("planner acceptance requires direct, alphaapollo and pi routes")
    if not grants or len(set(grants)) != len(grants):
        reasons.append("target grants must be explicitly frozen and unique")
    reference = next(iter(runs.values()), None)
    for name, run in runs.items():
        if _route(run) != name:
            reasons.append(f"{name}: label does not match canonical driver/runtime identity")
        if not run.complete or not run.real:
            reasons.append(f"{name}: incomplete or synthetic route")
        if any(projection.validity != "VALID" for projection in run.projections.values()):
            reasons.append(f"{name}: invalid episodes remain")
        if reference is not None and (
            _conditions(run) != _conditions(reference) or _model(run) != _model(reference)
        ):
            reasons.append(f"{name}: conditions/model differ across routes")
        if name in {"alphaapollo", "pi"}:
            tools = list(run.manifest.method.get("tools", ()))
            configured[name] = tools
            if sorted(tools) != sorted(grants):
                reasons.append(f"{name}: configured grants differ from frozen target")
        if name == "pi" and any(spec.requested_scope != "diagnostic" for spec in run.plan.episodes):
            reasons.append("pi: diagnostic-only route cannot claim formal scope")
    report = _report("planners", runs, reasons)
    report.update(
        target_grants=list(grants),
        configured_grants=configured,
        requested_tool_calls=None,
        entered_tool_calls=None,
    )
    return report


def robomme(runs: Mapping[str, Run]) -> dict[str, Any]:
    from alphaapollo.common.execution.robotics.backends.robomme import SUITES, validate

    reasons, coverage = [], {}
    if set(runs) != {"direct", "alphaapollo", "pi"}:
        reasons.append("RoboMME requires direct, alphaapollo and pi routes")
    expected = {(task, index) for tasks in SUITES.values() for task in tasks for index in range(50)}
    reference = next(iter(runs.values()), None)
    for name, run in runs.items():
        if _route(run) != name:
            reasons.append(f"{name}: label does not match canonical driver/runtime identity")
        identities = []
        for spec in run.plan.episodes:
            metadata = spec.task.backend_metadata
            task = metadata.get("task_name")
            episode = metadata.get("episode_idx")
            split = metadata.get("split")
            if split != "test" or type(episode) is not int or not isinstance(task, str):
                reasons.append(f"{name}: missing official test identity")
                continue
            try:
                validate(spec.task)
                if spec.reset_seed != metadata["episode_seed"]:
                    raise ValueError("reset_seed differs from official episode_seed")
            except (TypeError, ValueError) as exc:
                reasons.append(f"{name}: invalid official condition: {exc}")
                continue
            identities.append((task, episode))
        missing = sorted(expected - set(identities))
        unexpected = sorted(set(identities) - expected, key=repr)
        duplicate = len(identities) - len(set(identities))
        valid = sum(item.validity == "VALID" for item in run.projections.values())
        if missing or unexpected or duplicate or valid != 800 or not run.complete:
            reasons.append(f"{name}: requires exactly 800 unique VALID official test episodes")
        if not run.real:
            reasons.append(f"{name}: synthetic backend does not establish real RoboMME coverage")
        if reference is not None and (
            _conditions(run) != _conditions(reference) or _model(run) != _model(reference)
        ):
            reasons.append(f"{name}: conditions/model differ across routes")
        if name == "pi" and any(spec.requested_scope != "diagnostic" for spec in run.plan.episodes):
            reasons.append("pi: diagnostic-only route cannot claim formal scope")
        coverage[name] = {
            "expected": 800,
            "valid": valid,
            "missing": missing,
            "unexpected": unexpected,
            "duplicates": duplicate,
        }
    report = _report("robomme", runs, reasons)
    report.update(
        coverage=coverage,
        expected_condition_episodes=2400,
        protocol="robomme-official-mme-vla-test-v1",
        limitation=(
            "Coverage alone does not verify reset history, 20x8/16 actions, 1300/1301 "
            "boundary, pinned runtime/checkpoint, grants or canary isolation."
        ),
    )
    return report


def _checks(path: Path | None, mode: str, runs: Mapping[str, Run]) -> dict[str, Any]:
    """Verify producer attestations against source bytes and exact run identities."""
    required = {
        "compare": ("input_conversion", "action_replay", "protocol", "difference_review"),
        "performance": ("resource_window", "isolation"),
        "planners": ("grants", "canary", "isolation", "checkpoint"),
        "robomme": ("history", "action_protocol", "timeout_boundary", "canary", "grants", "pins"),
    }[mode]
    references = {} if path is None else merge._decode(path.read_bytes())
    expected = sorted({run.manifest.digest for run in runs.values()})
    artifacts = sorted({run.digest for run in runs.values()})
    sources, issues = {}, []
    for name in required:
        entry = references.get(name)
        if not isinstance(entry, Mapping) or set(entry) != {"path", "sha256"}:
            issues.append(f"{name}: producer check not run or no evidence reference")
            continue
        try:
            source = Path(entry["path"])
            if not source.is_absolute():
                assert path is not None
                source = path.parent / source
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("producer artifact content digest mismatch")
            check = merge._decode(raw)
            if (
                check.get("check_id") != name
                or check.get("status") != "passed"
                or check.get("kind") != "real"
                or type(check.get("exit_code")) is not int
                or check["exit_code"] != 0
                or not isinstance(check.get("command"), str)
                or not check["command"].strip()
                or not isinstance(check.get("source_identity"), str)
                or not check["source_identity"].strip()
                or not isinstance(check.get("facts"), Mapping)
                or not check["facts"]
                or check.get("artifact_digests") != artifacts
                or check.get("run_manifest_digests") != expected
                or not expected
            ):
                raise ValueError("check is not a successful real measurement bound to these runs")
            sources[name] = {
                "sha256": entry["sha256"],
                "source_identity": check["source_identity"],
                "facts": check["facts"],
            }
        except (OSError, TypeError, ValueError) as exc:
            issues.append(f"{name}: {exc}")
    return {"verified": sources, "issues": issues}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "performance", "planners", "robomme"))
    parser.add_argument("--run", action="append", default=[], metavar="LABEL=DIRECTORY")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--atol", type=float, default=0)
    parser.add_argument("--checks", type=Path)
    parser.add_argument("--grant", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        runs, failures = {}, []
        for entry in args.run:
            label, separator, location = entry.partition("=")
            if not separator or not label or label in runs:
                raise ValueError("run must have a unique LABEL=DIRECTORY")
            try:
                runs[label] = load(Path(location))
            except (OSError, TypeError, ValueError) as exc:
                failures.append(f"{label}: cannot load evidence: {exc}")
        report = (
            compare(runs, atol=args.atol)
            if args.mode == "compare"
            else performance(runs)
            if args.mode == "performance"
            else planners(runs, grants=args.grant)
            if args.mode == "planners"
            else robomme(runs)
        )
        report["reasons"].extend(failures)
        report["checks"] = _checks(args.checks, args.mode, runs)
        report["reasons"].extend(report["checks"]["issues"])
        report["accepted"] = not report["reasons"]
        report["gate_status"] = "PASSED" if report["accepted"] else "INCOMPLETE"
        merge._save(args.output, report)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
