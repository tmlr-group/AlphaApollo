# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Run diagnostic AlphaApollo workers against one full episode plan on POSIX.

Each --config supplies one independent worker. External OpenPI services may be
shared only with verified connection isolation and dynamic batching; memory,
remote simulator sharing, and formal scope
are unsupported. Independent endpoints do not prove serial RNG equivalence.
The upstream launcher only starts its Direct runner, so this small supervisor
starts the existing AlphaApollo workflow and validates its canonical evidence.
Outputs and resolved configuration snapshots are private local artifacts.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from alphaapollo.reasoning.robotics.sharding import EpisodePlan, split
from alphaapollo.workflows import robotics
from alphaapollo.workflows._robotics import merge
from alphaapollo.workflows._robotics import run as run_module
from alphaapollo.workflows.config import (
    ConfigError,
    RunConfig,
    _jsonable,
    config_digest,
    load_run_config,
    parse_run_config,
)
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.resources import probe, validate_composition_config


def _validate(config: RunConfig) -> set[tuple[str, int]]:
    if (
        config.execution.mode != "robotics_evaluation"
        or config.execution.scope != "diagnostic"
        or config.execution.resume
        or config.execution.concurrency != 1
    ):
        raise ConfigError(
            "workers require diagnostic robotics_evaluation, concurrency=1, resume=false"
        )
    if config.memory is not None:
        raise ConfigError("parallel workers do not support memory")
    assert config.driver is not None
    if config.workflow is not None and config.workflow.ensemble is not None:
        raise ConfigError("parallel workers do not support workflow ensembles")
    backend = config.environment.options.get("backend", {})
    if isinstance(backend, Mapping) and backend.get("type") == "remote":
        if backend.get("options", {}).get("version") != 2:
            raise ConfigError("parallel remote workers require explicit protocol version=2")
    if config.driver.type == "fake":
        if not isinstance(backend, Mapping) or backend.get("type") != "fake":
            raise ConfigError("fake workers require a fake backend")
        return set()
    deployment = config.deployment
    if deployment is None or deployment.type != "openpi":
        raise ConfigError("real workers require external OpenPI deployments")
    options = deployment.options
    if options.get("lifecycle") != "external":
        raise ConfigError("real workers require external OpenPI deployments")
    host, port = options.get("host", "localhost"), options.get("port", 8000)
    return _addresses(host, port)


def _addresses(host: str, port: int) -> set[tuple[str, int]]:
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    resolved = set()
    for address in addresses:
        host, port = address[4][:2]
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        resolved.add((str(ip), port))
    return resolved


def _remote(config: RunConfig) -> set[tuple[str, int]]:
    backend = config.environment.options.get("backend", {})
    if not isinstance(backend, Mapping) or backend.get("type") != "remote":
        return set()
    endpoint = backend.get("options", {}).get("endpoint", "")
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise ConfigError("remote workers require an endpoint")
    endpoint = endpoint.strip()
    if not endpoint.startswith(("http://", "https://")):
        endpoint = f"http://{endpoint}"
    parsed = urlsplit(endpoint)
    if parsed.hostname is None:
        raise ConfigError("remote worker endpoint requires a host")
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    if port == 0:
        raise ConfigError("remote worker endpoint requires a nonzero port")
    # Paths and credentials do not establish independent simulator processes.
    return _addresses(parsed.hostname, port)


def _identity(config: RunConfig) -> str:
    deployment = config.deployment
    if deployment is not None:
        deployment = replace(
            deployment,
            options={
                key: value
                for key, value in deployment.options.items()
                if key not in {"host", "port"}
            },
        )
    options = {
        key: value for key, value in config.environment.options.items() if key != "artifact_root"
    }
    backend = options.get("backend")
    if isinstance(backend, Mapping) and backend.get("type") == "remote":
        options["backend"] = {
            **backend,
            "options": {
                key: value for key, value in backend.get("options", {}).items() if key != "endpoint"
            },
        }
    environment = replace(config.environment, options=options)
    return config_digest(replace(config, deployment=deployment, environment=environment))


def _plan(config: RunConfig, inputs: Sequence) -> EpisodePlan:
    return EpisodePlan(
        robotics.build_robotics_episode_plan(
            config,
            inputs,
            driver_identity="pending-run-manifest",
        )
    )


def run(
    *, configs: Sequence[Path], output: Path, measurement: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Preflight all workers, supervise owned processes, and publish a strict index."""

    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    if measurement is not None:
        if set(measurement) != {"reservation_id", "repetition", "order", "warmup", "external_load"}:
            raise ValueError(
                "measurement context requires reservation_id, repetition, order, "
                "warmup, external_load"
            )
        for name in ("repetition", "order"):
            if type(measurement[name]) is not int or measurement[name] < 1:
                raise ValueError(f"measurement {name} must be a positive integer")
        for name in ("reservation_id", "warmup"):
            if not isinstance(measurement[name], str) or not measurement[name].strip():
                raise ValueError(f"measurement {name} must be a non-empty string")
        if (
            measurement["external_load"] is not None
            and type(measurement["external_load"]) is not bool
        ):
            raise ValueError("measurement external_load must be true, false or null")
    if os.name != "posix":
        raise RuntimeError("parallel robotics evaluation requires POSIX process groups")
    if not configs:
        raise ValueError("at least one worker config is required")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    normalized = []
    expected = None
    identity = None
    endpoints: set[tuple[str, int]] = set()
    exclusive: set[tuple[str, int]] = set()
    shared: list[tuple[RunConfig, set[tuple[str, int]]]] = []
    simulators: set[tuple[str, int]] = set()
    for path in configs:
        config = load_run_config(path)
        addresses = _validate(config)
        sharing = config.deployment is not None and config.deployment.options.get("shared") is True
        if addresses & endpoints and (not sharing or addresses & exclusive):
            raise ConfigError(
                "workers must use independent OpenPI endpoints unless all request shared=true"
            )
        endpoints.update(addresses)
        if sharing:
            shared.append((config, addresses))
        else:
            exclusive.update(addresses)
        addresses = _remote(config)
        if addresses & simulators:
            raise ConfigError("workers must use independent remote simulator endpoints")
        simulators.update(addresses)
        validate_composition_config(config)
        plan = _plan(config, load_prepared_inputs(config))
        current = _identity(config)
        if expected is not None and (plan != expected or current != identity):
            raise ConfigError("worker conditions, coverage, run_id and method must match")
        snapshot = _jsonable(config)
        for field in ("samples", "seed", "limit"):
            snapshot["execution"].pop(field, None)
        if _jsonable(parse_run_config(snapshot)) != _jsonable(config):
            raise ConfigError("worker config cannot be frozen without changing its meaning")
        expected, identity = plan, current
        normalized.append(snapshot)
    assert expected is not None
    tasks: dict[tuple[str, str], list[str]] = {}
    for spec in expected.episodes:
        tasks.setdefault((spec.suite, spec.task_uid), []).append(spec.episode_id)
    if len(configs) > len(tasks):
        raise ValueError("worker count cannot exceed the selected task count")
    assignments: list[list[str]] = [[] for _ in configs]
    for index, identifiers in enumerate(tasks.values()):
        assignments[index % len(configs)].extend(identifiers)
    groups = split(expected, assignments)

    checked: set[tuple[str, int]] = set()
    for config, addresses in shared:
        if not addresses & checked:
            probe(config)
        checked.update(addresses)

    output.mkdir(parents=True, mode=0o700)
    processes: list[subprocess.Popen] = []
    launched = time.monotonic()
    previous = {
        number: signal.signal(number, _cancel) for number in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        for index, (snapshot, group) in enumerate(zip(normalized, groups, strict=True)):
            root = output / f"worker-{index}"
            root.mkdir(mode=0o700)
            _write(root / "config.json", snapshot)
            _write(
                root / "selection.json",
                {
                    "digest": expected.digest,
                    "episodes": [spec.episode_id for spec in group],
                },
            )
            with (root / "worker.log").open("wb") as log:
                processes.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "alphaapollo.workflows._robotics.parallel",
                            "--config",
                            str((root / "config.json").resolve()),
                            "--output-dir",
                            str(root.resolve()),
                            "--worker",
                            str((root / "selection.json").resolve()),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                )
        _write(output / "processes.json", {"pids": [process.pid for process in processes]})
        while any(process.poll() is None for process in processes):
            for index, process in enumerate(processes):
                if process.poll() not in (None, 0):
                    raise RuntimeError(
                        f"worker {index} exited {process.returncode}; see worker.log"
                    )
            time.sleep(0.05)
        for index, process in enumerate(processes):
            if process.returncode != 0:
                raise RuntimeError(f"worker {index} exited {process.returncode}; see worker.log")
    finally:
        for number in previous:
            signal.signal(number, signal.SIG_IGN)
        try:
            _stop(processes)
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
            stopped = time.monotonic()
            _write(
                output / "measurement.json",
                {
                    "version": 1,
                    "workers": len(configs),
                    "started_at": started_at,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "wall_seconds": stopped - launched,
                    "timing_scope": (
                        "worker launch through cleanup; external service startup excluded"
                    ),
                    "phase_seconds": {
                        "preflight": launched - started,
                        "workers": stopped - launched,
                        "merge": None,
                    },
                    "collection_complete": False,
                    "context": None if measurement is None else dict(measurement),
                    "resources": {
                        "cpu_peak_percent": None,
                        "ram_peak_bytes": None,
                        "vram_peak_bytes": None,
                    },
                    "latency_seconds": {
                        name: None
                        for name in (
                            "queue",
                            "inference",
                            "rpc",
                            "image_encoding",
                            "planner",
                            "simulator",
                        )
                    },
                    "worker_exit_codes": [process.returncode for process in processes],
                },
            )
    merging = time.monotonic()
    try:
        return _collect(output, expected, assignments)
    finally:
        failed = sys.exc_info()[0] is not None
        pending = output / "measurement.final.json"
        try:
            record = merge._decode((output / "measurement.json").read_bytes())
            finished = time.monotonic()
            record.update(
                wall_seconds=finished - started,
                finished_at=datetime.now(timezone.utc).isoformat(),
                timing_scope=(
                    "parent preflight through strict collection; external service startup excluded"
                ),
                collection_complete=not failed,
            )
            record["phase_seconds"]["merge"] = finished - merging
            _write(pending, record)
            pending.replace(output / "measurement.json")
        except OSError as exc:
            if not failed:
                raise
            print(f"measurement finalization failed: {exc}", file=sys.stderr)
        finally:
            pending.unlink(missing_ok=True)


def _collect(
    output: Path, expected: EpisodePlan, assignments: Sequence[Sequence[str]]
) -> dict[str, Any]:
    parent = None
    evidence = []
    for index, identifiers in enumerate(assignments):
        root = output / f"worker-{index}"
        sidecar = merge._decode((root / "plan.json").read_bytes())
        if parent is not None and sidecar != parent:
            raise ValueError("worker full episode plans or evaluator identities differ")
        parent = sidecar
        episodes = sidecar.get("episodes")
        if not isinstance(episodes, list) or len(episodes) != len(expected.episodes):
            raise ValueError("worker plan differs from the preflight schedule")
        for actual, provisional in zip(episodes, expected.episodes, strict=True):
            conditions = dict(actual)
            conditions["driver_identity"] = provisional.driver_identity
            conditions["run_manifest_digest"] = provisional.run_manifest_digest
            if conditions != provisional.to_dict():
                raise ValueError("worker episode conditions changed after preflight")
        paths = sorted((root / "episodes").glob("*/episode.json"))
        ids = [
            merge._decode(path.read_bytes()).get("episode", {}).get("episode_id") for path in paths
        ]
        if (
            len(ids) != len(identifiers)
            or len(set(ids)) != len(ids)
            or set(ids) != set(identifiers)
        ):
            raise ValueError(f"worker {index} evidence does not exactly match its assignment")
        evidence.extend(paths)
    return merge.run(
        plan=output / "worker-0" / "plan.json",
        evidence=evidence,
        output=output / "index.json",
    )


def _worker(config: Path, output: Path, selection: Path) -> None:
    normalized = load_run_config(config)
    _validate(normalized)
    chosen = merge._decode(selection.read_bytes())
    inputs = load_prepared_inputs(normalized)
    if _plan(normalized, inputs).digest != chosen.get("digest"):
        raise ValueError("worker inputs changed after parent preflight")
    run_module._run_robotics_evaluation_replica(
        normalized,
        inputs=inputs,
        workdir=output,
        resume=False,
        selection=chosen["episodes"],
    )


def _write(path: Path, payload: object) -> None:
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


def _cancel(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def _stop(processes: Sequence[subprocess.Popen]) -> None:
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and any(process.poll() is None for process in processes):
        time.sleep(0.05)
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 2
    for process in processes:
        try:
            process.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"worker {process.pid} did not exit after SIGKILL") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--measurement-context", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.worker is not None:
            if len(args.config) != 1:
                raise ValueError("a worker requires exactly one config")
            _worker(args.config[0], args.output_dir, args.worker)
        else:
            context = (
                None
                if args.measurement_context is None
                else merge._decode(args.measurement_context.read_bytes())
            )
            run(configs=args.config, output=args.output_dir, measurement=context)
    except KeyboardInterrupt:
        return 130
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
