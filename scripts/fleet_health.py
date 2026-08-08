#!/usr/bin/env python3
"""Probe every L2 router and raw replica in a generation fleet JSON.

    python scripts/fleet_health.py --fleet config/examples/generation_fleet_a100_2.json

Each endpoint is asked for ``/v1/models`` and must report the model id the
registry claims it serves. A replica that answers but serves a *different*
model is a FAIL, not an OK: routing by capability is only meaningful if the
endpoint behind a name actually hosts that model.

Exit code 0 only when every probe passes, so this is usable as a start-up gate.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Probe:
    model: str
    role: str
    endpoint: str


@dataclass(frozen=True)
class Result:
    probe: Probe
    ok: bool
    detail: str


def load_probes(path: str | Path) -> list[Probe]:
    """Read a fleet registry JSON into one probe per endpoint.

    Deliberately reads the raw JSON rather than going through
    :class:`~alphaapollo.common.generation.ModelRegistry`: this script is a
    deployment gate and must be able to report on a file the loader would
    reject.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    probes: list[Probe] = []
    for model in payload["models"]:
        probes.append(Probe(model["name"], "l2", model["endpoint"]))
        probes.extend(
            Probe(model["name"], f"replica-{index}", endpoint)
            for index, endpoint in enumerate(model.get("replicas", []), start=1)
        )
    return probes


def models_url(endpoint: str) -> str:
    return f"{endpoint.rstrip('/')}/models"


def probe_endpoint(probe: Probe, *, timeout: float = 5.0) -> Result:
    try:
        request = urllib.request.Request(models_url(probe.endpoint))
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
        model_ids = sorted(row.get("id") for row in payload.get("data", []) if row.get("id"))
        if probe.model in model_ids:
            return Result(probe, True, f"model={probe.model}")
        return Result(probe, False, f"expected={probe.model}; got={model_ids}")
    except (OSError, ValueError, urllib.error.HTTPError) as exc:
        return Result(probe, False, f"{type(exc).__name__}: {exc}")


def check_fleet(path: str | Path, *, timeout: float = 5.0) -> list[Result]:
    probes = load_probes(path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(probes))) as pool:
        futures = [pool.submit(probe_endpoint, probe, timeout=timeout) for probe in probes]
        return [future.result() for future in futures]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fleet",
        default="config/examples/generation_fleet_a100_2.json",
        help="path to fleet JSON",
    )
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    results = check_fleet(args.fleet, timeout=args.timeout)
    print(f"{'model':<22} {'role':<11} {'status':<6} endpoint")
    for result in results:
        status = "OK" if result.ok else "FAIL"
        print(
            f"{result.probe.model:<22} {result.probe.role:<11} "
            f"{status:<6} {result.probe.endpoint} ({result.detail})"
        )
    return 0 if results and all(result.ok for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
