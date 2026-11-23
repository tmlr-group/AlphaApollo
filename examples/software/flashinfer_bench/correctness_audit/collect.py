"""Check exact warmed-probe coverage; diagnostic timings are never performance data."""

import argparse
import hashlib
import json
from pathlib import Path

PREFIX = "WARMED_POLICY_AUDIT "
IDENTITY = ("task", "method", "seed", "round", "original_sha256", "reference_sha256")


def collect(manifest):
    expected = {
        (uuid, slot, call)
        for uuid in manifest["workload_uuids"]
        for slot in range(1, 6)
        for call in (5, 104)
    }
    if not expected or len(set(manifest["workload_uuids"])) != len(manifest["workload_uuids"]):
        raise ValueError("Expected workloads must be nonempty and unique")
    seen, provenance = {}, []
    for log in manifest["logs"]:
        path = Path(log["path"])
        raw = path.read_bytes()
        provenance.append(dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest()))
        for line in raw.decode().splitlines():
            if PREFIX not in line:
                continue
            record = json.loads(line.split(PREFIX, 1)[1])
            if any(record[k] != manifest[k] for k in IDENTITY):
                raise ValueError("Probe identity mismatch")
            if record.get("timing_valid") is not False:
                raise ValueError("Diagnostic timings cannot be accepted as performance evidence")
            for name, value in manifest["numerical_protocol"].items():
                if record.get(name) != value:
                    raise ValueError("Numerical protocol mismatch")
            key = (log["workload_uuid"], record["native_trial_slot"], record["observed_call"])
            if key not in expected:
                raise ValueError("Unexpected workload, trial or observed call")
            if key in seen and seen[key] != record:
                raise ValueError("Conflicting duplicate probe")
            seen[key] = record
    failures = [list(k) for k, r in seen.items() if r["status"] != "passed"]
    missing = sorted(expected - seen.keys())
    return dict(
        status="failed" if failures else "incomplete" if missing else "passed",
        expected=len(expected),
        observed=len(seen),
        missing=missing,
        failures=failures,
        timing_valid=False,
        files=provenance,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = collect(json.loads(args.manifest.read_text()))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(report["status"])
    raise SystemExit(0 if report["status"] == "passed" else 1)
