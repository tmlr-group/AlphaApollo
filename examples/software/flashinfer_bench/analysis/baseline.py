"""Replay pinned upstream baseline source through the existing FlashInfer queue."""

import argparse
import ast
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation_queue"))
from queue_state import atomic, digest  # noqa: E402


def read(path):
    return json.loads(Path(path).read_text())


def prepare(spec):
    jobs = []
    for item in spec["solutions"]:
        raw = Path(item["solution_file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["solution_sha256"]:
            raise ValueError("Upstream solution file differs from the pinned digest")
        solution = json.loads(raw)
        if len(solution["sources"]) != 1 or solution["spec"]["entry_point"] != "main.py::run":
            raise ValueError("Expected one self-contained baseline source with run entry point")
        source = solution["sources"][0]["content"]
        ast.parse(source)
        template = read(item["queue_request"])["payload"]
        task = template["task_id"]
        if solution["definition"] != task:
            raise ValueError("Baseline definition differs from queued task")
        if template.get("timing_protocol") != spec["timing_protocol"]:
            raise ValueError("Candidate and baseline timing protocols differ")
        job = {
            **template,
            "answer": source,
            "wall_time_sec": 0,
            "request_id": f"{spec['run_id']}/baseline/{task}",
        }
        jobs.append(
            (
                job,
                {
                    "task": task,
                    "key": digest(job),
                    "upstream_solution": solution["name"],
                    "solution_sha256": item["solution_sha256"],
                    "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                },
            )
        )
    if not jobs or len({j[0]["task_id"] for j in jobs}) != len(jobs):
        raise ValueError("Provide one baseline per distinct task")
    return jobs


def enqueue(spec, output, inbox):
    # Reuse durable prepared jobs after interruption, but never silently change their identity.
    jobs = prepare(spec)
    manifest = {
        "dataset_revision": spec["dataset_revision"],
        "timing": spec["timing_protocol"],
        "jobs": [item for _, item in jobs],
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Existing baseline manifest differs; use a new output directory")
    for job, item in jobs:
        for folder in (output, inbox):
            path = folder / (item["key"] + ".json")
            if path.exists() and read(path) != job:
                raise ValueError("Conflicting immutable baseline job")
    # Store all evidence before making any request visible to the worker.
    for job, item in jobs:
        atomic(output / (item["key"] + ".json"), job)
    atomic(output / "manifest.json", manifest)
    for job, item in jobs:
        path = inbox / (item["key"] + ".json")
        if not path.exists():
            atomic(path, job)
    return manifest


def collect(manifest, outbox):
    results = {}
    for job in manifest["jobs"]:
        path = outbox / (job["key"] + ".json")
        results[job["task"]] = read(path) if path.exists() else {"status": "pending"}
    return {
        "manifest": manifest,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "baselines": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    create = sub.add_parser("enqueue")
    create.add_argument("spec", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument("inbox", type=Path)
    report = sub.add_parser("collect")
    report.add_argument("manifest", type=Path)
    report.add_argument("outbox", type=Path)
    report.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "enqueue":
        enqueue(read(args.spec), args.output, args.inbox)
    else:
        atomic(args.output, collect(read(args.manifest), args.outbox))


if __name__ == "__main__":
    main()
