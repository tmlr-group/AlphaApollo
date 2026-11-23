"""Independent Direct chains; generation and scoring are separate trust boundaries."""

import argparse
import fcntl
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from direct_config import validate
from generate import extract_code
from outcome import classify
from prompts import history_entry, render

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation_queue"))
from queue_state import atomic, digest  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Conflicting persisted identity: {path.name}")
    else:
        atomic(path, value)


def launch(config, request, folder):
    if (folder / "generation-start.json").exists():
        raise RuntimeError("Interrupted generation; diagnose before explicitly retrying this round")
    argv = config["generation_argv"]
    if (
        not isinstance(argv, list)
        or "__ROUND__" not in argv
        or not all(isinstance(x, str) for x in argv)
    ):
        raise ValueError("Supply an operator-owned sandbox argv containing __ROUND__")
    atomic(folder / "generation-start.json", {"time": time.time()})
    with (folder / "generation.log").open("xb") as log:
        p = subprocess.run(
            [str(folder) if x == "__ROUND__" else x for x in argv],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    atomic(folder / "generation-exit.json", {"code": p.returncode, "time": time.time()})
    if p.returncode:
        raise RuntimeError("Generation failed; retained same-round evidence")
    return read(folder / "response.json")


def score(config, payload, folder):
    key = digest(payload)
    immutable(folder / "queue-request.json", {"id": key, "payload": payload})
    queue = Path(config["queue_directory"])
    immutable(queue / "inbox" / f"{key}.json", payload)
    out = queue / "outbox" / f"{key}.json"
    while not out.exists():
        time.sleep(3)
    answer = read(out)
    immutable(folder / "queue-response.json", answer)
    if answer.get("status") != "complete":
        raise RuntimeError("Scorer infrastructure failure; candidate retained without regeneration")
    return answer["result"]


def feedback(result):
    report = result["metadata"]["flashinfer"]
    kind, failure = classify(result)
    if kind != "scored":
        return {
            "official_valid": False,
            "search_reward": 0.0,
            "feedback": {
                "category": report["category"],
                "all_workloads_correct": False,
                "counts": report.get("counts"),
                "workload_metrics": report.get("workloads", []),
                **failure,
            },
        }
    correct = result.get("correct") is True
    reward = 0.0
    if correct:
        speeds = [w["speedup_factor"] for w in report["workloads"]]
        if not speeds or any(not math.isfinite(x) or x <= 0 for x in speeds):
            raise ValueError("Invalid scored latency ratios")
        reward = math.exp(sum(map(math.log, speeds)) / len(speeds))
    return {
        "official_valid": True,
        "search_reward": reward,
        "feedback": {
            "category": report["category"],
            "all_workloads_correct": correct,
            "counts": report.get("counts"),
            "workload_metrics": report.get("workloads", []),
            "geometric_mean_speedup": reward if correct else None,
        },
    }


def run(config, task, root, *, generate_call=launch, score_call=score):
    validate(config)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        immutable(root / "manifest.json", {"config": config, "task": task})
        history = []
        for number in range(1, config["rounds"] + 1):
            folder = root / "rounds" / f"round-{number:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            request = {
                "task_id": task["task_id"],
                "prompt": render(task, history),
                "seed": config["seed"],
            }
            immutable(folder / "input.json", request)
            immutable(folder / "config.json", config)
            if not (folder / "result.json").exists():
                response = (
                    read(folder / "response.json")
                    if (folder / "response.json").exists()
                    else generate_call(config, request, folder)
                )
                immutable(folder / "response.json", response)
                if response.get("finish_reason") not in ("stop", "length"):
                    raise RuntimeError("Incomplete model transport")
                source = extract_code(response.get("raw_output") or "")
                path = folder / "candidate.py"
                if path.exists() and path.read_text() != source:
                    raise ValueError("Candidate changed")
                path.write_text(source)
                payload = {
                    "request_id": (
                        f"{config['run_id']}/{task['task_id']}/"
                        f"seed-{config['seed']}/round-{number:02d}"
                    ),
                    "task_id": task["task_id"],
                    "answer": source,
                    "metadata": task["metadata"],
                    "wall_time_sec": response["wall_time_sec"],
                    "timing_protocol": config["timing_protocol"],
                }
                if "numerical_protocol" in config:
                    payload["numerical_protocol"] = config["numerical_protocol"]
                retry = read(folder / "retry.json") if (folder / "retry.json").exists() else {}
                if retry.get("scoring"):
                    payload["request_id"] += f"/infrastructure-retry-{retry['scoring']}"
                result = score_call(config, payload, folder)
                record = {
                    "round": number,
                    "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                    **feedback(result),
                }
                immutable(folder / "result.json", record)
            record = read(folder / "result.json")
            source = (folder / "candidate.py").read_text()
            history.append(history_entry(number, source, record))
            atomic(root / "status.json", {"completed": number, "stage": "round_completed"})
        atomic(
            root / "status.json", {"completed": config["rounds"], "stage": "finished_needs_audit"}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(read(args.config), read(args.task), args.output)
