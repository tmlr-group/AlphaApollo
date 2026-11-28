"""Independent Direct chains; generation and scoring are separate trust boundaries."""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

from flashinfer_bench.pipeline import AgentAdapter, run_chain
from flashinfer_bench.pipeline.direct_config import validate
from flashinfer_bench.pipeline.direct_generate import extract_code
from flashinfer_bench.pipeline.direct_outcome import classify
from flashinfer_bench.pipeline.direct_prompts import history_entry, render
from flashinfer_bench.pipeline.storage import atomic, digest, wait_for_answer  # noqa: E402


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
    wait_for_answer(out, config.get("queue_timeout_s"))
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


class DirectAdapter(AgentAdapter):
    resume = True

    def __init__(self, config, task, generate_call=launch, score_call=score):
        validate(config)
        self.config, self.task = config, task
        self.generate_call, self.score_call = generate_call, score_call
        self.history = []

    def start(self, root):
        pass

    def folder(self, root, number):
        return root / "rounds" / f"round-{number:02d}"

    def prepare(self, number, folder):
        request = {
            "task_id": self.task["task_id"],
            "prompt": render(self.task, self.history),
            "seed": self.config["seed"],
        }
        immutable(folder / "input.json", request)
        immutable(folder / "config.json", self.config)
        return request

    def generate(self, request, folder):
        response = (
            read(folder / "response.json")
            if (folder / "response.json").exists()
            else self.generate_call(self.config, request, folder)
        )
        immutable(folder / "response.json", response)
        if response.get("finish_reason") not in ("stop", "length"):
            raise RuntimeError("Incomplete model transport")
        return extract_code(response.get("raw_output") or ""), response

    def evaluate(self, source, folder, generation):
        payload = {
            "request_id": f"{self.config['run_id']}/{self.task['task_id']}/"
            f"seed-{self.config['seed']}/{folder.name}",
            "task_id": self.task["task_id"],
            "answer": source,
            "metadata": self.task["metadata"],
            "wall_time_sec": generation["wall_time_sec"],
            "timing_protocol": self.config["timing_protocol"],
        }
        for field in ("numerical_protocol", "evidence_encoding"):
            if field in self.config:
                payload[field] = self.config[field]
        retry = read(folder / "retry.json") if (folder / "retry.json").exists() else {}
        if retry.get("scoring"):
            payload["request_id"] += f"/infrastructure-retry-{retry['scoring']}"
        return self.score_call(self.config, payload, folder)

    def record(self, source, generation, result, folder):
        return feedback(result)

    def accept(self, number, source, record):
        self.history.append(history_entry(number, source, record))

    def finish(self, root, records):
        atomic(
            root / "status.json",
            {"completed": self.config["rounds"], "stage": "finished_needs_audit"},
        )

    def failed(self, root, records, error):
        pass  # Preserve the existing Direct status/recovery contract.


def run(config, task, root, *, generate_call=launch, score_call=score):
    return run_chain(DirectAdapter(config, task, generate_call, score_call), root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(read(args.config), read(args.task), args.output)
