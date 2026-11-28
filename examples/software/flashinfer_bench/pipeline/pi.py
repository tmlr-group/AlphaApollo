"""ALE-style experiment orchestration; Diana owns Pi and official evaluation."""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from flashinfer_bench.pipeline import AgentAdapter, immutable, run_chain
from flashinfer_bench.pipeline.failure_policy import (  # noqa: E402
    compiler_locations,
    failure_feedback,
)
from flashinfer_bench.pipeline.prompt_profile import (
    history_indices,
    render,
    validate_history_window,
)
from flashinfer_bench.pipeline.storage import atomic, digest, wait_for_answer  # noqa: E402

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text())


def candidate(work):
    path = work / "main.py"
    if not path.exists():
        return ""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("main.py must be a regular source file under 1 MiB")
    return path.read_text(encoding="utf-8")


def bridge_command(config, work, home):
    """Trusted Diana bridge and Pi see only this task's workspace and state."""
    command = [
        config.get("bubblewrap_bin", "bwrap"),
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
    ]
    for path in ["/usr", "/lib", "/lib64", "/bin", "/opt/node", "/opt/pi", "/opt/python"]:
        command += ["--ro-bind", path, path]
    command += [
        "--ro-bind",
        config["bridge_directory"],
        "/bridge",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--bind",
        str(work),
        "/work",
        "--bind",
        str(home),
        "/home/pi",
        "--bind",
        str(home / "tmp"),
        "/tmp",
        "--chdir",
        "/work",
        "--clearenv",
    ]
    for key, value in {
        "HOME": "/home/pi",
        "PATH": "/opt/node/bin:/usr/bin:/bin",
        "TMPDIR": "/tmp",
        "XDG_CACHE_HOME": "/home/pi/cache",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PI_OFFLINE": "1",
    }.items():
        command += ["--setenv", key, value]
    return command + ["/usr/bin/python3", "/bridge/bridge.py"]


def generate(config, work, folder, prompt):
    home = folder / "pi-home"
    (home / "tmp").mkdir(parents=True)
    request = {
        "harness": "pi",
        "work_dir": "/work",
        "problem": prompt,
        "config": {**config["pi"], "pi_bin": config.get("pi_bin", "/opt/pi/node_modules/.bin/pi")},
    }
    # The inner process receives only a credential-free local relay endpoint.
    if request["config"].get("api_key") not in (None, "keyless"):
        raise ValueError("Keep provider credentials outside the Pi sandbox")
    atomic(folder / "request.json", request)
    started = time.time()
    with (folder / "response.json").open("x") as output, (folder / "stderr.log").open("x") as err:
        result = subprocess.run(
            bridge_command(config, work, home),
            input=json.dumps(request),
            text=True,
            stdout=output,
            stderr=err,
            check=False,
        )
    atomic(folder / "process.json", {"exit": result.returncode, "seconds": time.time() - started})
    if result.returncode:
        raise RuntimeError("Diana Pi bridge failed; inspect retained stderr and request")
    response = read_json(folder / "response.json")
    return generation_summary(response, config["pi"]["max_turns"], time.time() - started)


def generation_summary(response, max_turns, seconds):
    """Count completed native turns, not the zero-token budget-abort sentinel."""
    native = response["response_json"]
    messages = [
        event["message"]
        for event in native["native_events"]
        if event.get("type") == "message_end"
        and event.get("message", {}).get("role") == "assistant"
    ]
    budget = native.get("turn_budget", {})
    terminal = messages[-1] if messages else {}
    usage = terminal.get("usage", {})
    budget_abort = (
        budget
        == {"max_turns": max_turns, "completed_turns": max_turns, "termination_reason": "max_turns"}
        and response.get("finish_reason") == "length"
        and terminal.get("stopReason") == "error"
        and terminal.get("errorMessage") == "This operation was aborted"
        and terminal.get("content") == []
        and all(
            usage.get(k) == 0 for k in ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
        )
    )
    if budget_abort:
        messages = messages[:-1]
    turns = [message for message in messages if message.get("stopReason") != "aborted"]
    if not turns or len(turns) > max_turns or (budget_abort and len(turns) != max_turns):
        raise RuntimeError("Native trajectory missing or exceeds configured turn budget")
    return {
        "seconds": seconds,
        "turns": len(turns),
        "finish_reason": response.get("finish_reason"),
        "budget_abort_sentinel": budget_abort,
    }


def evaluate(config, task, source, folder, generation):
    payload = {
        "request_id": f"{config['run_id']}/{task.task_id}/{folder.name}",
        "task_id": task.task_id,
        "answer": source,
        "wall_time_sec": generation["seconds"],
        "metadata": task.metadata,
    }
    for field in ("timing_protocol", "evidence_encoding", "numerical_protocol"):
        if field in config:
            payload[field] = config[field]
    key = digest(payload)
    queue = Path(config["queue_directory"])
    inbox, outbox = queue / "inbox" / f"{key}.json", queue / "outbox" / f"{key}.json"
    atomic(folder / "queue-request.json", {"id": key, "payload": payload})
    if inbox.exists():
        if read_json(inbox) != payload:
            raise RuntimeError("Conflicting queue request")
    else:
        atomic(inbox, payload)
    wait_for_answer(outbox, config.get("queue_timeout_s"))
    answer = read_json(outbox)
    atomic(folder / "queue-response.json", answer)
    if answer["status"] != "complete":
        raise RuntimeError("GPU evaluation blocked; preserved exact source and queue evidence")
    result = answer["result"]
    for name, contents in result["workspace_file_contents"].items():
        parts = Path(name).parts
        if len(parts) != 2 or parts[0] != "flashinfer" or parts[1] in (".", ".."):
            raise ValueError("Invalid official artifact path")
        (folder / parts[1]).write_text(contents)
    return result


def summarize(result, folder):
    report = result["metadata"]["flashinfer"]
    trace_path = folder / "traces.json"
    traces = read_json(trace_path) if trace_path.exists() else []
    failure = failure_feedback(report, traces)
    valid = report.get("scorable") is True
    correct = result.get("correct") is True and valid
    reward = 0.0
    if correct:
        values = [row["speedup_factor"] for row in report["workloads"]]
        if not values or any(not math.isfinite(x) or x <= 0 for x in values):
            raise RuntimeError("Invalid official timing result")
        reward = math.exp(sum(math.log(x) for x in values) / len(values))
    feedback = {
        "category": report["category"],
        "all_workloads_correct": correct if valid else None,
        "counts": report.get("counts"),
        "geometric_mean_speedup": reward if correct else None,
        "candidate_error": report.get("candidate_error"),
        "statuses": [row["status"] for row in report.get("workloads", [])],
        "workload_metrics": report.get("workloads", []),
    }
    numerical = [
        trace["evaluation"].get("correctness") or {}
        for trace in traces
        if (trace.get("evaluation") or {}).get("status") == "INCORRECT_NUMERICAL"
    ]
    if numerical:
        # Preserve measured error magnitudes without exposing workload inputs or
        # replacing the unchanged official traces with model-facing summaries.
        errors = {"workloads": len(numerical)}
        for field in ("max_absolute_error", "max_relative_error"):
            values = [
                row[field]
                for row in numerical
                if type(row.get(field)) in (int, float) and math.isfinite(row[field])
            ]
            if values:
                errors[field] = max(values)
        feedback["numerical_errors"] = errors
        resolved = report.get("resolved_eval_config", {})
        feedback["numerical_tolerance"] = {
            field: resolved[field]
            for field in ("atol", "rtol", "required_matched_ratio")
            if resolved.get(field) is not None
        }
    if failure:
        feedback.update(failure)
        candidate = folder / "candidate.py"
        if candidate.is_file():
            locations = compiler_locations(traces, candidate.read_text(encoding="utf-8"))
            if locations:
                feedback["candidate_error_locations"] = locations
        feedback["next_action"] = "Fix the reported candidate error in the next revision."
    return {
        "official_valid": valid,
        "official_score": result.get("score"),
        "search_reward": reward,
        "feedback": feedback,
    }


def seed_runs(config, root):
    """Separate output, seed and queue identities; retain the legacy single-seed path."""
    if "seeds" not in config:
        return [(config, root, "")]
    seeds = config["seeds"]
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be distinct nonnegative integers")
    runs = []
    for seed in seeds:
        child = copy.deepcopy(config)
        sampling = child["pi"]["runtime_settings"]["sampling"]
        sampling["seed"] = seed
        child["run_id"] = f"{config['run_id']}/seed-{seed}"
        path = root / f"seed-{seed}"
        path.mkdir()
        runs.append((child, path, f"seed-{seed}/"))
    return runs


def main():
    from alphaapollo.domains.software.flashinfer import load_tasks

    os.umask(0o077)
    config = read_json(sys.argv[1])
    validate_history_window(config)
    root = Path(config["output_directory"])
    root.mkdir(parents=True, exist_ok=False)
    tasks = load_tasks(config["data"])
    if len(tasks) != config["tasks"] or len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("Task inventory does not match pinned protocol")
    atomic(root / "manifest.json", {"config": config, "tasks": [t.task_id for t in tasks]})
    failures, completed = {}, []
    with concurrent.futures.ThreadPoolExecutor(max_workers=config["concurrency"]) as pool:
        jobs = {}
        for run_config, run_root, label in seed_runs(config, root):
            for task in tasks:
                jobs[
                    pool.submit(run_task, run_config, run_root, copy.deepcopy(task), stop_root=root)
                ] = label + task.task_id
        for job in concurrent.futures.as_completed(jobs):
            try:
                job.result()
                completed.append(jobs[job])
            except Exception as error:
                failures[jobs[job]] = str(error)
            atomic(root / "status.json", {"completed_tasks": completed, "failures": failures})
    if failures:
        raise SystemExit(1)


class PiAdapter(AgentAdapter):
    def __init__(self, config, task, generate_fn=generate, evaluate_fn=evaluate, *, stop_root=None):
        validate_history_window(config)
        self.stop_root = Path(stop_root) if stop_root is not None else None
        self.records = []
        self.config, self.task = config, task
        self.generate_fn, self.evaluate_fn = generate_fn, evaluate_fn
        self.previous, self.feedback, self.history = "", "", []

    def start(self, root):
        self.work = root / "workspace"
        self.work.mkdir()

    def check_stop(self, root):
        super().check_stop(root)
        if (root.parent / "STOP").exists() or (
            self.stop_root is not None and (self.stop_root / "STOP").exists()
        ):
            raise RuntimeError("Operator requested stop at a round boundary")

    def prepare(self, number, folder):
        if number > 1:
            (self.work / "main.py").write_text(self.previous)
        prompt = self.task.problem
        if number > 1:
            prompt += (
                "\n\nPrevious candidate:\n"
                + self.previous
                + "\n\nOfficial feedback:\n"
                + self.feedback
            )
            prompt += "\nRevise main.py using this feedback; leave the complete source file."
        if "prompt_profile" in self.config:
            indices = history_indices(self.config, self.records)
            prompt = render(self.config, self.task, number, [self.history[i] for i in indices])
            self.task = copy.deepcopy(self.task)
            self.task.metadata["flashinfer"]["prompt_version"] = self.config["prompt_profile"]
        if self.config.get("submission_instruction"):
            prompt += "\n" + self.config["submission_instruction"]
        if "prompt_profile" in self.config:
            self.task.metadata["flashinfer"]["prompt_sha256"] = hashlib.sha256(
                prompt.encode()
            ).hexdigest()
        immutable(
            folder / "input.json",
            {
                "prompt": prompt,
                "previous_source_sha256": hashlib.sha256(self.previous.encode()).hexdigest()
                if number > 1
                else None,
                **(
                    {"history_rounds": [i + 1 for i in indices]}
                    if "prompt_profile" in self.config
                    else {}
                ),
            },
        )
        return prompt

    def generate(self, request, folder):
        generation = self.generate_fn(self.config, self.work, folder, request)
        return candidate(self.work), generation

    def evaluate(self, source, folder, generation):
        return self.evaluate_fn(self.config, self.task, source, folder, generation)

    def record(self, source, generation, result, folder):
        return {
            "generation": generation,
            "unchanged_from_parent": bool(self.history) and source == self.previous,
            **summarize(result, folder),
        }

    def accept(self, number, source, record):
        self.records.append(record)
        self.previous, self.feedback = source, json.dumps(record["feedback"])
        self.history.append(
            f"### {number}-th attempt:\n```python\n{source}\n```\n"
            f"### Runtime Metrics:\n{self.feedback}"
        )

    def finish(self, root, records):
        best = max(records, key=lambda r: (r["search_reward"], r["official_valid"]))
        summary = {
            "task_id": self.task.task_id,
            "rounds": records,
            "selected_round": best["round"],
            "official_report_coverage": sum(r["official_valid"] for r in records),
            "stage": "finished_needs_official_audit",
        }
        atomic(root / "summary.json", summary)
        return summary


def run_task(config, root, task, generate_fn=generate, evaluate_fn=evaluate, *, stop_root=None):
    return run_chain(
        PiAdapter(config, task, generate_fn, evaluate_fn, stop_root=stop_root),
        Path(root) / task.task_id,
    )
