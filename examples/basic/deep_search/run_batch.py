"""Run a resumable batch of text-only GAIA questions over MCP."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

from examples.basic.react_mcp._server_process import supervised_command
from examples.basic.react_mcp.run import Config, runtime_fingerprint

BLOCKED_URL_PATTERNS = [
    "*huggingface.co/*gaia*",
    "*hf.co/*gaia*",
    "*github.com/*gaia*",
    "*githubusercontent.com/*gaia*",
    "*openresearcher-eval-logs*",
]


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_tasks(path: Path, limit: int) -> list[dict]:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    tasks = []
    ids = set()
    for row in rows:
        if row.get("file_path") or row.get("file_name"):
            continue
        identifier = row.get("task_id")
        question = row.get("task_question", row.get("Question"))
        if not isinstance(identifier, str) or not identifier.strip() or identifier in ids:
            raise ValueError("missing or duplicate GAIA task_id")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("missing GAIA question")
        ids.add(identifier)
        tasks.append({"task_id": identifier, "question": question})
    if len(tasks) < limit:
        raise ValueError(f"need {limit} text-only tasks, found {len(tasks)}")
    return tasks[:limit]


def _check_cancellation(cancellation: threading.Event | None) -> None:
    if cancellation is not None and cancellation.is_set():
        raise concurrent.futures.CancelledError("batch cancelled")


def _read_attempt_result(path: Path) -> dict | None:
    """An interrupted attempt may leave an incomplete final result file."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if (
        isinstance(result, dict)
        and isinstance(result.get("status"), str)
        and isinstance(result.get("answer", ""), str)
    ):
        return result
    return None


def _wait_for_attempt(
    process,
    timeout_s: float,
    cancellation: threading.Event | None,
    *,
    lifetime_fd: int | None = None,
) -> None:
    """Keep the deadline and cancellation live while owning group cleanup."""
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            _check_cancellation(cancellation)
            remaining = max(0.0, deadline - time.monotonic())
            if lifetime_fd is not None:
                readable, _, _ = select.select([lifetime_fd], [], [], min(0.1, remaining))
                if readable and os.read(lifetime_fd, 1) == b"":
                    _check_cancellation(cancellation)
                    return
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(process.args, timeout_s)
                continue
            try:
                process.wait(timeout=min(0.1, remaining))
                return
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(process.args, timeout_s) from None
    finally:
        if lifetime_fd is not None:
            # No wait/poll has reaped the supervisor: its PID still reserves the
            # known group even when only the supervisor was killed externally.
            try:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # A zombie-only group can report EPERM. Confirm completion
                    # without reaping, including a cancellation/deadline race.
                    readable, _, _ = select.select([lifetime_fd], [], [], 0)
                    if not readable or os.read(lifetime_fd, 1) != b"":
                        raise
            finally:
                process.wait()
        elif process.poll() is None:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            process.wait()


def run_task(task, index, args, *, cancellation: threading.Event | None = None):
    """Run bounded attempts; cancellation preserves files and raises CancelledError."""
    _check_cancellation(cancellation)
    root = args.output_dir / f"task-{index:03d}"
    root.mkdir(exist_ok=True)
    for attempt in range(1, args.attempts + 1):
        _check_cancellation(cancellation)
        directory = root / f"attempt-{attempt}"
        result_path = directory / "result.json"
        if result_path.exists():
            result = _read_attempt_result(result_path)
            if result is None:
                continue
        elif directory.exists():
            continue
        else:
            question = task["question"] + (
                "\n\nSolve this task using research when needed. Keep the explanation concise. "
                "End with a separate line: FINAL ANSWER: "
                "<the precise answer in the requested format>. "
                "Do not include sources or explanation on that final line. "
                "Do not look for benchmark answers, evaluation datasets or other agents' logs. "
                "Use original source material and independent reasoning. "
                "If unresolved, write FINAL ANSWER: UNKNOWN rather than fabricate an answer."
            )
            command = [
                sys.executable,
                "-m",
                "examples.basic.react_mcp.run",
                "--config",
                str(args.config.resolve()),
                "--question",
                question,
                "--output-dir",
                str(directory),
            ]
            with (root / f"attempt-{attempt}.log").open("w") as log:
                try:
                    _check_cancellation(cancellation)
                    read_fd = write_fd = None
                    try:
                        if os.name == "posix":
                            read_fd, write_fd = os.pipe()
                        inherited = {} if write_fd is None else {"pass_fds": (write_fd,)}
                        with subprocess.Popen(
                            supervised_command(command, lifetime_fd=write_fd),
                            stdout=log,
                            stderr=log,
                            start_new_session=True,
                            **inherited,
                        ) as process:
                            if write_fd is not None:
                                os.close(write_fd)
                                write_fd = None
                            _wait_for_attempt(
                                process, args.timeout, cancellation, lifetime_fd=read_fd
                            )
                    finally:
                        for descriptor in (read_fd, write_fd):
                            if descriptor is not None:
                                os.close(descriptor)
                except subprocess.TimeoutExpired:
                    directory.mkdir(exist_ok=True)
                    completed = _read_attempt_result(result_path)
                    if completed is None or completed.get("status") != "completed":
                        if result_path.exists():
                            result_path.replace(directory / "result.before-timeout.json")
                        save(result_path, {"status": "timeout"})
            result = _read_attempt_result(result_path) or {"status": "process_error"}
        text = result.get("answer", "")
        answer = text.rsplit("FINAL ANSWER:", 1)[-1].strip() if "FINAL ANSWER:" in text else ""
        if result.get("status") == "completed" and answer and answer.upper() != "UNKNOWN":
            return {
                **task,
                "status": "completed",
                "answer": answer,
                "attempt": attempt,
                "result_path": str(result_path),
            }
    return {**task, "status": "unresolved", "answer": "", "result_path": str(root)}


def main(*, cancellation: threading.Event | None = None):
    cancellation = threading.Event() if cancellation is None else cancellation
    _check_cancellation(cancellation)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("examples/basic/react_mcp/web.yaml"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    if min(args.limit, args.workers, args.attempts, args.timeout) < 1:
        parser.error("limits must be positive")
    load_dotenv(args.env_file, override=True)
    os.environ["ALPHAAPOLLO_WEB_BLOCKED_URL_PATTERNS"] = json.dumps(BLOCKED_URL_PATTERNS)
    tasks = select_tasks(args.input_path, args.limit)
    config = Config.model_validate(yaml.safe_load(args.config.read_text()))
    manifest = {
        "version": 2,
        "tasks": tasks,
        "config": config.model_dump(mode="json"),
        "model": os.environ.get("ALPHAAPOLLO_MODEL"),
        "runtime_fingerprint": runtime_fingerprint(config),
        "blocked_url_patterns": BLOCKED_URL_PATTERNS,
        "source_sha256": hashlib.sha256(args.input_path.read_bytes()).hexdigest(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "batch.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("batch inputs changed; use a new output directory")
    save(path, manifest)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        try:
            for index, task in enumerate(tasks, 1):
                _check_cancellation(cancellation)
                future = pool.submit(run_task, task, index, args, cancellation=cancellation)
                futures[future] = index
            for future in concurrent.futures.as_completed(futures):
                _check_cancellation(cancellation)
                index = futures[future]
                results[index] = future.result()
                ordered = [results[i] for i in sorted(results)]
                save(args.output_dir / "answers.json", ordered)
                print(f"{index}: {results[index]['status']}", flush=True)
        except BaseException:
            cancellation.set()
            # Also cancels submissions interrupted before registration above.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    completed = sum(row["status"] == "completed" for row in results.values())
    save(
        args.output_dir / "summary.json",
        {"completed": completed, "total": len(tasks), "graded": False},
    )
    return 0 if completed == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
