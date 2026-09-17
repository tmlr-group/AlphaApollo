# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Run a Direct VLA baseline using the upstream parallel launcher unchanged.

This CLI does not run AlphaApollo Agent episodes. Upstream owns process launch,
episode sharding and merging. Managed containers reuse containers; legacy calls
retain upstream container selection. This boundary validates
the requested source revision and exact episode coverage before declaring success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Launch:
    """Validated inputs for one fresh upstream Direct evaluation."""

    checkout: Path
    revision: str
    config: Path
    expected: tuple[tuple[str, str, int], ...]
    output: Path
    python: Path
    shards: int
    eval_id: str
    no_docker: bool = False
    ordered: bool = False

    @property
    def command(self) -> list[str]:
        if self.ordered:
            return ["bash", str(self.output / ".launcher" / "ordered.sh")]
        return [
            "bash",
            str(self.checkout / "scripts/run_sharded.sh"),
            "-c",
            str(self.config),
            "-n",
            str(self.shards),
            "-e",
            self.eval_id,
            "-o",
            str(self.output),
        ]


def _identities(rows: Any) -> tuple[tuple[str, str, int], ...]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected episodes must be a nonempty JSON list")
    identities = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"benchmark", "task", "episode"}:
            raise ValueError("Each expected episode needs exactly benchmark, task, episode")
        if any(not isinstance(row[key], str) or not row[key] for key in ("benchmark", "task")):
            raise ValueError("Expected benchmark and task must be nonempty strings")
        if type(row["episode"]) is not int or row["episode"] < 0:
            raise ValueError("Expected episode must be a nonnegative integer")
        identities.append((row["benchmark"], row["task"], row["episode"]))
    if len(set(identities)) != len(identities):
        raise ValueError("Expected episodes contain duplicate identities")
    return tuple(sorted(identities))


def plan(
    *,
    checkout: str | Path,
    revision: str,
    config: str | Path,
    expected: str | Path,
    output: str | Path,
    shards: int = 1,
    python: str | Path = sys.executable,
    no_docker: bool = False,
) -> Launch:
    """Validate a launch without importing the optional harness or creating output."""
    if type(shards) is not int or shards < 1:
        raise ValueError("shards must be a positive integer")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a full lowercase Git commit SHA")
    checkout = Path(checkout).resolve()
    config = Path(config).resolve()
    output = Path(output).resolve()
    # Preserve a virtualenv Python symlink: resolving it can select the system environment.
    python = Path(os.path.abspath(python))
    for path in (config, Path(expected), python, checkout / "scripts/run_sharded.sh"):
        if not path.is_file():
            raise ValueError(f"Required file does not exist: {path}")
    actual = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual != revision:
        raise ValueError(f"Harness revision mismatch: expected {revision}, found {actual}")
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(checkout),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src",
            "scripts",
            "pyproject.toml",
        ],
        text=True,
    ).strip()
    if dirty:
        raise ValueError("Harness source, scripts, or pyproject.toml has local changes")
    if output.exists():
        raise ValueError(f"Output directory must be new: {output}")
    import yaml

    configured = yaml.safe_load(config.read_text(encoding="utf-8"))
    entries = configured.get("benchmarks", []) if isinstance(configured, dict) else []
    official = [
        entry
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("benchmark")
        == "alphaapollo.common.execution.robotics.backends.robocasa.benchmark:Benchmark"
    ]
    ordered = bool(official)
    if ordered and shards != 1:
        raise ValueError(
            "RoboCasa OpenPI requires ordered task streams; use --shards 1 here "
            "or alphaapollo.workflows._robotics.parallel for Direct/Agent task-level parallelism"
        )
    if any(
        entry.get("mode", "sync") != "sync" or entry.get("max_steps") is not None
        for entry in official
    ):
        raise ValueError("RoboCasa OpenPI requires sync mode and the official registry horizon")
    identities = _identities(json.loads(Path(expected).read_text(encoding="utf-8")))
    return Launch(
        checkout,
        revision,
        config,
        identities,
        output,
        python,
        shards,
        str(uuid.uuid4()),
        no_docker,
        ordered,
    )


def _score(result: dict[str, Any], successes: list[bool], aggregation: str | None) -> None:
    if not successes:
        return
    scores = {
        "mean": round(sum(successes) / len(successes), 4),
        "sum": sum(successes),
        "min": min(successes),
        "max": max(successes),
    }
    expected = {f"{aggregation}_success": scores[aggregation]} if aggregation in scores else {}
    for key, value in {"mean_success": scores["mean"], "num_success": scores["sum"]}.items():
        if key in result:
            expected[key] = value
    if any(
        type(result.get(key)) not in (int, float) or result[key] != value
        for key, value in expected.items()
    ):
        raise ValueError("Merged success score disagrees with recorded episode outcomes")


def verify(launch: Launch) -> dict[str, Any]:
    """Compare native recording and merged output with every expected episode identity."""
    database = launch.output / f"recording-{launch.eval_id}.sqlite"
    if not database.is_file():
        raise ValueError("Harness did not produce its recording database")
    observed: list[tuple[str, str, int]] = []
    summaries = []
    benchmarks: set[str] = set()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        metadata = connection.execute(
            "SELECT eval_id, safe_name, metadata FROM eval_metadata"
        ).fetchall()
        if not metadata:
            raise ValueError("Harness recorded no benchmark metadata")
        known_ids = {row[0] for row in metadata}
        all_ids = {
            row[0] for row in connection.execute("SELECT DISTINCT eval_id FROM episode_results")
        }
        if not all_ids <= known_ids:
            raise ValueError("Recording contains episodes without benchmark metadata")
        for eval_id, safe_name, raw in metadata:
            if not isinstance(safe_name, str) or not re.fullmatch(r"[\w.-]+", safe_name):
                raise ValueError("Recording contains an invalid benchmark filename")
            if eval_id != f"{launch.eval_id}-{safe_name}":
                raise ValueError("Recording contains a foreign evaluation identity")
            recorded = json.loads(raw)
            benchmark = recorded["benchmark"]
            aggregation = recorded.get("metric_keys", {}).get("success")
            if not isinstance(benchmark, str) or benchmark in benchmarks:
                raise ValueError("Recording contains invalid or duplicate benchmark metadata")
            benchmarks.add(benchmark)
            rows = connection.execute(
                "SELECT task_name, episode_id, status, failure_reason, metrics "
                "FROM episode_results "
                "WHERE eval_id = ?",
                (eval_id,),
            ).fetchall()
            identities = [(benchmark, task, episode) for task, episode, _, _, _ in rows]
            if any(status not in {"success", "fail"} or reason for _, _, status, reason, _ in rows):
                raise ValueError(f"Harness recorded execution errors for {benchmark}")
            outcomes = {}
            for task, episode, status, _, raw_metrics in rows:
                success = status == "success"
                metrics = json.loads(raw_metrics)
                if not isinstance(metrics, dict) or metrics.get("success") is not success:
                    raise ValueError("Recording success metric disagrees with episode status")
                outcomes[(task, episode)] = success
            observed.extend(identities)
            aggregate_path = launch.output / f"{safe_name}_aggregate.json"
            if not aggregate_path.is_file():
                raise ValueError(f"Missing merged aggregate for {benchmark}; upstream merge failed")
            aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
            if not isinstance(aggregate, dict):
                raise ValueError(f"Merged aggregate must be an object for {benchmark}")
            if (
                type(aggregate.get("num_episodes_total")) is not int
                or type(aggregate.get("num_errors")) is not int
                or aggregate.get("eval_id") != eval_id
                or aggregate.get("benchmark") != benchmark
                or aggregate.get("num_episodes_total") != len(rows)
                or aggregate.get("num_errors") != 0
            ):
                raise ValueError(f"Merged aggregate disagrees with recording for {benchmark}")
            merged = []
            tasks = aggregate.get("tasks")
            if not isinstance(tasks, list):
                raise ValueError(f"Merged tasks must be a list for {benchmark}")
            for task in tasks:
                if (
                    not isinstance(task, dict)
                    or not isinstance(task.get("task"), str)
                    or not isinstance(task.get("episodes"), list)
                ):
                    raise ValueError(f"Merged task has invalid shape for {benchmark}")
                for episode in task["episodes"]:
                    if not isinstance(episode, dict) or type(episode.get("episode_id")) is not int:
                        raise ValueError(f"Merged episode has invalid identity for {benchmark}")
                    if episode.get("failure_reason"):
                        raise ValueError(f"Merged aggregate contains an error for {benchmark}")
                    identity = (task["task"], episode["episode_id"])
                    metrics = episode.get("metrics")
                    if identity in outcomes and (
                        not isinstance(metrics, dict)
                        or metrics.get("success") is not outcomes[identity]
                    ):
                        raise ValueError("Merged episode success disagrees with recording")
                    merged.append((benchmark, *identity))
                _score(
                    task, [outcomes[key] for key in outcomes if key[0] == task["task"]], aggregation
                )
            _score(aggregate, list(outcomes.values()), aggregation)
            if Counter(merged) != Counter(identities):
                raise ValueError(
                    f"Merged episode identities disagree with recording for {benchmark}"
                )
            summaries.append({"benchmark": benchmark, "episodes": len(rows)})
    if benchmarks != {identity[0] for identity in launch.expected}:
        raise ValueError("Benchmark coverage differs from expected episodes")
    if Counter(observed) != Counter(launch.expected):
        missing = sorted((Counter(launch.expected) - Counter(observed)).elements())
        extra = sorted((Counter(observed) - Counter(launch.expected)).elements())
        raise ValueError(f"Episode coverage mismatch: missing={missing}, unexpected={extra}")
    return {"episodes": len(observed), "benchmarks": summaries}


def run(launch: Launch) -> dict[str, Any]:
    """Run the native launcher and fail on missing, duplicate, or errored episodes."""
    if not Path("/proc/self/stat").is_file():
        raise RuntimeError("native harness execution requires Linux /proc process sessions")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            (
                str(launch.checkout / "src"),
                str(Path(__file__).resolve().parents[3]),
                environment.get("PYTHONPATH"),
            ),
        )
    )
    # Fail before creating output if the chosen interpreter lacks the optional dependencies.
    subprocess.run(
        [str(launch.python), "-c", "from vla_eval.cli.main import main"],
        cwd=launch.checkout,
        env=environment,
        check=True,
    )
    launch.output.mkdir(parents=True, exist_ok=False)
    launcher = launch.output / ".launcher"
    launcher.mkdir()
    executable = launcher / "vla-eval"
    # The upstream shell resolves this command on PATH. Bind it explicitly to the
    # caller's interpreter and pinned source, rather than an unrelated installation.
    executable.write_text(
        "#!/bin/sh\n"
        + ('if [ "$1" = run ]; then set -- "$@" --no-docker; fi\n' if launch.no_docker else "")
        + "exec "
        + shlex.quote(str(launch.python))
        + ' -m vla_eval.cli.main "$@"\n',
        encoding="utf-8",
    )
    executable.chmod(0o700)
    if launch.ordered:
        # Even one upstream shard shuffles episodes; invoke the unsharded CLI.
        arguments = [
            "-c",
            str(launch.config),
            "--eval-id",
            launch.eval_id,
            "--output-dir",
            str(launch.output),
        ]
        script = launcher / "ordered.sh"
        script.write_text(
            "#!/bin/bash\nset -euo pipefail\n"
            + shlex.join([str(executable), "run", *arguments])
            + "\n"
            + shlex.join([str(executable), "merge", *arguments])
            + "\n",
            encoding="utf-8",
        )

    environment["PATH"] = str(launcher) + os.pathsep + environment.get("PATH", "")
    manifest = {
        "kind": "upstream_direct",
        "status": "running",
        "revision": launch.revision,
        "eval_id": launch.eval_id,
        "shards": launch.shards,
        "no_docker": launch.no_docker,
        "scheduling": "task_stream" if launch.ordered else "episode_shards",
        "config_sha256": hashlib.sha256(launch.config.read_bytes()).hexdigest(),
        "expected": [
            dict(zip(("benchmark", "task", "episode"), row, strict=True)) for row in launch.expected
        ],
    }
    path = launch.output / "alphaapollo-launch.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        with subprocess.Popen(
            launch.command,
            cwd=launch.checkout,
            env=environment,
            start_new_session=True,
        ) as process:
            try:
                code = process.wait()
            except BaseException:
                _stop(process)
                raise
        if code:
            raise subprocess.CalledProcessError(code, launch.command)
        manifest.update(verify(launch), status="complete")
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc) or type(exc).__name__)
        raise
    finally:
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _groups(session: int) -> set[int]:
    """Read Linux session ownership without requiring procps in simulator images."""
    groups = set()
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            # comm may itself contain spaces and parentheses; fields after its
            # final ')' begin with state, ppid, pgrp and session.
            fields = path.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if int(fields[3]) == session and fields[0] != "Z":
            groups.add(int(fields[2]))
    return groups


def _stop(process: subprocess.Popen) -> None:
    """Drain every owned process group even when the launcher shell exits first."""
    previous = (
        {
            number: signal.signal(number, signal.SIG_IGN)
            for number in (signal.SIGTERM, signal.SIGINT)
        }
        if threading.current_thread() is threading.main_thread()
        else {}
    )
    try:
        groups = _groups(process.pid)
        for group in groups:
            try:
                os.killpg(group, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 2
        while groups and time.monotonic() < deadline:
            time.sleep(0.05)
            groups = _groups(process.pid)
        for group in groups:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
        # Do not reap the session leader until all groups have been signalled:
        # its PID remains reserved even if the shell's EXIT trap finishes early.
        process.wait(timeout=5)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def managed(
    launch: Launch,
    *,
    expected: str | Path,
    env: str,
    root: str | Path,
    engine: str = "podman",
    gpu: str | None = None,
    runtime: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run upstream shards inside the canonical receipt-bound simulator image."""
    from alphaapollo.common.execution.robotics import containers as container

    directory = container.root(root)
    if launch.revision != container.REVISION:
        raise ValueError("Managed Direct requires the container's pinned harness revision")
    if runtime is not None and gpu is None:
        raise ValueError("--runtime requires an explicit --gpu")
    expected = Path(expected).resolve()
    for path in (launch.config, expected):
        if not any(path.is_relative_to(directory / folder) for folder in ("data", "verify")):
            raise ValueError(
                "Managed config and expected must be under --root/data or --root/verify"
            )
    if (
        not launch.output.is_relative_to(directory / "outputs")
        or launch.output == directory / "outputs"
    ):
        raise ValueError("Managed output must be a new directory under --root/outputs")
    arguments = argparse.Namespace(
        command="exec",
        env=env,
        root=str(directory),
        engine=engine,
        gpu=gpu,
        runtime=runtime,
        port=None,
        artifacts=None,
        remainder=[
            "python",
            "-m",
            "alphaapollo.workflows._robotics.harness",
            "--checkout",
            "/workspace",
            "--revision",
            launch.revision,
            "--config",
            str(launch.config),
            "--expected",
            str(expected),
            "--output-dir",
            str(launch.output),
            "--shards",
            str(launch.shards),
            "--no-docker",
        ],
    )
    if dry_run:
        command, _, _ = container.plan(arguments)
        return {"kind": "upstream_direct", "command": command}
    # The lifecycle owner validates the receipt and immutable image before launch,
    # and removes its named container on success, failure and cancellation.
    code = container.run(arguments)
    if code:
        raise subprocess.CalledProcessError(code, arguments.remainder)
    path = launch.output / "alphaapollo-launch.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("no_docker") is not True:
        raise ValueError("Managed Direct did not produce a completed native launch")
    return manifest


def _interrupt(signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt(f"Signal {signum}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run an upstream Direct VLA baseline in parallel (not AlphaApollo Agent).",
    )
    parser.add_argument(
        "--checkout",
        default=str(Path(__file__).resolve().parents[3] / "third_party/vla-evaluation-harness"),
    )
    parser.add_argument("--revision", default="5cf77e86884d3efa2a398c55343338dd6701c748")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--expected", required=True, help="JSON list of benchmark/task/episode rows"
    )
    parser.add_argument("--output-dir", dest="output", required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--python", help="Python with harness dependencies (unmanaged only)")
    parser.add_argument("--no-docker", action="store_true", help="Run upstream in this interpreter")
    parser.add_argument("--env", choices=("libero", "liberopro", "calvin", "robocasa", "robomme"))
    parser.add_argument("--root", help="Existing containers container root")
    parser.add_argument("--engine", choices=("podman", "docker"))
    parser.add_argument("--gpu", help="One physical GPU index; omitted means CPU")
    parser.add_argument("--runtime", help="Explicit OCI runtime for the selected GPU")
    parser.add_argument("--dry-run", action="store_true")
    args = vars(parser.parse_args(argv))
    dry_run = args.pop("dry_run")
    deployment = {key: args.pop(key) for key in ("env", "root", "engine", "gpu", "runtime")}
    if deployment["env"] is None and any(value is not None for value in deployment.values()):
        parser.error("--root, --engine, --gpu and --runtime require --env")
    if deployment["env"] is not None and deployment["root"] is None:
        parser.error("--env requires --root")
    if deployment["env"] is not None and args["python"] is not None:
        parser.error("--python is unmanaged only; the managed image selects its interpreter")
    args["python"] = args["python"] or sys.executable
    deployment["engine"] = deployment["engine"] or "podman"
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        launch = plan(**args)
        if deployment["env"] is not None:
            result = managed(launch, expected=args["expected"], dry_run=dry_run, **deployment)
        else:
            result = (
                {"kind": "upstream_direct", "command": launch.command} if dry_run else run(launch)
            )
    except (OSError, ValueError, KeyError, sqlite3.Error, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Direct harness evaluation failed: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Direct harness evaluation interrupted\n")
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
