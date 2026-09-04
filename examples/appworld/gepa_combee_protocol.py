"""Generate the frozen Issue #423 AppWorld GEPA/ComBEE protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

PAIR_ORDERS = (
    ("gepa", "combee"),
    ("combee", "gepa"),
    ("gepa", "combee"),
    ("combee", "gepa"),
)
TASK_MODEL = "gpt-5.6-luna"
REFLECTION_MODEL = "gpt-5.6-terra"
APPWORLD_VERSION = "0.1.3.post1"
PROPOSALS = 20
MINIBATCH_SIZE = 40
GEPA_REFLECTION_CALLS = 20
COMBEE_REFLECTION_CALLS = 140

SEED_PROMPT = """You are an autonomous AppWorld assistant operating a stateful Python REPL.
Return exactly one small executable Python action per turn, with thoughts only as comments.
Use only the provided `apis` object and its API documentation; never use app-specific Python
packages or operating-system/file-system/process functions. Inspect documentation before calling
an unfamiliar API, obey its argument and response schemas, paginate when needed, and reuse REPL
variables across turns. Personal details and credentials are available through the supervisor app.
Complete irreversible changes only after checking the required data. When finished, call
`apis.supervisor.complete_task()`, or pass the requested short answer with
`apis.supervisor.complete_task(answer=...)`. Work autonomously and do not ask for confirmation."""


@dataclass(frozen=True, slots=True)
class Arm:
    sequence_index: int
    seed: int
    method: str
    config: Path
    arm_root: Path


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    completed = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=repository_root(),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise RuntimeError("cannot resolve the repository commit")
    return completed.stdout.strip()


def _fresh_directory(path: Path) -> Path:
    output = path.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"protocol root must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def planned_arms(root: Path) -> list[Arm]:
    arms: list[Arm] = []
    sequence = 0
    for seed, order in enumerate(PAIR_ORDERS):
        for method in order:
            sequence += 1
            arms.append(
                Arm(
                    sequence_index=sequence,
                    seed=seed,
                    method=method,
                    config=root / "configs" / f"seed-{seed}" / f"{method}.yaml",
                    arm_root=root / "runs" / f"seed-{seed}" / method,
                )
            )
    return arms


def _recipe(
    arm: Arm,
    *,
    data_dir: Path,
    appworld_root: Path,
    python_executable: Path,
) -> dict[str, Any]:
    reflection_calls = COMBEE_REFLECTION_CALLS if arm.method == "combee" else GEPA_REFLECTION_CALLS
    optimizer: dict[str, Any] = {
        "reflection_strategy": "combee" if arm.method == "combee" else "standard",
        "objective": (
            "Improve the AppWorld agent system prompt so it autonomously completes more "
            "tasks under the official strict state-based evaluator."
        ),
        "background": (
            "The agent uses a stateful Python REPL and the documented AppWorld APIs. Preserve "
            "safe API exploration, exact schemas, pagination, and explicit task completion."
        ),
        "reflection_minibatch_size": MINIBATCH_SIZE,
        "candidate_selection_strategy": "pareto",
        "cache_evaluation": False,
        "evaluation": {"parallel": False, "max_workers": 1},
        "run_dir": str(arm.arm_root / "gepa"),
        "resume": False,
    }
    if arm.method == "combee":
        optimizer["combee"] = {
            "duplication_factor": 2,
            "batch_reflection": True,
            "require_concurrent_transport": True,
            "retry": {
                "cache_completed_calls": True,
                "restore_rng_on_failure": True,
            },
            "batch_controller": {"mode": "fixed", "fixed_size": MINIBATCH_SIZE},
        }
    backend_options = {
        "timeout_s": 1200,
        "max_retries": 1,
        "max_concurrency": 1,
        "reasoning_effort": "medium",
    }
    return {
        "version": 2,
        "mutable_role": "solver",
        "output_directory": str(arm.arm_root / "outputs"),
        "search": {
            "dataset": {
                "path": str(data_dir / "train.jsonl"),
                "format": "jsonl",
                "input_key": "question",
                "id_key": "task_id",
                "metadata_keys": ["split"],
            },
            "evaluator": "appworld-official-v1",
        },
        "promotion": {
            "dataset": {
                "path": str(data_dir / "dev.jsonl"),
                "format": "jsonl",
                "input_key": "question",
                "id_key": "task_id",
                "metadata_keys": ["split"],
            },
            "evaluator": "appworld-official-v1",
        },
        "run": {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "issue423_appworld",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "tools": [],
                        "system_prompt": SEED_PROMPT,
                    }
                ],
                "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
                "entry_step": "solve",
                "transitions": [],
            },
            "runtimes": {
                "solver": {
                    "type": "alphaapollo",
                    "options": {
                        "backend": {"type": "codex_subscription", "options": backend_options},
                        "model": TASK_MODEL,
                        "tools": [],
                        "sampling": {
                            "temperature": 0.2,
                            "max_tokens": 32768,
                            "top_p": 0.95,
                            "seed": arm.seed,
                        },
                        "max_turns": 40,
                    },
                }
            },
            "verifiers": {},
            "environment": {
                "type": "appworld",
                "options": {
                    "root": str(appworld_root),
                    "python_executable": str(python_executable),
                    "experiment_prefix": f"issue423-s{arm.seed}-{arm.method}",
                    "max_steps": 40,
                    "execution_timeout_s": 100,
                    "startup_timeout_s": 60,
                    "safety_checks": True,
                },
            },
            "execution": {
                "samples": 1,
                "seed": arm.seed,
                "limit": None,
                "concurrency": 1,
                "resume": False,
            },
            "scoring": None,
        },
        "alphahebe": {
            "prompt_search": {
                "optimizer": "gepa",
                "steps": PROPOSALS,
                "batch_size": MINIBATCH_SIZE,
                "seed_text": SEED_PROMPT,
                "endpoint": {
                    "model": TASK_MODEL,
                    "temperature": 0.2,
                    "request_timeout_s": 1200,
                },
                "reflection_endpoint": {
                    "backend": {
                        "type": "codex_subscription",
                        "options": {
                            "timeout_s": 1200,
                            "max_retries": 0,
                            "max_concurrency": 6 if arm.method == "combee" else 1,
                            "reasoning_effort": "medium",
                        },
                    },
                    "model": REFLECTION_MODEL,
                    "temperature": 0.7,
                },
                "budget": {
                    "task_calls": 4000,
                    "reflection_calls": reflection_calls,
                    "verify_calls": 4000,
                    "max_tokens": 32768,
                    "wall_time_s": 604800,
                    "seed": arm.seed,
                },
                "data": {
                    "train": str(data_dir / "train.jsonl"),
                    "val": str(data_dir / "train.jsonl"),
                },
                "optimizer_config": optimizer,
            }
        },
    }


def _validate_data(data_dir: Path) -> dict[str, Any]:
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("appworld_version") != APPWORLD_VERSION:
        raise ValueError(f"data manifest must use AppWorld {APPWORLD_VERSION}")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or splits.get("train", {}).get("count") != 90:
        raise ValueError("data manifest must contain the official 90-task train split")
    for split in ("train", "dev", "test_normal"):
        path = data_dir / f"{split}.jsonl"
        if not path.is_file() or sha256_file(path) != splits.get(split, {}).get("file_sha256"):
            raise ValueError(f"prepared {split} split does not match its manifest")
        problems: list[str] = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            problem = row.get("question") if isinstance(row, dict) else None
            if not isinstance(problem, str) or not problem.strip():
                raise ValueError(
                    f"prepared {split} split has an invalid public problem on line {line_number}"
                )
            problems.append(problem)
        if len(problems) != len(set(problems)):
            raise ValueError(f"prepared {split} split contains duplicate public problems")
    return manifest


def generate(
    root: Path,
    *,
    data_dir: Path,
    appworld_root: Path,
    python_executable: Path,
) -> Path:
    """Write eight frozen configs and their ordered execution manifest."""

    data_dir = data_dir.expanduser().resolve()
    appworld_root = appworld_root.expanduser().resolve()
    # Keep a virtualenv's Python symlink intact; resolving it selects the base
    # interpreter and drops the isolated AppWorld dependencies.
    python_executable = python_executable.expanduser().absolute()
    data_manifest = _validate_data(data_dir)
    if not appworld_root.is_dir():
        raise ValueError(f"AppWorld root does not exist: {appworld_root}")
    if not python_executable.is_file():
        raise ValueError(f"AppWorld Python does not exist: {python_executable}")
    output = _fresh_directory(root)
    arms = planned_arms(output)
    for arm in arms:
        arm.config.parent.mkdir(parents=True, exist_ok=True)
        arm.config.write_text(
            yaml.safe_dump(
                _recipe(
                    arm,
                    data_dir=data_dir,
                    appworld_root=appworld_root,
                    python_executable=python_executable,
                ),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
    sequence = output / "run-sequence.tsv"
    with sequence.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(Arm.__dataclass_fields__)
        for arm in arms:
            writer.writerow(asdict(arm).values())
    protocol = {
        "schema_version": 1,
        "issue": 423,
        "appworld_version": APPWORLD_VERSION,
        "code_commit": _git_commit(),
        "models": {
            "task": TASK_MODEL,
            "reflection": REFLECTION_MODEL,
            "reasoning_effort": "medium",
            "transport": "Codex subscription",
        },
        "seeds": list(range(4)),
        "pair_orders": [list(order) for order in PAIR_ORDERS],
        "search": {
            "split": "train",
            "tasks": 90,
            "proposals": PROPOSALS,
            "batch_size": MINIBATCH_SIZE,
            "reflection_minibatch_size": MINIBATCH_SIZE,
        },
        "promotion_split": "dev",
        "final_split": "test_normal",
        "reflection_call_caps": {
            "gepa": GEPA_REFLECTION_CALLS,
            "combee": COMBEE_REFLECTION_CALLS,
        },
        "data_manifest_sha256": sha256_file(data_dir / "manifest.json"),
        "split_checksums": {
            split: data_manifest["splits"][split]["file_sha256"]
            for split in ("train", "dev", "test_normal")
        },
        "config_checksums": {
            str(arm.config.relative_to(output)): sha256_file(arm.config) for arm in arms
        },
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return sequence


def read_arms(manifest: Path) -> list[Arm]:
    with manifest.expanduser().resolve().open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    arms = [
        Arm(
            sequence_index=int(row["sequence_index"]),
            seed=int(row["seed"]),
            method=row["method"],
            config=Path(row["config"]),
            arm_root=Path(row["arm_root"]),
        )
        for row in rows
    ]
    if len(arms) != 8 or [arm.sequence_index for arm in arms] != list(range(1, 9)):
        raise ValueError("run manifest must contain the ordered eight-arm design")
    if [(arm.seed, arm.method) for arm in arms] != [
        (seed, method) for seed, order in enumerate(PAIR_ORDERS) for method in order
    ]:
        raise ValueError("run manifest does not match the frozen AB/BA order")
    return arms


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--appworld-root", type=Path, required=True)
    parser.add_argument("--python-executable", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = generate(
        args.root,
        data_dir=args.data_dir,
        appworld_root=args.appworld_root,
        python_executable=args.python_executable,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
