"""Prepare reproducible AlphaApollo datasets from an official AppWorld installation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

APPWORLD_VERSION = "0.1.3.post1"
SPLITS = ("train", "dev", "test_normal")


def _public_problem(task_id: str, instruction: str) -> str:
    return f"[AppWorld task {task_id}]\n{instruction}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _worker(root: Path) -> int:
    os.environ["APPWORLD_ROOT"] = str(root)
    import appworld
    from appworld import load_task_ids, update_root
    from appworld.task import Task

    update_root(str(root))
    if appworld.__version__ != APPWORLD_VERSION:
        raise RuntimeError(f"expected AppWorld {APPWORLD_VERSION}, found {appworld.__version__}")
    payload: dict[str, Any] = {"appworld_version": appworld.__version__, "splits": {}}
    for split in SPLITS:
        rows = []
        for task_id in load_task_ids(split):
            task = Task.load(task_id=task_id, load_ground_truth=False)
            problem = _public_problem(task_id, task.instruction)
            rows.append(
                {
                    "task_id": task_id,
                    "question": problem,
                    "problem": problem,
                    "split": split,
                }
            )
        payload["splits"][split] = rows
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return 0


def prepare(*, python_executable: Path, root: Path, output: Path, seed: int) -> Path:
    """Write split JSONL files and a checksum manifest into a fresh directory."""

    python_executable = python_executable.expanduser().absolute()
    root = root.expanduser().resolve()
    output = output.expanduser().resolve()
    if not python_executable.is_file():
        raise ValueError(f"AppWorld Python does not exist: {python_executable}")
    if not root.is_dir():
        raise ValueError(f"AppWorld root does not exist: {root}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        (str(python_executable), str(Path(__file__).resolve()), "--worker", "--root", str(root)),
        text=True,
        capture_output=True,
        check=False,
        env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
    )
    if completed.returncode != 0:
        raise RuntimeError(f"AppWorld manifest worker failed:\n{completed.stderr.strip()}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("AppWorld manifest worker returned invalid JSON") from exc
    if payload.get("appworld_version") != APPWORLD_VERSION:
        raise RuntimeError("AppWorld manifest worker returned the wrong version")
    split_rows = payload.get("splits")
    if not isinstance(split_rows, dict):
        raise RuntimeError("AppWorld manifest worker returned no splits")
    train = split_rows.get("train")
    if not isinstance(train, list) or len(train) != 90:
        count = len(train) if isinstance(train, list) else "invalid"
        raise RuntimeError(f"official AppWorld train split must contain 90 tasks, found {count}")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "appworld_version": APPWORLD_VERSION,
        "seed": seed,
        "splits": {},
    }
    for split in SPLITS:
        rows = split_rows.get(split)
        if not isinstance(rows, list) or not rows:
            raise RuntimeError(f"AppWorld split {split!r} is missing or empty")
        ids = [row.get("task_id") for row in rows if isinstance(row, dict)]
        if len(ids) != len(rows) or any(not isinstance(item, str) or not item for item in ids):
            raise RuntimeError(f"AppWorld split {split!r} contains malformed task IDs")
        problems = [row.get("question") for row in rows if isinstance(row, dict)]
        if len(problems) != len(rows) or any(
            not isinstance(item, str) or not item.strip() for item in problems
        ):
            raise RuntimeError(f"AppWorld split {split!r} contains malformed public problems")
        if len(problems) != len(set(problems)):
            raise RuntimeError(f"AppWorld split {split!r} contains duplicate public problems")
        target = output / f"{split}.jsonl"
        with target.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        ordered_ids_sha256 = hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()
        manifest["splits"][split] = {
            "count": len(rows),
            "file": target.name,
            "file_sha256": _sha256(target),
            "ordered_task_ids_sha256": ordered_ids_sha256,
            "ordered_task_ids": ids,
        }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-executable", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.worker:
        if args.python_executable is None or args.output is None:
            parser.error("--python-executable and --output are required")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.worker:
        return _worker(args.root.expanduser().resolve())
    manifest = prepare(
        python_executable=args.python_executable,
        root=args.root,
        output=args.output,
        seed=args.seed,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
