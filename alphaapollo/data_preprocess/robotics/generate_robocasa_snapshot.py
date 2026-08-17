"""Deterministic RoboCasa365 task-suite snapshot generator.

Runs inside an environment with the robocasa runtime installed (see
docs/environments/robocasa.md for the source-install procedure); it is
deliberately NOT imported by ``prepare_robocasa``, which only reads the
committed snapshot.

Protocol: for every registered kitchen task the generator builds the scene
once with a task-stable seed derived from the generator seed (42, matching
the ENPIRE matched-evaluation protocol) and records the sampled
``(layout_id, style_id)`` pair plus the task's own language instruction
(``ep_meta["lang"]`` embeds the sampled object name, so the instruction is
recorded from the built scene rather than synthesized).

Usage:
    python -m alphaapollo.data_preprocess.generate_robocasa_snapshot \
        [--seed 42] [--limit N] [--output <jsonl>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

GENERATOR_SEED = 42
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "snapshots" / "robocasa365_tasks.jsonl"


def _task_seed(generator_seed: int, task_name: str) -> int:
    digest = hashlib.sha256(f"{generator_seed}\x00{task_name}".encode()).hexdigest()
    return int(digest[:8], 16) % 2**31


def _canonical_row(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def generate_rows(*, seed: int = GENERATOR_SEED, limit: int | None = None) -> list[dict[str, Any]]:
    """Build every registered kitchen task once and collect its scene triplet."""

    from robocasa.environments import ALL_KITCHEN_ENVIRONMENTS

    task_names = sorted(ALL_KITCHEN_ENVIRONMENTS)
    if limit is not None:
        task_names = task_names[:limit]
    rows: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    for index, task_name in enumerate(task_names, start=1):
        scene_seed = _task_seed(seed, task_name)
        print(f"[{index}/{len(task_names)}] {task_name} (scene_seed={scene_seed})", flush=True)
        try:
            rows.append(_build_row(task_name, scene_seed))
        except Exception as exc:  # noqa: BLE001 — one broken scene must not void the suite
            failures.append((task_name, f"{type(exc).__name__}: {exc}"))
            print(f"  FAILED: {failures[-1][1][:160]}", file=sys.stderr, flush=True)
    if failures:
        print(f"{len(failures)} task(s) failed:", file=sys.stderr)
        for task_name, reason in failures:
            print(f"  {task_name}: {reason[:200]}", file=sys.stderr)
    if not rows:
        raise RuntimeError("every task failed to build; see stderr")
    return rows


def _build_row(task_name: str, scene_seed: int) -> dict[str, Any]:
    from robocasa.utils.env_utils import create_env

    # Phase one: sample the scene pair from a plain seeded build.
    sampler = create_env(env_name=task_name, seed=scene_seed, render_onscreen=False)
    try:
        sampler.reset()
        layout_id, style_id = int(sampler.layout_id), int(sampler.style_id)
    finally:
        sampler.close()

    # Phase two: the backend's exact factory call. The instruction is read
    # from THIS build only — it is the one the backend will reproduce.
    env = create_env(
        env_name=task_name,
        layout_and_style_ids=[(layout_id, style_id)],
        seed=scene_seed,
        render_onscreen=False,
    )
    try:
        env.reset()
        ep_meta = env.get_ep_meta()
        instruction = str(ep_meta.get("lang", "")).strip()
        if not instruction:
            raise ValueError(f"{task_name} produced an empty language instruction")
        return {
            "id": f"{task_name}-000",
            "task_name": task_name,
            "layout_id": int(env.layout_id),
            "style_id": int(env.style_id),
            "scene_seed": scene_seed,
            "instruction": instruction,
            "horizon": int(getattr(env, "horizon", 0)),
        }
    finally:
        env.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=GENERATOR_SEED)
    parser.add_argument("--limit", type=int, default=None, help="smoke: first N tasks only")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    rows = generate_rows(seed=args.seed, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(f"{_canonical_row(row)}\n" for row in rows), encoding="utf-8")
    print(f"wrote {len(rows)} tasks to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
