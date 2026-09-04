# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic RoboCasa365 task-suite snapshot generator.

The snapshot is an AlphaApollo-derived task-suite manifest, not the official
RoboCasa demonstration datasets (LeRobot trajectory data for VLA training;
out of scope for this slice): every field is derived from the official
runtime and metadata of one pinned checkout. The scenario and the
instruction are recorded from a scene built through the official
``robocasa.utils.env_utils.create_env`` API (``ep_meta["lang"]`` embeds the
sampled object name), and the per-task horizon comes from the official
``dataset_registry`` where the task has an entry (the env constructor's
default otherwise — those tasks are named in the sidecar meta).

Protocol: for every task of the requested official task set the generator
derives one scenario-stable seed per rollout index from the generator seed
(42, matching the ENPIRE matched-evaluation protocol), samples the
``(layout_id, style_id)`` pair from a plain seeded build on the requested
scene ``split`` (``pretrain`` = the 2,500-scene leaderboard pool,
``target`` = the 10 disjoint diagnostic scenes), then replays the scene
through the backend's exact factory call — pinned ``layout_and_style_ids``,
``obj_instance_split`` from the split, no RNG overrides — and records THAT
build's instruction, validating by construction. ``--check`` re-derives
every committed row the same way and refuses on any mismatch.

Provenance (protocol, seed, task set, split, upstream pins, horizon
sourcing) lives in the ``.meta.json`` sidecar beside the snapshot,
recording the inputs this run was given and the upstream checkouts it
actually imported; the pinned checkout and the asset story are in
``UPSTREAM.md`` beside this module. The generator runs only inside an
environment with the robocasa runtime and is deliberately *not* imported by
``prepare_robocasa``, which only reads the committed snapshot.

The committed snapshot is the default output, so only a full sweep on the
default inputs may write it: ``--limit``, a non-default ``--seed``, or a
non-default task set / split / scenario count produce a different suite and
require an explicit ``--output``.

Usage:
    python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot
    python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot \
        [--seed N] [--task-set NAME] [--split pretrain|target] \
        [--scenarios-per-task N] [--limit N] --output <jsonl>
    python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot \
        --check [--snapshot <jsonl>]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.data_preprocess.robotics.prepare_robocasa import SNAPSHOT_PATH

__all__ = [
    "DEFAULT_OUTPUT",
    "DEFAULT_SCENARIOS_PER_TASK",
    "DEFAULT_SPLIT",
    "DEFAULT_TASK_SET",
    "GENERATOR_SEED",
    "KNOWN_UNBUILDABLE",
    "UNRESOLVED_PIN",
    "UPSTREAM_PACKAGES",
    "generate_rows",
]

GENERATOR_SEED = 42
DEFAULT_TASK_SET = "target50"
DEFAULT_SPLIT = "pretrain"
DEFAULT_SCENARIOS_PER_TASK = 50
# One owner for the location: the preparer's path is authoritative, so a
# regeneration can never write a stray copy one directory away from the
# committed snapshot (review finding on #256).
DEFAULT_OUTPUT = SNAPSHOT_PATH

# Registry entries that cannot construct at all: they are non-instantiable
# base classes, not tasks. Anything *else* failing to build refuses the whole
# run — a partially-truncated suite must never look like a success.
KNOWN_UNBUILDABLE = frozenset(
    {"ManipulateLowerDoor", "OpenDropDownDoor", "CloseDropDownDoor", "Kitchen"}
)
# The upstream checkouts the sidecar names. Resolved per run, never pinned in
# source: a constant here would keep claiming one checkout while the generator
# imported whatever is on sys.path (#256 review).
UPSTREAM_PACKAGES = ("robocasa", "robosuite")
UNRESOLVED_PIN = "unresolved"
# The target50 suites the preparer consumes; a row's suite tag must be one a
# downstream --suite filter can select.
_TARGET50_SUITES = ("atomic_seen", "composite_seen", "composite_unseen")


def _scenario_seed(generator_seed: int, task_name: str, scenario_index: int) -> int:
    digest = hashlib.sha256(
        f"{generator_seed}\x00{task_name}\x00{scenario_index}".encode()
    ).hexdigest()
    return int(digest[:8], 16) % 2**31


def _canonical_row(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def _package_version(module_name: str) -> str | None:
    try:
        return importlib.metadata.version(module_name)
    except Exception:  # noqa: BLE001 - either half of the pin may be absent
        pass
    try:
        return str(importlib.import_module(module_name).__version__)
    except Exception:  # noqa: BLE001 - declared versions are optional upstream
        return None


def _package_commit(module_name: str) -> str | None:
    """The full git sha of the installed package root, for a source checkout."""

    try:
        module = importlib.import_module(module_name)
        root = Path(module.__file__).resolve().parent
        completed = subprocess.run(
            # Full sha, never a short one: the preparer binds the published
            # identity to these pins, and a short sha cannot be compared
            # unambiguously (PR #434 review).
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except Exception:
        return None
    return completed.stdout.strip() or None


def _resolved_pin(module_name: str) -> str:
    """Name the checkout this run actually imported.

    RoboCasa365 and the robosuite master it requires are source installs
    (neither is on PyPI in the form the generator needs), so the declared
    version does not move between commits and the git sha of the package
    root is the identifying half. Either half may be unavailable; the
    sidecar then records ``"unresolved"`` rather than a stale guess, so a
    reader can tell "not recorded" from "recorded as this".
    """

    parts = [part for part in (_package_version(module_name), _package_commit(module_name)) if part]
    return "+".join(parts) if parts else UNRESOLVED_PIN


def _resolved_upstream_pins() -> dict[str, str]:
    """Resolve every upstream pin the sidecar records."""

    return {name: _resolved_pin(name) for name in UPSTREAM_PACKAGES}


def _registry():
    """The pinned checkout's official registries and task-set lists."""

    from robocasa.utils import dataset_registry

    return dataset_registry


def _suite_tags() -> dict[str, str]:
    """Map every target50 task to the suite the preparer filters on."""

    registry = _registry()
    tags: dict[str, str] = {}
    for suite in _TARGET50_SUITES:
        for task_name in registry.TARGET_TASKS[suite]:
            tags[str(task_name)] = suite
    return tags


def _task_set_names(task_set: str) -> list[str]:
    registry = _registry()
    registry_sets = registry.TASK_SET_REGISTRY
    if task_set not in registry_sets:
        raise ValueError(
            f"unknown task set {task_set!r}; the pinned registry defines "
            f"{sorted(str(name) for name in registry_sets)}"
        )
    names = list(registry_sets[task_set])
    return sorted(str(name) for name in names if str(name) not in KNOWN_UNBUILDABLE)


def _official_horizon(task_name: str) -> int | None:
    """The official per-task horizon, or None when the task has no entry.

    The dataset registry ships with the runtime (no dataset download), so
    it is pinned by the same commit as the scene sampling; the env
    constructor's horizon is a task-agnostic default, not metadata.
    """

    registry = _registry()
    for registry_name in ("ATOMIC_TASK_DATASETS", "COMPOSITE_TASK_DATASETS"):
        entries = getattr(registry, registry_name)
        if task_name in entries:
            return int(entries[task_name]["horizon"])
    return None


def _sample_layout_style(task_name: str, scene_split: str, scenario_seed: int) -> tuple[int, int]:
    """Sample one (layout, style) pair from the split's official pool."""

    from robocasa.utils.env_utils import create_env

    sampler = create_env(
        env_name=task_name, split=scene_split, seed=scenario_seed, render_onscreen=False
    )
    try:
        sampler.reset()
        return int(sampler.layout_id), int(sampler.style_id)
    finally:
        sampler.close()


def _replay_row(
    task_name: str,
    layout_id: int,
    style_id: int,
    scene_split: str,
    scenario_seed: int,
    scenario_index: int,
    suite: str,
) -> dict[str, Any]:
    """Rebuild one scenario through the backend's exact factory call.

    The instruction is read from *this* build only — it is the one the
    backend will reproduce. Pinning the pair also changes constructor RNG
    consumption, so only this replay can validate (see #256: the two ice
    cubes). ``split`` is deliberately omitted: the upstream split branches
    discard a pinned pair, so the object pool travels via
    ``obj_instance_split`` instead.
    """

    from robocasa.utils.env_utils import create_env

    env = create_env(
        env_name=task_name,
        layout_and_style_ids=[(layout_id, style_id)],
        obj_instance_split=scene_split,
        seed=scenario_seed,
        render_onscreen=False,
    )
    try:
        env.reset()
        ep_meta = env.get_ep_meta()
        instruction = str(ep_meta.get("lang", "")).strip()
        if not instruction:
            raise ValueError(f"{task_name} produced an empty language instruction")
        horizon = _official_horizon(task_name)
        if horizon is None:
            horizon = int(getattr(env, "horizon", 0))
        return {
            "id": f"{task_name}-{scenario_index:03d}",
            "suite": suite,
            "task_name": task_name,
            "layout_id": int(env.layout_id),
            "style_id": int(env.style_id),
            "obj_instance_split": scene_split,
            "simulator_seed": int(scenario_seed),
            "instruction": instruction,
            "horizon": horizon,
        }
    finally:
        env.close()


def _build_row(
    task_name: str,
    suite: str,
    scene_split: str,
    generator_seed: int,
    scenario_index: int,
) -> dict[str, Any]:
    scenario_seed = _scenario_seed(generator_seed, task_name, scenario_index)
    layout_id, style_id = _sample_layout_style(task_name, scene_split, scenario_seed)
    row = _replay_row(
        task_name,
        layout_id,
        style_id,
        scene_split,
        scenario_seed,
        scenario_index,
        suite,
    )
    # The pinned replay must land on the pair phase one sampled. If the
    # upstream build ever discards a pinned pair again — the split-branch
    # behavior this design exists to avoid — every later --check would keep
    # blessing a self-consistent scene that nobody sampled.
    if (int(row["layout_id"]), int(row["style_id"])) != (layout_id, style_id):
        raise ValueError(
            f"{task_name}[{scenario_index:03d}]: the pinned replay built "
            f"({row['layout_id']}, {row['style_id']}) instead of the sampled "
            f"({layout_id}, {style_id}); refusing to record a divergent scene"
        )
    return row


def generate_rows(
    *,
    task_set: str = DEFAULT_TASK_SET,
    scene_split: str = DEFAULT_SPLIT,
    scenarios_per_task: int = DEFAULT_SCENARIOS_PER_TASK,
    seed: int = GENERATOR_SEED,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Build every task of the task set once per scenario index."""
    if scenarios_per_task < 1:
        raise ValueError("scenarios_per_task must be >= 1")
    if scene_split not in {"pretrain", "target"}:
        raise ValueError(f"scene split must be 'pretrain' or 'target', got {scene_split!r}")
    suite_tags = _suite_tags()
    task_names = _task_set_names(task_set)
    if limit is not None:
        task_names = task_names[:limit]
    rows: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    for index, task_name in enumerate(task_names, start=1):
        suite = suite_tags.get(task_name, task_set)
        for scenario_index in range(scenarios_per_task):
            label = f"{task_name}[{scenario_index:03d}]"
            print(f"[{index}/{len(task_names)}] {label}", flush=True)
            try:
                rows.append(_build_row(task_name, suite, scene_split, seed, scenario_index))
            except Exception as exc:  # noqa: BLE001 — one broken scene must not void the suite
                failures.append((label, f"{type(exc).__name__}: {exc}"))
                print(f"  FAILED: {failures[-1][1][:160]}", file=sys.stderr, flush=True)
    if failures:
        # Inside target50 every task has a registry entry, so any
        # construction failure is an upstream or asset problem the operator
        # must see, not a suite property to encode in source.
        for label, reason in failures:
            print(f"FAILURE {label}: {reason[:200]}", file=sys.stderr)
        raise RuntimeError(
            f"{len(failures)} scenario(s) failed to build; refusing to write a truncated suite"
        )
    if not rows:
        raise RuntimeError("every task failed to build; see stderr")
    return rows


def _write_meta(
    meta_path: Path,
    rows: Sequence[dict[str, Any]],
    *,
    seed: int,
    task_set: str,
    scene_split: str,
    scenarios_per_task: int,
    upstream_pins: Mapping[str, str],
    env_default_tasks: Sequence[str],
) -> None:
    """Record the run's own provenance beside the snapshot it describes.

    Every protocol input comes from the caller because it describes THIS
    run. Recording the module defaults instead made the sidecar's own
    documented seed rule fail to reproduce the rows it sits beside whenever
    an input was overridden (#256 review).
    """

    meta = {
        "artifact": (
            "AlphaApollo-derived task-suite manifest for RoboCasa365 "
            "(ENPIRE matched-evaluation protocol); not the official RoboCasa "
            "demonstration datasets"
        ),
        "protocol": {
            "generator_seed": seed,
            "task_set": task_set,
            "scene_split": scene_split,
            "scenarios_per_task": scenarios_per_task,
            "scenario_seed_rule": (
                'int(sha256(f"{generator_seed}\\x00{task_name}\\x00{scenario_index}")'
                ".hexdigest()[:8], 16) % 2**31"
            ),
        },
        "upstream_pins": dict(upstream_pins),
        "procedure": (
            "sample (layout_id, style_id) from a plain seeded create_env build on "
            "the requested split, then rebuild via "
            "create_env(layout_and_style_ids=[(l, s)], obj_instance_split=split, seed) "
            "— the backend's exact factory call — and record that build's "
            "ep_meta['lang']"
        ),
        "horizon_source": (
            "official robocasa dataset_registry of the pinned checkout where the "
            "task has an entry; the env constructor default for the tasks listed "
            "in horizon_env_default"
        ),
        "horizon_env_default": sorted(env_default_tasks),
        "row_count": len(rows),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _check(snapshot: Path) -> int:
    """Re-derive every committed row; refuse on any field mismatch.

    Every row is rebuilt through the same two-phase protocol generation
    used — the sidecar's seed rule and split sampling decide the pair, the
    pinned replay decides the instruction — so a self-consistent scene that
    no sampling rule produced cannot pass. The scene split and seed are
    read from the sidecar beside the snapshot, because they decide both the
    sampled pool and the object instance split baked into every row.
    """

    if not snapshot.exists():
        # The committed snapshot is the shipped state until the full sweep
        # lands; point the operator at the regeneration command like the
        # preparer does instead of a raw traceback.
        print(
            f"snapshot not found: {snapshot}. Generate it with this module's "
            "default sweep inside the robocasa runtime (see UPSTREAM.md), or "
            "pass --snapshot for a local file.",
            file=sys.stderr,
        )
        return 1
    lines = [line for line in snapshot.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]
    if not rows:
        print(f"snapshot is empty: {snapshot}", file=sys.stderr)
        return 1
    meta_path = snapshot.with_suffix(".meta.json")
    if not meta_path.exists():
        # The sidecar names the task set and the seed rule; checking without
        # it silently downgrades provenance to replay-only.
        print(
            f"snapshot sidecar is missing beside {snapshot}; regenerate the pair together",
            file=sys.stderr,
        )
        return 1
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"sidecar is not valid JSON: {meta_path}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(meta, dict):
        print(f"sidecar must contain a JSON object: {meta_path}", file=sys.stderr)
        return 1
    protocol = meta.get("protocol", {})
    if not isinstance(protocol, dict):
        print(f"sidecar protocol block must be a JSON object: {meta_path}", file=sys.stderr)
        return 1
    scene_split = str(protocol.get("scene_split", DEFAULT_SPLIT))
    task_set_value = protocol.get("task_set")
    if not isinstance(task_set_value, str) or not task_set_value.strip():
        # _write_meta always records the task set; anything else is a
        # malformed sidecar, and skipping coverage on it would stamp a
        # dropped task as verified.
        print(
            f"sidecar protocol.task_set must be a non-empty string: {meta_path}",
            file=sys.stderr,
        )
        return 1
    task_set = task_set_value.strip()
    generator_seed = protocol.get("generator_seed")
    if isinstance(generator_seed, bool) or not isinstance(generator_seed, int):
        print(f"sidecar protocol.generator_seed must be an integer: {meta_path}", file=sys.stderr)
        return 1
    # _write_meta stamps the row count beside the rows it counted; a sidecar
    # that disagrees is edited or truncated, and dropped rows must not pass
    # as a shorter-but-verified snapshot.
    declared_rows = meta.get("row_count")
    if isinstance(declared_rows, bool) or not isinstance(declared_rows, int):
        print(f"sidecar row_count must be an integer: {meta_path}", file=sys.stderr)
        return 1
    if declared_rows != len(rows):
        print(
            f"sidecar declares {declared_rows} rows, the snapshot carries {len(rows)}",
            file=sys.stderr,
        )
        return 1
    required_keys = (
        "id",
        "task_name",
        "layout_id",
        "style_id",
        "obj_instance_split",
        "simulator_seed",
        "suite",
    )
    for row in rows:
        missing = [key for key in required_keys if key not in row]
        if missing:
            print(f"row {row.get('id', '<missing id>')!r} is missing {missing}", file=sys.stderr)
            return 1
    per_task: dict[str, int] = {}
    for row in rows:
        per_task[str(row["task_name"])] = per_task.get(str(row["task_name"]), 0) + 1
    counts = sorted(set(per_task.values()))
    if len(counts) != 1:
        print(f"scenario counts per task are not uniform: {per_task}", file=sys.stderr)
        return 1
    declared_per_task = protocol.get("scenarios_per_task")
    if declared_per_task != counts[0]:
        print(
            f"sidecar declares {declared_per_task!r} scenarios per task, rows carry {counts[0]}",
            file=sys.stderr,
        )
        return 1
    # Uniform counts alone cannot catch a whole dropped task; the sidecar
    # names the task set this snapshot claims to cover.
    expected = set(_task_set_names(task_set))
    present = set(per_task)
    if present != expected:
        print(
            f"task coverage mismatch for {task_set}: missing="
            f"{sorted(expected - present)} unexpected={sorted(present - expected)}",
            file=sys.stderr,
        )
        return 1
    # Uniform counts cannot catch replacement-by-duplication either: two
    # copies of one scenario beside the hole where another used to be still
    # counts uniform. The id is ``<task>-<scenario index>`` by construction,
    # so parse it back and demand every task carry exactly the full index
    # range (PR #434 review).
    seen_ids: set[str] = set()
    indices_per_task: dict[str, set[int]] = {}
    for row in rows:
        record_id = str(row.get("id", ""))
        task_name = str(row["task_name"])
        _, separator, suffix = record_id.rpartition("-")
        if not separator or not suffix.isdigit() or record_id != f"{task_name}-{int(suffix):03d}":
            print(
                f"row id {record_id!r} must be '<task name>-<zero-padded scenario index>' "
                f"for task {task_name!r}",
                file=sys.stderr,
            )
            return 1
        if record_id in seen_ids:
            print(f"duplicate row id {record_id!r}", file=sys.stderr)
            return 1
        seen_ids.add(record_id)
        indices_per_task.setdefault(task_name, set()).add(int(suffix))
    for task_name, indices in indices_per_task.items():
        coverage = set(range(counts[0]))
        if indices != coverage:
            print(
                f"task {task_name!r} must carry scenario indices "
                f"{sorted(coverage)}, got {sorted(indices)} "
                f"(missing={sorted(coverage - indices)}, "
                f"unexpected={sorted(indices - coverage)})",
                file=sys.stderr,
            )
            return 1
    suite_tags = _suite_tags()
    mismatches: list[str] = []
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['id']}", flush=True)
        record_id = str(row.get("id", ""))
        suffix = record_id.rpartition("-")[2]
        if row.get("obj_instance_split") != scene_split:
            print(
                f"row {record_id!r} declares split {row.get('obj_instance_split')!r}, "
                f"the snapshot is {scene_split!r}",
                file=sys.stderr,
            )
            return 1
        scenario_seed = row["simulator_seed"]
        # The seed rule is part of the snapshot's identity: a seed edited
        # together with a self-consistent scene is still an edited snapshot.
        derived = _scenario_seed(generator_seed, str(row["task_name"]), int(suffix))
        if scenario_seed != derived:
            print(
                f"row {record_id!r} seed {scenario_seed} does not follow the "
                f"sidecar's seed rule (expected {derived})",
                file=sys.stderr,
            )
            return 1
        # Derive the whole row the way generation did — seed rule, split
        # sampling, then the pinned replay — instead of replaying the pair
        # the row itself carries: a self-consistent scene that no sampling
        # rule produced must not pass as protocol-conformant (PR #434
        # review). This doubles the builds per row (sample + replay); the
        # check runs offline of any scoring path, so only wall-clock pays.
        fresh = _build_row(
            str(row["task_name"]),
            suite_tags.get(str(row["task_name"]), task_set),
            scene_split,
            generator_seed,
            int(suffix),
        )
        # Compare key sets first, then values: a smuggled null compares
        # equal to an absent key under .get().
        if set(fresh) != set(row):
            print(
                f"row {record_id!r} keys differ from a fresh build: "
                f"{sorted(set(row) - set(fresh))} extra, "
                f"{sorted(set(fresh) - set(row))} missing",
                file=sys.stderr,
            )
            return 1
        differing = sorted(key for key in fresh if fresh[key] != row[key])
        if differing:
            mismatches.append(f"{row['id']}: {differing}")
            print(f"  MISMATCH {mismatches[-1]}", file=sys.stderr, flush=True)
    if mismatches:
        print(f"{len(mismatches)}/{len(rows)} rows failed reconstruction", file=sys.stderr)
        return 1
    print(
        f"all {len(rows)} rows re-derive identically through the generation "
        "protocol (seed rule, split sampling, pinned replay)",
        file=sys.stderr,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=GENERATOR_SEED)
    parser.add_argument(
        "--task-set",
        default=DEFAULT_TASK_SET,
        help="official TASK_SET_REGISTRY name; the committed snapshot is target50",
    )
    parser.add_argument(
        "--split",
        choices=["pretrain", "target"],
        default=DEFAULT_SPLIT,
        help="scene split to sample from; pretrain is the leaderboard-matched pool",
    )
    parser.add_argument(
        "--scenarios-per-task",
        type=int,
        default=DEFAULT_SCENARIOS_PER_TASK,
        help="rollout scenarios recorded per task (the official harness default is 50)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="smoke: first N tasks only; requires --output",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"where to write the suite; defaults to the committed {DEFAULT_OUTPUT.name}, "
        "which only a full default sweep may write",
    )
    parser.add_argument(
        "--check", action="store_true", help="re-derive committed rows and refuse on mismatch"
    )
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_OUTPUT, help="snapshot to check")
    args = parser.parse_args(argv)

    if args.check:
        return _check(args.snapshot)

    non_default = (
        args.seed != GENERATOR_SEED
        or args.task_set != DEFAULT_TASK_SET
        or args.split != DEFAULT_SPLIT
        or args.scenarios_per_task != DEFAULT_SCENARIOS_PER_TASK
        or args.limit is not None
    )
    if args.output == DEFAULT_OUTPUT and non_default:
        # A smoke or variant run must not replace the vendored suite in the
        # working tree and rewrite its sidecar with truncated counts,
        # unprompted (#256 review). Only the default sweep describes that
        # file.
        parser.error(
            "a non-default seed, task set, split, scenario count, or --limit builds a "
            f"suite that is not the committed {DEFAULT_OUTPUT.name}; pass --output to "
            "write it elsewhere"
        )

    rows = generate_rows(
        task_set=args.task_set,
        scene_split=args.split,
        scenarios_per_task=args.scenarios_per_task,
        seed=args.seed,
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(f"{_canonical_row(row)}\n" for row in rows), encoding="utf-8")
    env_default = [row["task_name"] for row in rows if _official_horizon(row["task_name"]) is None]
    _write_meta(
        args.output.with_suffix(".meta.json"),
        rows,
        seed=args.seed,
        task_set=args.task_set,
        scene_split=args.split,
        scenarios_per_task=args.scenarios_per_task,
        upstream_pins=_resolved_upstream_pins(),
        env_default_tasks=env_default,
    )
    print(f"wrote {len(rows)} rows to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the module CLI
    raise SystemExit(main())
