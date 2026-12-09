#!/usr/bin/env python3
"""Draw the cells of the RoboDojo representative subset: the same few layout slots for every task.

usage: make_cells.py [--design K | --design balanced | --design generalization=2,precision=3,...]
                     [--include-open] [--max-tier K] [> cells-68.csv]
       make_cells.py --self-check

A cell is (task, variant, layout group, layout id), addressed by the task's official rollout
slot in the prepared official dataset (prepare(..., eval_seed=1, official_full=True)): slot r
of a regular task is layout r; slots 0-24 of a Generalization task are its standard layouts
0-24 and slots 25-49 its random layouts 0-24. The draw uses only the official task inventory
and a fixed text seed; it never looks at a result. Every task is a stratum.

Rules, fixed before any agent result was seen:
- layout group 1, the group of the Fast tiers;
- a low slot is drawn from 20-24 and a high slot from 25-49, so a Generalization task gets one
  standard and one random scene per pair (the official 25 + 25 mix) and a regular task two layouts.
  Slots 0-19 are left out for every task: the evaluated systems were developed on layouts 0-9 of the
  five Fast tasks and confirmed on 10-19;
- the slot pairs are ordered by a keyed hash; tier k is k cells per task: tier 1 keeps one slot of
  the first pair per task (low and high alternate over the tasks of each dimension in hash order),
  tier 2 adds the other one, tiers 3 and 4 the next pair in the same way, and so on up to tier 10;
- a layout the simulator cannot start because the scene is physically unstable (UNSTABLE) is skipped
  for that task only: the task takes the next slot of the same side, so its later slots on that side
  move up by one. Stability is decided at reset, before any action, so it does not depend on the
  evaluated system. A task outside Generalization that runs out of low slots continues with the next
  unused high slots (for such a task a slot is just a layout).

Weights follow the official Agent Track average "Avg. (w/o Open)": the four scored dimensions weigh
equally, tasks weigh equally inside a dimension, and a Generalization task is the mean of its
standard and random halves. Open is reported separately and carries weight 0 here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys

from alphadiana.data_preprocess.robotics.protocols.robodojo_official import (
    DIMENSIONS,
    TASK_NAMES,
    case_spec,
)

SEED = "robodojo-representative-subset/v2/2026-12-05"
GROUP = 1
LOW_SLOTS = range(20, 25)
HIGH_SLOTS = range(25, 50)
MAX_PAIRS = len(LOW_SLOTS)
SCORED = ("generalization", "precision", "long_horizon", "memory")
# Cells per task by dimension: 24 episodes per scored dimension, 96 in all, each weighing 1/96.
BALANCED = {"generalization": 2, "precision": 3, "long_horizon": 3, "memory": 4}
# (task, slot) whose layout the simulator rejected as physically unstable at reset (group 1).
UNSTABLE = {("fill_egg_holder", 41), ("fill_egg_holder", 20)}
FIELDS = [
    "tier", "dimension", "task_index", "task", "task_uid", "variant", "group", "layout",
    "rollout_index", "runtime_task", "case_id", "native_steps", "task_weight",
]  # fmt: skip


def rank(*parts) -> str:
    return hashlib.sha256("|".join([SEED, *map(str, parts)]).encode()).hexdigest()


def dimension_of(task: str) -> str:
    return next(dim for dim, tasks in DIMENSIONS.items() if task in tasks)


def slot_pairs(task: str | None = None) -> list[tuple[int, int]]:
    """The slot pairs in tier order; for a task, without the slots that are unstable for it."""
    low = sorted(LOW_SLOTS, key=lambda slot: rank("low-slot", slot))
    high = sorted(HIGH_SLOTS, key=lambda slot: rank("high-slot", slot))
    if task is not None:
        low = [slot for slot in low if (task, slot) not in UNSTABLE]
        high = [slot for slot in high if (task, slot) not in UNSTABLE]
        if len(low) < MAX_PAIRS:
            if dimension_of(task) == "generalization":
                raise ValueError(f"{task}: no stable standard slot left in 20-24")
            low += high[MAX_PAIRS : 2 * MAX_PAIRS - len(low)]
    return list(zip(low, high, strict=False))[:MAX_PAIRS]


def task_weight(dimension: str) -> float:
    """Weight of one task in the official Agent Track average; Open carries none."""
    return 1.0 / len(SCORED) / len(DIMENSIONS[dimension]) if dimension in SCORED else 0.0


def draw() -> list[dict]:
    """All drawn cells, tiers 1-10, in task order."""
    tier1_side = {}
    for tasks in DIMENSIONS.values():
        ordered = sorted(tasks, key=lambda task: rank("tier1-side", task))
        tier1_side.update({task: ("low", "high")[i % 2] for i, task in enumerate(ordered)})
    cells = []
    for index, task in enumerate(TASK_NAMES):
        dimension = dimension_of(task)
        for pair_index, (low, high) in enumerate(slot_pairs(task), start=1):
            for side, slot in (("low", low), ("high", high)):
                case = case_spec(index, slot, GROUP)
                cells.append({
                    "tier": 2 * pair_index - (side == tier1_side[task]),
                    "dimension": dimension,
                    "task_index": index,
                    "task": task,
                    "task_uid": f"robodojo:{index}:{task}",
                    "variant": case["variant"],
                    "group": GROUP,
                    "layout": case["layout_id"],
                    "rollout_index": slot,
                    "runtime_task": case["runtime_task"],
                    "case_id": case["case_id"],
                    "native_steps": DIMENSIONS[dimension][task],
                    "task_weight": round(task_weight(dimension), 6),
                })  # fmt: skip
    return cells


def parse_design(text: str) -> int | dict[str, int]:
    """ "3" -> 3 cells per task; "balanced" -> BALANCED; "precision=3,memory=4" -> per dimension."""
    if text == "balanced":
        return dict(BALANCED)
    if text.isdigit():
        return int(text)
    return {key: int(value) for key, value in (item.split("=") for item in text.split(","))}


def select(cells: list[dict], design: int | dict[str, int], include_open: bool) -> list[dict]:
    """The cells of a design: tier <= its cells per task in the cell's dimension."""

    def cap(dimension: str) -> int:
        if dimension == "open" and not include_open:
            return 0
        if isinstance(design, int):
            return design
        return design.get(dimension, design.get("open", 0) if dimension == "open" else 0)

    return [cell for cell in cells if cell["tier"] <= cap(cell["dimension"])]


def self_check() -> None:
    cells = draw()
    pairs = slot_pairs()
    assert len(TASK_NAMES) == 42 and len(pairs) == MAX_PAIRS
    assert all(20 <= low <= 24 and 25 <= high <= 49 for low, high in pairs)
    assert len({cell["case_id"] for cell in cells}) == len(cells) == 42 * 2 * MAX_PAIRS
    for tier in range(1, 2 * MAX_PAIRS + 1):
        part = [cell for cell in cells if cell["tier"] == tier]
        assert len(part) == 42 and len({cell["task"] for cell in part}) == 42, tier
    for k in range(1, MAX_PAIRS + 1):
        variants = [
            c["variant"] for c in cells if c["tier"] <= 2 * k and c["dimension"] == "generalization"
        ]
        assert variants.count("standard") == variants.count("random") == 12 * k
    tier1 = [cell for cell in cells if cell["tier"] == 1]
    assert [c["variant"] for c in tier1 if c["dimension"] == "generalization"].count("random") == 6
    for cell in cells:
        assert (cell["task"], cell["rollout_index"]) not in UNSTABLE, cell
        assert cell["variant"] == "standard" or cell["dimension"] == "generalization", cell
        assert cell["rollout_index"] >= 20, "slots 0-19 are left out"
    scored = {cell["task"]: cell["task_weight"] for cell in cells if cell["dimension"] in SCORED}
    assert len(scored) == 34 and abs(sum(scored.values()) - 1.0) < 1e-4
    balanced = select(cells, parse_design("balanced"), include_open=False)
    by_dimension = {d: sum(c["dimension"] == d for c in balanced) for d in SCORED}
    assert by_dimension == dict.fromkeys(SCORED, 24) and len(balanced) == 96, by_dimension
    assert len(select(cells, 2, include_open=False)) == 68 and len(select(cells, 2, True)) == 84
    assert draw() == cells, "the draw is not deterministic"
    print(f"make_cells self-check passed: {len(cells)} cells; slot pairs {pairs}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--design", help="cells per task: K, balanced, or per dimension")
    parser.add_argument("--max-tier", type=int, help="all cells up to this tier (1-10)")
    parser.add_argument("--include-open", action="store_true", help="add the Open dimension")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    cells = draw()
    if args.design:
        cells = select(cells, parse_design(args.design), args.include_open)
    elif args.max_tier:
        cells = [c for c in cells if c["tier"] <= args.max_tier]
        cells = [c for c in cells if args.include_open or c["dimension"] != "open"]
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(cells)


if __name__ == "__main__":
    main()
