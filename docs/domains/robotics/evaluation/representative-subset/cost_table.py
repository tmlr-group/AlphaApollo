#!/usr/bin/env python3
"""Time and model cost of one run of each candidate design, from the measured per-task means.

For a system and a design: episodes, slot-hours (sum over the design's cells of the task's mean
process wall time, start-up included), hours on S simulator slots (slot-hours / S, perfect packing),
and credits (sum of the task's mean credits per episode; GPT systems). A task without a finished
valid episode of the system takes the mean of the system's other tasks in the same dimension and is
counted in "tasks filled in".

Credits per episode = (uncached input x 25 + cached input x 1.25 + output x 125) / 1e6 tokens, the
rate of docs/domains/robotics/results.md.

usage: cost_table.py --manifest M --episodes E1 [E2 ...] [--slots 2 4] [--include-open]
       cost_table.py --self-check
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import subset_stats as st  # noqa: E402


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def credits(row):
    i, c, o = (
        _num(row.get("input_tokens")),
        _num(row.get("cached_input_tokens")),
        _num(row.get("output_tokens")),
    )
    if i is None or o is None:
        return None
    c = c or 0.0
    return ((i - c) * 25 + c * 1.25 + o * 125) / 1e6


def task_means(rows, manifest_cells):
    """{system: {task: (mean wall s, mean credits or None, episodes)}} over finished valid
    episodes on manifest cells; trial episodes are left out, as in subset_stats."""
    acc = {}
    for r in rows:
        if r.get("state") != "finished" or r.get("validity") != "VALID" or r.get("stopped"):
            continue
        if r.get("role") == "trial" or str(r.get("batch") or "").startswith(st.TRIAL_BATCHES):
            continue
        try:
            cell = (r["task"], int(r["slot"]))
        except (KeyError, TypeError, ValueError):
            continue
        wall = _num(r.get("process_wall_s"))
        if cell not in manifest_cells or wall is None:
            continue
        acc.setdefault(r["system"], {}).setdefault(r["task"], []).append((wall, credits(r)))
    out = {}
    for system, tasks in acc.items():
        out[system] = {}
        for task, vals in tasks.items():
            cr = [c for _, c in vals if c is not None]
            out[system][task] = (
                st.fmean(w for w, _ in vals),
                st.fmean(cr) if cr else None,
                len(vals),
            )
    return out


def table(data, rows, slots=(2, 4), include_open=False):
    means = task_means(rows, data["cells"])
    out = []
    for system in sorted(means):
        for label, design in st.DESIGNS:
            cells = st._wanted(data, design, include_open)
            per_task = {}
            for task, _ in cells:
                per_task[task] = per_task.get(task, 0) + 1
            wall = cred = 0.0
            filled, has_credits = 0, False
            for task, n in per_task.items():
                dim = data["tasks"][task][0]
                got = means[system].get(task)
                if got is None:
                    same = [
                        v for t, v in means[system].items() if data["tasks"][t][0] == dim
                    ] or list(means[system].values())
                    crs = [v[1] for v in same if v[1] is not None]
                    got = (st.fmean(v[0] for v in same), st.fmean(crs) if crs else None, 0)
                    filled += 1
                wall += n * got[0]
                if got[1] is not None:
                    cred += n * got[1]
                    has_credits = True
            out.append(
                {
                    "system": system,
                    "design": label,
                    "episodes": len(cells),
                    "slot_hours": wall / 3600,
                    "hours": {s: wall / 3600 / s for s in slots},
                    "credits": cred if has_credits else None,
                    "tasks_filled_in": filled,
                    "tasks": len(per_task),
                }
            )
    return out


def print_table(out, slots):
    print(
        "| system | design | episodes | slot-hours | "
        + " | ".join(f"hours on {s} slots" for s in slots)
        + " | credits | tasks filled in |\n|---|---|---|---|"
        + "---|" * len(slots)
        + "---|---|"
    )
    for r in out:
        print(
            f"| {r['system']} | {r['design']} | {r['episodes']} | {r['slot_hours']:.1f} | "
            + " | ".join(f"{r['hours'][s]:.1f}" for s in slots)
            + f" | {'n/a' if r['credits'] is None else format(r['credits'], '.0f')} | "
            f"{r['tasks_filled_in']} / {r['tasks']} |"
        )


def self_check():
    manifest = [
        {
            "tier": t,
            "dimension": d,
            "task": f"{d}{i}",
            "rollout_index": 20 + t,
            "task_weight": 0.1,
            "variant": "standard",
        }
        for d in ("precision", "memory")
        for i in range(2)
        for t in range(1, 5)
    ]
    rows = [
        {
            "system": "a",
            "task": f"{d}{i}",
            "slot": 21,
            "pass": 1,
            "state": "finished",
            "validity": "VALID",
            "invalid_reason": "",
            "success": 1,
            "native_score": 1.0,
            "process_wall_s": 600 * (i + 1),
            "input_tokens": 1e6,
            "cached_input_tokens": 0,
            "output_tokens": 0,
        }
        for d in ("precision", "memory")
        for i in range(2)
        if (d, i) != ("memory", 1)
    ]
    # A trial episode is never part of the measured means.
    rows += [
        dict(rows[0], process_wall_s=9e9, batch="probe1"),
        dict(rows[0], process_wall_s=9e9, role="trial"),
    ]
    data = st.build(manifest, rows)
    out = {r["design"]: r for r in table(data, rows, slots=(2,))}
    one = out["1 per task"]
    # precision0 600 s, precision1 1200 s, memory0 600 s, memory1 filled in with memory0's 600 s:
    # 3000 s
    ok = [
        one["episodes"] == 4,
        abs(one["slot_hours"] - 3000 / 3600) < 1e-9,
        abs(one["hours"][2] - 3000 / 7200) < 1e-9,
        abs(one["credits"] - 4 * 25) < 1e-9,
        one["tasks_filled_in"] == 1,
    ]
    two = out["2 per task"]
    ok.append(two["episodes"] == 8 and abs(two["slot_hours"] - 6000 / 3600) < 1e-9)
    bal = out["balanced 2/3/3/4"]  # precision 3 cells per task, memory 4
    ok.append(
        bal["episodes"] == 14 and abs(bal["slot_hours"] - (3 * 1800 + 4 * 1200) / 3600) < 1e-9
    )
    ok.append(
        credits({"input_tokens": 2e6, "cached_input_tokens": 1e6, "output_tokens": 1e5})
        == 25 + 1.25 + 12.5
    )
    print("cost_table self-check:", "passed" if all(ok) else f"FAILED {ok}")
    return all(ok)


def main():
    if "--self-check" in sys.argv:
        sys.exit(0 if self_check() else 1)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--slots", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--include-open", action="store_true")
    args = parser.parse_args()

    def read(path):
        with open(path, newline="") as handle:
            return list(csv.DictReader(handle))

    rows = [r for path in args.episodes for r in read(path)]
    data = st.build(read(args.manifest), rows)
    print("## Time and model cost of one run, by design\n")
    print_table(table(data, rows, tuple(args.slots), args.include_open), tuple(args.slots))


if __name__ == "__main__":
    main()
