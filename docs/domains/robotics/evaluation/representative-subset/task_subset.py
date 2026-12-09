#!/usr/bin/env python3
"""A smaller subset of tasks: K tasks per scored dimension of the representative subset.

usage: task_subset.py curve --manifest cells-tier10.csv --episodes episodes.csv [--reps N]
       task_subset.py manifest --manifest cells-tier10.csv --tasks-per-dimension K --max-tier C
       task_subset.py --self-check

Fixed on 2026-12-07, before any per-task result was computed for it:
- Tasks: inside each scored dimension, the first K in the keyed-hash task order of make_cells.py
  (`--tasks-per-dimension`), nested in K. Each kept task keeps its drawn cells of tiers 1..C, so
  the smaller subset lies inside the 136-cell subset and its cells already have results.
- Candidates: K = 2..6 tasks per dimension, C = 2 or 4 cells per task, 4 K C episodes.
- Size rule: the fewest episodes whose expected error as an estimate of the official average
  (full system, success rate; task sampling, layout and repeat variance) is at most that of
  Fast-50 at its 50 episodes, sqrt(2066 / 50 + 6.3^2) = 9.0 points; more tasks on a tie.
- Checks, all reported: the subset's estimate minus the all-task estimate on the same cells per
  task, with the standard error of drawing K of n tasks without replacement; the gaps between
  systems on both; the spread of that difference over random draws of the same design.

Expected variance of one run of a K-task, C-cell design as an estimate of the official average:
  (1/16) sum_d [(1 - K / n_d) tau2_d / K + (layout_d + repeat_d) / (K C)],
with tau2_d the variance of the true task values inside dimension d (the variance of the
system's task estimates minus their mean sampling variance from the layout and repeat terms).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import sys
from pathlib import Path
from statistics import fmean, stdev, variance

sys.path.insert(0, str(Path(__file__).parent))
import fast50_compare as fc  # noqa: E402
import subset_stats as st  # noqa: E402

SEED = "robodojo-representative-subset/v2/2026-12-05"  # the seed of make_cells.py
SCORED = ("generalization", "precision", "long_horizon", "memory")
CANDIDATES = [(k, c) for k in range(2, 7) for c in (2, 4)]
FAST_EPISODES = 50
# Residual SD of the best straight line from the five Fast tasks' mean success rate to the official
# average over the public leaderboard (README, "Comparison with Fast-50"); not from this folder.
LEADERBOARD_RESIDUAL = 6.3
PAIRS = (("full", "direct"), ("full", "p1"), ("p1", "direct"))


def task_order(manifest: list[dict], dimension: str) -> list[str]:
    """The tasks of a dimension in make_cells.py's keyed-hash order."""
    tasks = sorted({r["task"] for r in manifest if r["dimension"] == dimension})
    return sorted(
        tasks,
        key=lambda t: hashlib.sha256(
            "|".join([SEED, "task-order", dimension, t]).encode()
        ).hexdigest(),
    )


def kept_tasks(manifest: list[dict], k: int) -> set[str]:
    return {t for d in SCORED for t in task_order(manifest, d)[:k]}


def sizes(manifest: list[dict]) -> dict[str, int]:
    return {d: len(task_order(manifest, d)) for d in SCORED}


def fast50_threshold() -> float:
    return math.sqrt(fc.documented()["full_within_task"] / FAST_EPISODES + LEADERBOARD_RESIDUAL**2)


def task_noise(data, system, tier, metric, comp) -> dict[str, float]:
    """{task: sampling variance of its estimate} from the layout and repeat terms of its
    dimension; a task is the mean of its variants, a variant the mean of its cells."""
    per_variant = {}
    for (dim, task, _variant, _), cells in st._strata(
        data, st._cells(data, [system], tier, metric)
    ):
        term = comp[dim]
        var = sum(term["layout"] + term["repeat"] / len(c[0]) for c in cells) / len(cells) ** 2
        per_variant.setdefault(task, []).append(var)
    return {t: sum(v) / len(v) ** 2 for t, v in per_variant.items()}


def between_task(values: dict[str, float], data, dims=SCORED) -> dict[str, float]:
    """Sample variance of the task values inside each dimension."""
    out = {}
    for d in dims:
        v = [x for t, x in values.items() if data["tasks"][t][0] == d]
        out[d] = variance(v) if len(v) > 1 else 0.0
    return out


def expected(comp, tau2, n, k, c) -> dict[str, float]:
    """SDs of one run of the design: as an estimate of the official average, on fixed cells, and
    the task-sampling and cell parts of the first."""
    task = max(0.0, sum((1 - k / n[d]) * tau2[d] / k for d in SCORED) / 16)
    cell = sum(max(0.0, comp[d]["layout"] + comp[d]["repeat"]) / (k * c) for d in SCORED) / 16
    fixed = sum(comp[d]["repeat"] / (k * c) for d in SCORED) / 16
    return {
        "total": math.sqrt(task + cell),
        "fixed": math.sqrt(fixed),
        "task": math.sqrt(task),
        "cell": math.sqrt(cell),
    }


def subset_minus_all(values, data, n, chosen) -> tuple[float, float]:
    """(estimate on `chosen` minus estimate on all tasks, SE of drawing K of n per dimension)."""
    diff, var = 0.0, 0.0
    for d in SCORED:
        v_all = [x for t, x in values.items() if data["tasks"][t][0] == d]
        v_sub = [values[t] for t in chosen[d]]
        k = len(v_sub)
        diff += (fmean(v_sub) - fmean(v_all)) / 4
        var += (1 - k / n[d]) * (variance(v_all) if len(v_all) > 1 else 0.0) / k / 16
    return diff, math.sqrt(var)


def draws(values, data, k, reps, seed=20261207) -> list[float]:
    """Subset minus all-task estimate over `reps` random stratified draws of k tasks per
    dimension."""
    rng = random.Random(seed)
    by_dim = {d: [x for t, x in values.items() if data["tasks"][t][0] == d] for d in SCORED}
    mean = {d: fmean(v) for d, v in by_dim.items()}
    out = []
    for _ in range(reps):
        out.append(sum(fmean(rng.sample(by_dim[d], k)) - mean[d] for d in SCORED) / 4)
    return out


def complete(data, system, tier, metric) -> dict | None:
    """The system's estimate on a design, or None when it ran less than 95% of the design's cells
    (P1 ran tiers 1-2 only; one cell of the full system has no valid result)."""
    e = st.estimate(data, system, tier, metric)
    return e if sum(e["cells_used"].values()) >= 0.95 * e["cells_expected"] else None


def curve(manifest, episodes, reps) -> None:
    data = st.build(manifest, episodes)
    n = sizes(manifest)
    order = {d: task_order(manifest, d) for d in SCORED}
    print("## Task order (keyed hash of make_cells.py; a K-task subset keeps the first K)\n")
    for d in SCORED:
        print(f"- {d}: {', '.join(order[d])}")
    threshold = fast50_threshold()
    print("\n## Expected precision of one run by design (points)\n")
    print(
        "Computed from the variance components measured on the cells run twice and the "
        "between-task variance of the tier-4 task estimates. Total: as an estimate of the official "
        "average, task sampling included; fixed: a rerun on the same cells.\n"
    )
    print(
        "| system | metric | tasks per dimension | cells per task | episodes | total SD | "
        "task part | cell part | fixed-cells SD |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    rows, spreads = {}, []
    for system in ("full", "direct"):
        for metric in st.METRICS:
            comp = st.components(data, [system], 4, metric)
            e = st.estimate(data, system, 4, metric)
            noise = task_noise(data, system, 4, metric, comp)
            spread = between_task(e["task_values"], data)
            tau2 = {
                d: spread[d] - fmean(noise[t] for t in noise if data["tasks"][t][0] == d)
                for d in SCORED
            }
            spreads.append((system, metric, spread, tau2))
            for k, c in CANDIDATES:
                x = expected(comp, tau2, n, k, c)
                rows[(system, metric, k, c)] = x
                print(
                    f"| {system} | {metric} | {k} | {c} | {4 * k * c} | {x['total']:.1f} | "
                    f"{x['task']:.1f} | {x['cell']:.1f} | {x['fixed']:.1f} |"
                )
    print(
        "\nBetween-task variance inside each dimension (points squared): of the tier-4 task "
        "estimates, and with their sampling noise taken out (tau2, used above).\n"
    )
    print("| system | metric | " + " | ".join(f"{d}: estimates / tau2" for d in SCORED) + " |")
    print("|---|---|" + "---|" * len(SCORED))
    for system, metric, spread, tau2 in spreads:
        print(
            f"| {system} | {metric} | "
            + " | ".join(f"{spread[d]:.0f} / {tau2[d]:.0f}" for d in SCORED)
            + " |"
        )
    full = [(k, c, 4 * k * c, rows[("full", "success", k, c)]["total"]) for k, c in CANDIDATES]
    meet = [r for r in full if r[3] <= threshold]
    if meet:
        k, c, eps, tot = min(meet, key=lambda r: (r[2], -r[0]))
        rule = f"fewest episodes with total SD <= {threshold:.2f}"
    else:
        k, c, eps, tot = min(full, key=lambda r: r[3])
        rule = f"none meets {threshold:.2f}; smallest total SD, short by {tot - threshold:.2f}"
    print(
        f"\n## Size rule\n\nFast-50 at {FAST_EPISODES} episodes: "
        f"sqrt({fc.documented()['full_within_task']:.0f}"
        f" / {FAST_EPISODES} + {LEADERBOARD_RESIDUAL}^2) = {threshold:.2f} points.\n"
    )
    print("| tasks per dimension | cells per task | episodes | total SD, full, success | meets |")
    print("|---|---|---|---|---|")
    for kk, cc, ee, tt in full:
        print(f"| {kk} | {cc} | {ee} | {tt:.2f} | {'yes' if tt <= threshold else 'no'} |")
    print(
        f"\nRule ({rule}) -> {k} tasks per dimension, {c} cells per task, {eps} episodes "
        f"(total SD {tot:.2f}).\n"
    )
    report_choice(data, manifest, episodes, n, order, k, c, reps)


def report_choice(data, manifest, episodes, n, order, k, c, reps) -> None:
    chosen = {d: order[d][:k] for d in SCORED}
    print(f"## The chosen subset: {k} tasks per dimension x {c} cells = {4 * k * c} episodes\n")
    for d in SCORED:
        print(f"- {d}: {', '.join(chosen[d])}")
    print(
        "\n### Subset minus all 34 tasks on the same cells per task\n\n"
        "SE: drawing the subset's tasks from each dimension without replacement, given the "
        "task estimates. |difference / SE| <= 1.96 counts as no significant difference.\n"
    )
    print(
        "| system | metric | all 34 tasks | subset | difference | SE | difference / SE | "
        "20,000 random draws: SD, 2.5-97.5% | share of draws at least as far from 0 |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for system in ("full", "direct", "p1"):
        for metric in st.METRICS:
            e = complete(data, system, c, metric)
            if e is None:
                print(
                    f"| {system} | {metric} | n/a | n/a | n/a | n/a | n/a | n/a | "
                    f"not every cell of tiers 1-{c} has a result |"
                )
                continue
            diff, se = subset_minus_all(e["task_values"], data, n, chosen)
            dist = sorted(draws(e["task_values"], data, k, reps))
            lo, hi = dist[int(0.025 * reps)], dist[int(0.975 * reps) - 1]
            tail = sum(abs(x) >= abs(diff) - 1e-12 for x in dist) / reps
            sub = e["estimate"] + diff
            print(
                f"| {system} | {metric} | {e['estimate']:.1f} | {sub:.1f} | {diff:+.1f} | "
                f"{se:.1f} | "
                f"{diff / se:+.2f} | {stdev(dist):.1f}, {lo:+.1f} to {hi:+.1f} | {tail:.2f} |"
            )
    lite = st.build([r for r in manifest if r["task"] in kept_tasks(manifest, k)], episodes)
    print("\n### Gaps between systems, paired on common cells and passes\n")
    print("| a minus b | metric | all 34 tasks | subset | ratio |")
    print("|---|---|---|---|---|")
    for a, b in PAIRS:
        for metric in st.METRICS:
            if complete(data, a, c, metric) is None or complete(data, b, c, metric) is None:
                print(f"| {a} - {b} | {metric} | n/a | n/a | n/a |")
                continue
            g_all = st.paired(data, a, b, c, metric)["difference"]
            g_sub = st.paired(lite, a, b, c, metric)["difference"]
            ratio = f"{g_sub / g_all:.2f}" if abs(g_all) > 1e-9 else "n/a"
            print(f"| {a} - {b} | {metric} | {g_all:+.1f} | {g_sub:+.1f} | {ratio} |")
    print("\n### Subset minus the 136-cell estimate (all tasks, 4 cells each)\n")
    print("| system | metric | 136 cells | subset | difference |")
    print("|---|---|---|---|---|")
    for system in ("full", "direct"):
        for metric in st.METRICS:
            ref = st.estimate(data, system, 4, metric)["estimate"]
            sub = st.estimate(lite, system, c, metric)["estimate"]
            print(f"| {system} | {metric} | {ref:.1f} | {sub:.1f} | {sub - ref:+.1f} |")


def write_manifest(manifest, k, max_tier) -> None:
    keep = kept_tasks(manifest, k)
    rows = [
        dict(r, task_weight=round(1.0 / len(SCORED) / k, 6))
        for r in manifest
        if r["task"] in keep and r["dimension"] in SCORED and int(r["tier"]) <= max_tier
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(manifest[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def self_check() -> bool:
    ok = []

    def check(name, cond):
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name)

    dims = {"generalization": 12, "precision": 8, "long_horizon": 8, "memory": 6}
    manifest = [
        {"dimension": d, "task": f"{d[:3]}{i}", "tier": "1"}
        for d, m in dims.items()
        for i in range(m)
    ]
    order = {d: task_order(manifest, d) for d in SCORED}
    check(
        "order is a permutation",
        all(
            sorted(order[d]) == sorted(r["task"] for r in manifest if r["dimension"] == d)
            for d in SCORED
        ),
    )
    check(
        "nested in K",
        all(kept_tasks(manifest, k) <= kept_tasks(manifest, k + 1) for k in range(1, 6)),
    )
    check(
        "K tasks per dimension",
        all(len([t for t in kept_tasks(manifest, 3) if t.startswith(d[:3])]) == 3 for d in SCORED),
    )
    rng = random.Random(1)
    data = {"tasks": {r["task"]: (r["dimension"], ("standard",)) for r in manifest}}
    values = {r["task"]: rng.uniform(0, 100) for r in manifest}
    n = dict(dims)
    chosen = {d: order[d][:3] for d in SCORED}
    diff, se = subset_minus_all(values, data, n, chosen)
    hand = (
        sum(
            fmean(values[t] for t in chosen[d])
            - fmean(values[t] for t in values if data["tasks"][t][0] == d)
            for d in SCORED
        )
        / 4
    )
    check("difference = mean of chosen minus mean of all, per dimension", abs(diff - hand) < 1e-9)
    sd = stdev(draws(values, data, 3, 40000, seed=7))
    check(f"SE {se:.3f} = SD of random draws {sd:.3f} (within 2%)", abs(sd / se - 1) < 0.02)
    comp = {d: {"layout": 100.0, "repeat": 300.0} for d in SCORED}
    tau2 = dict.fromkeys(SCORED, 400.0)
    full_k = {d: m for d, m in dims.items()}
    x = expected(comp, tau2, {d: 6 for d in SCORED}, 6, 2)
    check("no task term when every task is kept", x["task"] == 0.0)
    x = expected(comp, tau2, full_k, 2, 4)
    want_task = sum((1 - 2 / m) * 400 / 2 for m in dims.values()) / 16
    want_cell = 4 * 400 / 8 / 16
    check(
        "expected variance by hand",
        abs(x["total"] ** 2 - want_task - want_cell) < 1e-9
        and abs(x["fixed"] ** 2 - 4 * 300 / 8 / 16) < 1e-9,
    )
    check(f"Fast-50 threshold {fast50_threshold():.2f} = 9.0", abs(fast50_threshold() - 9.0) < 0.05)
    return all(ok)


def main() -> int:
    if "--self-check" in sys.argv:
        return 0 if self_check() else 1
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["curve", "manifest"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--episodes", nargs="+")
    parser.add_argument("--reps", type=int, default=20000)
    parser.add_argument("--tasks-per-dimension", type=int)
    parser.add_argument("--max-tier", type=int, default=4)
    args = parser.parse_args()

    def read(path):
        with open(path, newline="") as handle:
            return list(csv.DictReader(handle))

    manifest = read(args.manifest)
    if args.command == "manifest":
        write_manifest(manifest, args.tasks_per_dimension, args.max_tier)
        return 0
    curve(manifest, [r for path in args.episodes for r in read(path)], args.reps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
