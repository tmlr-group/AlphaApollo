#!/usr/bin/env python3
"""Representativeness check without shared cells: a design against the cells outside it.

Inside cells are those of the design (tier <= its cells per task in the cell's dimension); outside
cells are the next ones up to --max-tier. For every scored task both sides give a task value (mean
over the cell's valid passes, then over cells; a Generalization task averages its standard and
random halves when it has both). The benchmark difference is D = mean over dimensions of the mean
task difference d_t = inside - outside. Its standard error comes from the spread of d_t inside each
dimension: Var(D) = sum_dim s2_dim / n_dim / dims^2, which holds whatever the layout and repeat
variances are, because tasks are independent; the interval uses Student's t with Satterthwaite
degrees of freedom. A task is compared only when both sides have a valid cell and cover the same
variants: with one variant on each side and not the same one, the difference would be the gap
between the variants, not between the two sets of layouts. Tasks left out are listed, and so are
scored dimensions without two comparable tasks (the difference is then the mean over the dimensions
that remain). Scale 0-100.

Two more comparisons use the same per-task method (for the layout-index trend):
  --sides   low slots (20-24) against high slots (25-49) of the tasks outside Generalization (for a
            Generalization task the two sides are its standard and random variants, a different
            question);
  --trend F early layouts (the cells of manifest F, standard variant, layouts below 20) against
            the standard cells of the main manifest up to --max-tier, on the tasks F covers.

usage: split_check.py --manifest M --episodes E1 [E2 ...] --max-tier T
                      [--design balanced|K | --sides | --trend F] [--systems a b]
       split_check.py --self-check
"""

import argparse
import csv
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import subset_stats as st  # noqa: E402


def task_values(data, system, metric, keep):
    """{task: value} over the cells for which keep(tier, dimension, variant, slot) holds; a task
    needs one valid cell."""
    per = {}
    for _p, run in data["runs"].get(system, {}).items():
        for cell, entry in run.items():
            tier, dim, variant = data["cells"][cell]
            if (
                data["scored"][dim]
                and keep(tier, dim, variant, cell[1])
                and entry[metric] is not None
            ):
                per.setdefault(cell[0], {}).setdefault(variant, {}).setdefault(cell, []).append(
                    entry[metric]
                )
    return {
        task: (
            st.fmean(st.fmean(st.fmean(v) for v in cells.values()) for cells in variants.values()),
            frozenset(variants),
        )
        for task, variants in per.items()
    }


def split(data, system, metric, design, max_tier):
    """The design's cells against the cells outside it up to max_tier."""
    return compare(
        data,
        system,
        metric,
        lambda t, d, v, s: t <= st._cap(design, d),
        lambda t, d, v, s: st._cap(design, d) < t <= max_tier,
        need_all_dimensions=False,
    )


def compare(data, system, metric, keep_a, keep_b, tasks=None, need_all_dimensions=True):
    """Benchmark-weighted difference of the task values on the cells of keep_a and on those of
    keep_b, over the scored tasks (or `tasks`) with a valid cell on both sides. None when a
    dimension has fewer than two such tasks, or, with need_all_dimensions, when a scored
    dimension has none."""
    inside, outside = (
        task_values(data, system, metric, keep_a),
        task_values(data, system, metric, keep_b),
    )
    dims, missing = {}, []
    for task, (dim, _) in data["tasks"].items():
        if not data["scored"][dim] or (tasks is not None and task not in tasks):
            continue
        if task in inside and task in outside and inside[task][1] == outside[task][1]:
            dims.setdefault(dim, []).append((inside[task][0], outside[task][0]))
        else:
            missing.append(task)
    dims = {d: v for d, v in dims.items() if len(v) >= 2}
    if not dims or (need_all_dimensions and len(dims) < sum(data["scored"].values())):
        return None
    a = st.fmean(st.fmean(x for x, _ in v) for v in dims.values())
    b = st.fmean(st.fmean(y for _, y in v) for v in dims.values())
    se, df = st._se_df([[x - y for x, y in v] for v in dims.values()])
    half = (st.t975(df) or 0.0) * se
    return {
        "inside": a,
        "outside": b,
        "difference": a - b,
        "se": se,
        "lo": a - b - half,
        "hi": a - b + half,
        "z": (a - b) / se if se > 0 else None,
        "df": df,
        "significant": se > 0 and abs(a - b) > half,
        "tasks": sum(len(v) for v in dims.values()),
        "missing": missing,
        "dimensions": sorted(dims),
    }


def self_check():
    rng = random.Random(3)
    dims = {"generalization": 12, "precision": 8, "long_horizon": 8, "memory": 6}
    manifest = [
        {
            "tier": t,
            "dimension": d,
            "task": f"{d}{i}",
            "rollout_index": 20 + t,
            "task_weight": 0.1,
            "variant": "standard",
        }
        for d, n in dims.items()
        for i in range(n)
        for t in range(1, 5)
    ]

    def rows(shift):
        out = []
        for d, n in dims.items():
            for i in range(n):
                p = rng.random()
                for t in range(1, 5):
                    q = min(1.0, max(0.0, p + (shift if t > 2 else 0.0)))
                    out.append(
                        {
                            "system": "a",
                            "task": f"{d}{i}",
                            "slot": 20 + t,
                            "pass": 1,
                            "state": "finished",
                            "validity": "VALID",
                            "invalid_reason": "",
                            "success": int(rng.random() < q),
                            "native_score": q,
                        }
                    )
        return out

    # Without a shift between the halves |z| exceeds 1.96 in about 5% of draws; with a 40-point
    # shift almost always.
    null = [split(st.build(manifest, rows(0.0)), "a", "success", 2, 4) for _ in range(400)]
    shifted = [split(st.build(manifest, rows(0.4)), "a", "success", 2, 4) for _ in range(100)]
    rate = sum(r["significant"] for r in null) / len(null)
    power = sum(r["significant"] and r["difference"] < 0 for r in shifted) / len(shifted)
    # A hand-checked case: two tasks per dimension, differences +10 and -10 in every dimension.
    tiny = [
        {
            "tier": t,
            "dimension": d,
            "task": f"{d}{i}",
            "rollout_index": 20 + t,
            "task_weight": 0.1,
            "variant": "standard",
        }
        for d in dims
        for i in range(2)
        for t in (1, 2)
    ]
    tiny_rows = [
        {
            "system": "a",
            "task": f"{d}{i}",
            "slot": 20 + t,
            "pass": 1,
            "state": "finished",
            "validity": "VALID",
            "invalid_reason": "",
            "success": 1,
            "native_score": (0.6 if (t == 1) == (i == 0) else 0.5),
        }
        for d in dims
        for i in range(2)
        for t in (1, 2)
    ]
    r = split(st.build(tiny, tiny_rows), "a", "native_score", 1, 2)
    # d_t = +10, -10 in each dimension: mean 0, s2 = 200, var of the dimension mean 100, Var(D) = 4
    # * 100 / 16 = 25
    ok = [
        0.02 <= rate <= 0.075,
        power > 0.9,
        abs(r["difference"]) < 1e-9,
        abs(r["se"] - 5.0) < 1e-9,
        r["tasks"] == 8,
    ]
    # four dimensions with one degree of freedom each and equal variances: 4 degrees of freedom, t =
    # 2.78
    ok.append(
        abs(r["df"] - 4) < 1e-9
        and abs((r["hi"] - r["lo"]) / 2 - st.t975(4) * 5.0) < 1e-9
        and 2.7 < st.t975(4) < 2.8
    )
    # A two-variant task with one variant on each side and not the same one is left out, and its
    # dimension
    # with it; with both variants on both sides it is compared.
    two = [
        {
            "tier": t,
            "dimension": d,
            "task": f"{d}{i}",
            "rollout_index": 20 + t,
            "task_weight": 0.1,
            "variant": ("random" if d == "generalization" and t % 2 == 0 else "standard"),
        }
        for d in dims
        for i in range(2)
        for t in (1, 2, 3, 4)
    ]
    two_rows = [
        {
            "system": "a",
            "task": f"{d}{i}",
            "slot": 20 + t,
            "pass": 1,
            "state": "finished",
            "validity": "VALID",
            "invalid_reason": "",
            "success": 1,
            "native_score": 0.5 + 0.1 * i + (0.3 if t % 2 == 0 else 0.0),
        }
        for d in dims
        for i in range(2)
        for t in (1, 2, 3, 4)
    ]
    halves = split(st.build(two, two_rows), "a", "native_score", 1, 2)
    whole = split(st.build(two, two_rows), "a", "native_score", 2, 4)
    ok.append(
        "generalization" not in halves["dimensions"]
        and len(halves["missing"]) == 2
        and halves["tasks"] == 6
        and abs(halves["difference"] + 30.0) < 1e-9
    )
    ok.append(
        whole["dimensions"] == sorted(dims)
        and abs(whole["difference"]) < 1e-9
        and not whole["missing"]
    )
    # Sides: slot 21 (low) against slot 22 here taken as "high" by the predicate; Generalization is
    # left out.
    sides = compare(
        st.build(tiny, tiny_rows),
        "a",
        "native_score",
        lambda t, d, v, s: d != "generalization" and s == 21,
        lambda t, d, v, s: d != "generalization" and s == 22,
        need_all_dimensions=False,
    )
    ok.append(
        sides["tasks"] == 6
        and sides["dimensions"] == ["long_horizon", "memory", "precision"]
        and abs(sides["se"] - math.sqrt(3 * 100) / 3) < 1e-9
    )
    print(
        f"split_check self-check: {'passed' if all(ok) else 'FAILED'} (false-alarm rate "
        f"{rate:.3f}, power {power:.2f}, "
        f"hand case SE {r['se']:.2f})"
    )
    return all(ok)


def main():
    if "--self-check" in sys.argv:
        sys.exit(0 if self_check() else 1)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--design", default="balanced")
    parser.add_argument("--max-tier", type=int, required=True)
    parser.add_argument("--sides", action="store_true")
    parser.add_argument("--trend")
    parser.add_argument("--systems", nargs="*")
    args = parser.parse_args()

    def read(path):
        with open(path, newline="") as handle:
            return list(csv.DictReader(handle))

    manifest, episodes = read(args.manifest), [r for path in args.episodes for r in read(path)]
    top = args.max_tier
    if args.trend:
        early = read(args.trend)
        assert all(r["variant"] == "standard" and int(r["layout"]) < 20 for r in early), (
            "trend cells: early standard layouts"
        )
        tasks = {r["task"] for r in early}
        dims = {r["task"]: r["dimension"] for r in manifest}
        # tier 0 marks the early cells; they join the main manifest under their task's real
        # dimension
        manifest = manifest + [dict(r, tier=0, dimension=dims[r["task"]]) for r in early]
        data = st.build(manifest, episodes)
        title = (
            f"Early layouts (below 20) against the standard cells of tiers 1-{top}, "
            f"{len(tasks)} tasks"
        )
        heads = ("early layouts", f"tiers 1-{top} layouts")

        def run(system, metric):
            return compare(
                data,
                system,
                metric,
                lambda t, d, v, s: t == 0,
                lambda t, d, v, s: 1 <= t <= top and v == "standard",
                tasks,
            )
    elif args.sides:
        data = st.build(manifest, episodes)
        title = (
            "Low slots (20-24) against high slots (25-49), tasks outside Generalization, "
            f"tiers 1-{top}"
        )
        heads = ("low slots", "high slots")
        tasks = {t for t, (d, _) in data["tasks"].items() if d != "generalization"}

        def run(system, metric):
            return compare(
                data,
                system,
                metric,
                lambda t, d, v, s: t <= top and s < 25,
                lambda t, d, v, s: t <= top and s >= 25,
                tasks,
                need_all_dimensions=False,
            )
    else:
        data = st.build(manifest, episodes)
        design = dict(st.BALANCED) if args.design == "balanced" else int(args.design)
        label = "balanced 2/3/3/4" if isinstance(design, dict) else f"{design} per task"
        title = (
            f"Design ({label}) against the cells outside it, up to tier {top} (no cell in common)"
        )
        heads = ("design", "outside cells")

        def run(system, metric):
            return split(data, system, metric, design, top)

    print(f"## {title}\n")
    print(
        f"| system | metric | {heads[0]} | {heads[1]} | difference | SE | 95% interval (t) | "
        "difference / SE | tasks "
        "| tasks left out |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for system in args.systems or sorted(data["runs"]):
        for metric in st.METRICS:
            r = run(system, metric)
            if r is None:
                print(
                    f"| {system} | {metric} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | not enough "
                    "tasks on both sides |"
                )
                continue
            z = "n/a" if r["z"] is None else f"{r['z']:.2f}"
            gone = sorted(
                d for d, scored in data["scored"].items() if scored and d not in r["dimensions"]
            )
            print(
                f"| {system} | {metric} | {r['inside']:.1f} | {r['outside']:.1f} | "
                f"{r['difference']:+.1f} | "
                f"{r['se']:.1f} | {r['lo']:+.1f} to {r['hi']:+.1f} | {z} | {r['tasks']} | "
                f"{', '.join(r['missing']) or 'none'}"
                + (f"; dimensions not compared: {', '.join(gone)}" if gone else "")
                + " |"
            )


if __name__ == "__main__":
    main()
