#!/usr/bin/env python3
"""Compare the subset design with the Fast-50 design at an equal number of episodes. Scale 0-100.

Both designs are measured the same way: one fresh process per cell, per-episode table from
collect.py.

Variance at equal size. For a design, v = n x SD^2 is its variance per episode, so SD(n) = sqrt(v /
n) and the ratio of the two designs' SDs at any common n is sqrt(v_subset / v_fast). Two versions:
  fixed cells   only the repeat variance (rerun of the same cells; how both designs are used);
  full          repeat plus layout variance inside a task (the run as an estimate of its
                population).
Fast-50 weights its five tasks equally, so v_fast is the mean over its tasks of the per-cell
variance.

Discrimination. z = (a - b) / SD(a - b) for two systems run once each on the same cells, the SD
taken from the weighted cell differences d_c = a_c - b_c as for a paired test: sum_c w_c^2 (d_c -
D)^2 / (1 - sum_c w_c^2). With equal weights this is the variance behind McNemar's test, the form
the documented Fast-50 record (wins / ties / losses) allows. z(n) = z x sqrt(n / cells) rescales to
n episodes per system.

usage: fast50_compare.py --subset-manifest M --fast-manifest F --episodes E1 [E2 ...]
                         [--design balanced|K] [--full full --weak p1] [--n 50 68 96]
       fast50_compare.py --self-check
"""

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import subset_stats as st  # noqa: E402

# Documented Fast-50 / Fast-100 records (RoboDojo before v1.1; docs/domains/robotics in AlphaApollo
# main).
DOCUMENTED = {
    # robotics-experiment-results.md 5.1 (F5; results.md "Run-to-run variance" gives its 9.0 pp
    # gap): identical P1 arms on layouts 0-9, RTX 3090 and A100, 100 cell pairs, 33 vs 42
    # successes, 25 pairs with different outcomes (wins/ties/losses 8/75/17).
    "p1_identical_pairs": {"pairs": 100, "discordant": 25},
    # robotics-default-toolset-fixed-system.md 5.6.1: P1 on RTX 3090, success by Fast task (T3,
    # T5, T6, T8, T10).
    "p1_task_rates": [0.47, 0.27, 0.03, 0.03, 0.87],
    # results.md: the full recipe on layouts 10-19, five hardware arms, successes out of 50 per
    # Fast task.
    "full_task_rates": [26 / 50, 22 / 50, 8 / 50, 37 / 50, 35 / 50],
    # robotics-default-toolset-fixed-system.md 5.7: full recipe (Tier 3) against P1 on layouts
    # 10-19, 125 cell pairs, 56 vs 42 successes, wins/ties/losses 31/77/17.
    "full_vs_p1": {"pairs": 125, "wins": 31, "losses": 17},
}


def documented():
    """The documented Fast-50 numbers in the units of this script (points squared per episode,
    points)."""
    d = DOCUMENTED
    repeat = 1e4 * d["p1_identical_pairs"]["discordant"] / d["p1_identical_pairs"]["pairs"] / 2
    within = {k: 1e4 * st.fmean(p * (1 - p) for p in d[k + "_task_rates"]) for k in ("p1", "full")}
    pair = d["full_vs_p1"]
    n, diff = pair["pairs"], 100.0 * (pair["wins"] - pair["losses"]) / pair["pairs"]
    var = 1e4 * (pair["wins"] + pair["losses"]) / n - diff**2  # per pair
    return {
        "p1_repeat": repeat,
        "p1_within_task": within["p1"],
        "full_within_task": within["full"],
        "pair_difference": diff,
        "pair_variance": var,
        "pair_z_per_sqrt_n": diff / math.sqrt(var),
    }


def per_episode(data, system, metric, design):
    """(v fixed cells, v full, episodes) of `design` for one system, from its measured variance
    components; None without two passes."""
    comp = st.components(data, [system], design if not isinstance(design, str) else 10, metric)
    if not comp:
        return None
    fixed = st._sd(data, comp, lambda v: v["repeat"], design)
    full = st._sd_run(data, comp, design)  # never below the fixed-cells value
    if fixed is None:
        return None
    n = st._episodes(data, design)
    return fixed**2 * n, full**2 * n, n


def paired_cells(data, a, b, design, metric, passes=(1,)):
    """Weighted cell differences a - b on the given passes: (difference, SD, z, cells). The
    weight of a cell is that of its stratum in the benchmark estimate divided by the stratum's
    cells."""
    vals = st._cells(data, [a, b], design, metric, list(passes))
    strata = st._strata(data, vals)
    if st._roll(data, strata, [0.0] * len(strata))[0] is None:
        return None
    w, d = [], []
    for i, (_, cells) in enumerate(strata):
        weight = st._roll(data, strata, [float(i == k) for k in range(len(strata))])[0] / len(cells)
        for cell in cells:
            w.append(weight)
            d.append(st.fmean(cell[0]) - st.fmean(cell[1]))
    diff = sum(x * y for x, y in zip(w, d, strict=False))
    var = sum(x * x * (y - diff) ** 2 for x, y in zip(w, d, strict=False)) / (
        1 - sum(x * x for x in w)
    )
    return {
        "difference": diff,
        "sd": math.sqrt(var),
        "z": diff / math.sqrt(var) if var > 0 else None,
        "cells": len(d),
    }


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def compare(subset_manifest, fast_manifest, episodes, design, full, weak, sizes):
    rows = [r for path in episodes for r in _rows(path)]
    subset, fast = st.build(_rows(subset_manifest), rows), st.build(_rows(fast_manifest), rows)
    doc = documented()
    label = "balanced 2/3/3/4" if isinstance(design, dict) else f"{design} per task"
    print(f"## Subset design ({label}) against the Fast-50 design\n")
    print(
        "### Variance per episode (points squared) and the ratio of SDs at an equal number of "
        "episodes\n"
    )
    print(
        "| system | metric | Fast-50 fixed cells | subset fixed cells | SD ratio | Fast-50 full | "
        "subset full | "
        "SD ratio | source of the Fast-50 numbers |\n|---|---|---|---|---|---|---|---|---|"
    )

    def ratio(a, b):
        return f"{math.sqrt(a / b):.2f}" if a >= 0 and b > 0 else "n/a"

    for system in sorted(subset["runs"]):
        for metric in st.METRICS:
            s = per_episode(subset, system, metric, design)
            if not s:
                print(
                    f"| {system} | {metric} | n/a | n/a | n/a | n/a | n/a | n/a | "
                    "the subset has no cell of this system with two passes: its repeat variance is "
                    "not measured |"
                )
                continue
            f = per_episode(fast, system, metric, 10)
            if f:
                source = "measured here, same method, RoboDojo v1.1"
            elif metric == "success" and system in (full, weak):
                # documented: repeat variance of P1 only; within-task variance of each system
                f = (
                    doc["p1_repeat"],
                    doc[("full" if system == full else "p1") + "_within_task"],
                    50,
                )
                source = "documented, before v1.1" + (
                    "; repeat variance is P1's" if system == full else ""
                )
            else:
                print(
                    f"| {system} | {metric} | n/a | {s[0]:.0f} | n/a | n/a | {s[1]:.0f} | n/a | no "
                    "Fast-50 record |"
                )
                continue
            print(
                f"| {system} | {metric} | {f[0]:.0f} | {s[0]:.0f} | {ratio(s[0], f[0])} | "
                f"{f[1]:.0f} | "
                f"{s[1]:.0f} | {ratio(s[1], f[1])} | {source} |"
            )
    print(
        "\nSD of one run at n episodes = sqrt(variance per episode / n). The target is an SD ratio "
        "of 0.67 or less."
    )
    print(
        "\n### Discrimination: full recipe minus the weaker configuration, one run each on the "
        "same cells\n"
    )
    print(
        "| design | metric | cells | difference | SD | z | "
        + " | ".join(f"z at n={n}" for n in sizes)
        + " |\n|---|---|---|---|---|---|"
        + "---|" * len(sizes)
    )
    for metric in st.METRICS:
        p = paired_cells(subset, full, weak, design, metric)
        if p and p["z"] is not None:
            print(
                f"| subset ({label}) | {metric} | {p['cells']} | {p['difference']:.1f} | "
                f"{p['sd']:.1f} | "
                f"{p['z']:.2f} | "
                + " | ".join(f"{p['z'] * math.sqrt(n / p['cells']):.2f}" for n in sizes)
                + " |"
            )
    pair = DOCUMENTED["full_vs_p1"]["pairs"]
    print(
        f"| Fast (documented, layouts 10-19, before v1.1) | success | {pair} | "
        f"{doc['pair_difference']:.1f} | "
        f"{math.sqrt(doc['pair_variance'] / pair):.1f} | "
        f"{doc['pair_z_per_sqrt_n'] * math.sqrt(pair):.2f} | "
        + " | ".join(f"{doc['pair_z_per_sqrt_n'] * math.sqrt(n):.2f}" for n in sizes)
        + " |"
    )


def self_check():
    doc = documented()
    ok = [
        abs(doc["p1_repeat"] - 1250) < 1e-6,
        abs(doc["p1_within_task"] - 1235.0) < 0.1,
        abs(doc["full_within_task"] - 2065.6) < 0.1,
        abs(doc["pair_difference"] - 11.2) < 1e-6,
        abs(math.sqrt(doc["pair_variance"] / 125) - 5.45) < 0.01,
    ]
    # A design of equal weights: the weighted paired SD is the McNemar one.
    manifest = [
        {
            "tier": t,
            "dimension": "fast",
            "task": f"t{i}",
            "rollout_index": t - 1,
            "task_weight": 0.2,
            "variant": "standard",
        }
        for i in range(5)
        for t in range(1, 11)
    ]
    outcomes = {"a": lambda i, s: int((i + s) % 3 > 0), "b": lambda i, s: int((2 * i + s) % 4 > 1)}
    rows = [
        {
            "system": name,
            "task": f"t{i}",
            "slot": s,
            "pass": p,
            "state": "finished",
            "validity": "VALID",
            "invalid_reason": "",
            "success": f(i, s) if p == 1 else f(i, s + 1),
            "native_score": 0.0,
        }
        for name, f in outcomes.items()
        for i in range(5)
        for s in range(10)
        for p in (1, 2)
    ]
    data = st.build(manifest, rows)
    p = paired_cells(data, "a", "b", 10, "success")
    d = [100 * (outcomes["a"](i, s) - outcomes["b"](i, s)) for i in range(5) for s in range(10)]
    mean = st.fmean(d)
    ok.append(
        abs(p["difference"] - mean) < 1e-9 and abs(p["sd"] - math.sqrt(st.variance(d) / 50)) < 1e-9
    )
    # Variance per episode of the equal-weight design is the mean cell variance.
    v = per_episode(data, "a", "success", 10)
    cell_var = st.fmean(
        st.variance([100 * outcomes["a"](i, s), 100 * outcomes["a"](i, s + 1)])
        for i in range(5)
        for s in range(10)
    )
    ok.append(v is not None and abs(v[0] - cell_var) < 1e-6 and v[2] == 50)
    print("fast50_compare self-check:", "passed" if all(ok) else f"FAILED {ok}")
    return all(ok)


def main():
    if "--self-check" in sys.argv:
        sys.exit(0 if self_check() else 1)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--subset-manifest", required=True)
    parser.add_argument("--fast-manifest", required=True)
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--design", default="balanced")
    parser.add_argument("--full", default="full")
    parser.add_argument("--weak", default="p1")
    parser.add_argument("--n", type=int, nargs="+", default=[50, 68, 96])
    args = parser.parse_args()
    design = dict(st.BALANCED) if args.design == "balanced" else int(args.design)
    compare(
        args.subset_manifest,
        args.fast_manifest,
        args.episodes,
        design,
        args.full,
        args.weak,
        args.n,
    )


if __name__ == "__main__":
    main()
