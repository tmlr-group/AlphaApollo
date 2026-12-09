#!/usr/bin/env python3
"""Statistics for the RoboDojo evaluation-subset study.

Standard library only; everything on a 0-100 scale.

A cell is (task, slot). Cell value = mean over its valid passes. Variant value = mean of the
variant's cells. Task value = mean of its variants (a Generalization task: 0.5 standard + 0.5
random; if only one variant has a valid cell, as at tier 1, that one is used and the task is listed
under `one_variant`). Dimension = mean of its tasks. Benchmark ("Avg. (w/o Open)") = mean of the
scored dimensions (task_weight > 0 in the manifest). An episode is valid iff state == "finished",
validity == "VALID" and success is 0 or 1; every other row is counted by `coverage`. By default
invalid rows are omitted from estimates; pass `--invalid-as-failure` (recommended for formal
baseline comparisons) to score every launched, non-stopped invalid cell as 0 (failure) over the
fixed manifest denominator.

A design is the set of manifest cells with tier <= cap, where the cap is one number (tier k = k
cells per task) or one number per dimension, e.g.
"generalization=2,precision=3,long_horizon=3,memory=4" (dimensions left out take no cell).

usage: subset_stats.py report --manifest M --episodes E1 [E2 ...] [--tier 2 | --design D]
                              [--passes 1 ...] [--invalid-as-failure]
                              [--include-open] [--check-against 1 2 ...] [--json OUT]
       subset_stats.py --self-check
"""

import argparse
import csv
import json
import math
import random
import sys
from statistics import fmean, pvariance, stdev, variance

METRICS = ("success", "native_score")
TRIAL_BATCHES = ("probe", "smoke")
BALANCED = {
    "generalization": 2,
    "precision": 3,
    "long_horizon": 3,
    "memory": 4,
}  # 24 episodes per dimension
# (label, cells per task: one number, or one per dimension); the first two entries are tier 1 and
# tier 2
DESIGNS = (
    [(f"{c} per task", c) for c in (1, 2, 3, 4)]
    + [("balanced 2/3/3/4", BALANCED)]
    + [(f"{c} per task", c) for c in (6, 10)]
)


def _cap(design, dim):
    """Largest manifest tier (= cells per task) of dimension `dim` in a design."""
    return design if isinstance(design, int) else design.get(dim, 0)


def _nest(data, a, b):
    """(outer, inner, a is the inner one) for two nested designs."""
    ca, cb = ([_cap(x, d) for d, scored in data["scored"].items() if scored] for x in (a, b))
    if all(x <= y for x, y in zip(ca, cb, strict=False)):
        return b, a, True
    if all(x >= y for x, y in zip(ca, cb, strict=False)):
        return a, b, False
    raise ValueError(f"designs {a} and {b} are not nested")


def _why(r):
    """Why a row is not a valid episode: stopped on purpose, else its invalid_reason, else its
    state, else what is wrong with it."""
    if r.get("stopped"):
        return f"stopped on purpose ({r['stopped']})"
    if r["invalid_reason"]:
        return r["invalid_reason"]
    if r["state"] != "finished":
        return r["state"] or "no state"
    return (
        f"validity={r['validity'] or 'none'}"
        if r["validity"] != "VALID"
        else f"success={r['success']!r}"
    )


def build(manifest_rows, episode_rows, invalid_as_failure=False):
    """Index manifest and episode rows (dicts). When a (system, cell, pass) occurs more than
    once, the last valid row in input order is used and the others are counted as superseded.
    Rows with a non-empty "stopped" column (optional) are never valid. When `invalid_as_failure`
    is True, any launched non-stopped cell without a valid row still counts as invalid in
    `coverage`, and is scored as 0.0 (failure) so denominators stay fixed across systems."""
    cells, scored, tasks = {}, {}, {}
    for r in manifest_rows:
        cells[(r["task"], int(r["rollout_index"]))] = (int(r["tier"]), r["dimension"], r["variant"])
        scored[r["dimension"]] = float(r["task_weight"]) > 0
        tasks.setdefault(r["task"], (r["dimension"], set()))[1].add(r["variant"])
    seen, unmatched, trial = {}, 0, 0
    for r in episode_rows:
        # Trial episodes are listed in the table but never scored: rows marked role == "trial"
        # (optional column) and rows of the trial batches of this study (probe*, smoke*).
        if r.get("role") == "trial" or str(r.get("batch") or "").startswith(TRIAL_BATCHES):
            trial += 1
            continue
        try:
            key = (r["system"], int(r["pass"]), (r["task"], int(r["slot"])))
        except (TypeError, ValueError):
            key = None
        if key is None or key[2] not in cells:
            unmatched += 1
        else:
            seen.setdefault(key, []).append(r)
    runs = {}
    for (system, p, cell), rows in seen.items():
        # An episode stopped on purpose (its worker was killed by the operator, the queue or the
        # watchdog) is never a result, whatever the evaluation recorded for it.
        valid = [
            r
            for r in rows
            if r["state"] == "finished"
            and r["validity"] == "VALID"
            and str(r["success"]) in ("0", "1")
            and not r.get("stopped")
        ]
        entry = {
            "success": None,
            "native_score": None,
            "why": None,
            "superseded": len(rows) - 1,
            "scored_as_failure": False,
        }
        if valid:
            entry["success"] = 100.0 * int(valid[-1]["success"])
            try:
                entry["native_score"] = 100.0 * float(valid[-1]["native_score"])
            except (TypeError, ValueError):
                # valid episode without a score: reported as no_score, left out of the native_score
                # metric
                pass
        else:
            entry["why"] = _why(rows[-1])
            if invalid_as_failure and not rows[-1].get("stopped"):
                entry["success"] = 0.0
                entry["native_score"] = 0.0
                entry["scored_as_failure"] = True
        runs.setdefault(system, {}).setdefault(p, {})[cell] = entry
    ntasks = {d: sum(dim == d for dim, _ in tasks.values()) for d in scored}
    return {
        "cells": cells,
        "scored": scored,
        "tasks": tasks,
        "ntasks": ntasks,
        "runs": runs,
        "unmatched": unmatched,
        "trial": trial,
        "invalid_as_failure": invalid_as_failure,
    }


def load(manifest_path, episode_paths, invalid_as_failure=False):
    """Read the manifest CSV and the episode CSVs (later files and rows supersede earlier ones)."""

    def rows(path):
        with open(path, newline="") as handle:
            return list(csv.DictReader(handle))

    return build(
        rows(manifest_path),
        [r for path in episode_paths for r in rows(path)],
        invalid_as_failure=invalid_as_failure,
    )


def _wanted(data, tier, include_open):
    return [
        c
        for c, (t, dim, _) in data["cells"].items()
        if t <= _cap(tier, dim) and (include_open or data["scored"][dim])
    ]


def coverage(data, tier, include_open=False):
    """One row per system and pass: expected cells of the tier, valid, invalid (by reason),
    missing, superseded."""
    expected = _wanted(data, tier, include_open)
    rows = []
    for system in sorted(data["runs"]):
        for p, run in sorted(data["runs"][system].items()):
            got = [run[c] for c in expected if c in run]
            reasons = {}
            for g in got:
                if g["why"]:
                    reasons[g["why"]] = reasons.get(g["why"], 0) + 1
            invalid = sum(reasons.values())
            rows.append(
                {
                    "system": system,
                    "pass": p,
                    "expected": len(expected),
                    "valid": len(got) - invalid,
                    "invalid": invalid,
                    "missing": len(expected) - len(got),
                    "superseded": sum(g["superseded"] for g in got),
                    "no_score": sum(g["why"] is None and g["native_score"] is None for g in got),
                    "invalid_reasons": reasons,
                }
            )
    return rows


def _cells(data, systems, tier, metric, passes=None, include_open=False):
    """{cell: [values of systems[0], values of systems[1], ...]} over the passes in which every
    listed system has a valid value; cells without such a pass are absent."""
    out = {}
    for cell in _wanted(data, tier, include_open):
        per = [
            {
                p: run[cell][metric]
                for p, run in data["runs"].get(s, {}).items()
                if (passes is None or p in passes) and cell in run and run[cell][metric] is not None
            }
            for s in systems
        ]
        common = sorted(set(per[0]).intersection(*per[1:]))
        if common:
            out[cell] = [[got[p] for p in common] for got in per]
    return out


def _strata(data, vals, split=None):
    """Group cells for averaging and resampling: one stratum per (dimension, task, variant),
    split further by `tier <= split` when two nested tiers are compared. Returns [(key, [cell,
    ...])]."""
    groups = {}
    for cell, value in vals.items():
        t, dim, variant = data["cells"][cell]
        groups.setdefault(
            (dim, cell[0], variant, split is not None and t <= _cap(split, dim)), []
        ).append(value)
    return list(groups.items())


def _means(strata, k=0):
    return [fmean(fmean(c[k]) for c in cells) for _, cells in strata]


def _roll(data, strata, means):
    """Stratum means -> (benchmark, dimension values, task values). Variant = cell-weighted mean
    of its strata, task = mean of its variants, dimension = mean of its tasks, benchmark = mean
    of the scored dimensions (None when one of them has no task value)."""
    variants = {}
    for ((_, task, variant, _), cells), m in zip(strata, means, strict=False):
        acc = variants.setdefault((task, variant), [0.0, 0])
        acc[0] += len(cells) * m
        acc[1] += len(cells)
    tasks = {}
    for (task, _), (total, n) in variants.items():
        tasks.setdefault(task, []).append(total / n)
    tasks = {task: fmean(v) for task, v in tasks.items()}
    dims = {}
    for task, v in tasks.items():
        dims.setdefault(data["tasks"][task][0], []).append(v)
    dims = {dim: fmean(v) for dim, v in dims.items()}
    scored = [d for d, s in data["scored"].items() if s]
    return (fmean(dims[d] for d in scored) if all(d in dims for d in scored) else None), dims, tasks


def t975(df):
    """Two-sided 95% critical value of Student's t (Cornish-Fisher expansion: within 0.03 of the
    exact value at 3 degrees of freedom and within 0.003 from 5)."""
    if df is None or df <= 0:
        return None
    if df < 3:  # floor, so that the interval errs wide
        return 4.303 if df >= 2 else 12.706
    z = 1.959964
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def _se_df(groups):
    """(SE, degrees of freedom) of the mean over groups of the group means, from the spread
    inside each group: SE = sqrt(sum_g var_g / n_g) / groups, df by Satterthwaite. (None, None)
    if a group has fewer than 2 values."""
    if not groups or min(map(len, groups)) < 2:
        return None, None
    parts = [variance(g) / len(g) for g in groups]
    total = sum(parts)
    df = (
        total**2 / sum(v**2 / (len(g) - 1) for v, g in zip(parts, groups, strict=False))
        if total > 0
        else None
    )
    return math.sqrt(total) / len(groups), df


def _task_diffs(data, x, y):
    by_dim = {d: [] for d, s in data["scored"].items() if s}
    for task in x:
        if task in y and data["tasks"][task][0] in by_dim:
            by_dim[data["tasks"][task][0]].append(x[task] - y[task])
    return list(by_dim.values())


def _se(data, x, y):
    """SE of the difference of two benchmark estimates from the paired per-task differences d_t =
    x_t - y_t of their task values: sqrt(sum_d var(d_t in d) / n_d) / scored dimensions; None if
    a dimension has < 2 tasks. It treats the tasks of a dimension as exchangeable, so it is exact
    when the true difference is zero in every task and errs wide when the true difference is
    uneven across tasks."""
    return _se_df(_task_diffs(data, x, y))[0]


def _t_interval(data, x, y, difference):
    """95% interval difference +/- t x SE from the per-task differences (see _se); None without
    an SE."""
    se, df = _se_df(_task_diffs(data, x, y))
    if se is None or difference is None:
        return None
    half = (t975(df) or 0.0) * se
    return {"lo": difference - half, "hi": difference + half, "df": df}


def estimate(data, system, tier, metric, passes=None, include_open=False):
    """Benchmark estimate, dimension and task values of one system. `cells_used` gives the valid
    cells per task (`cells_expected` in total); tasks in `no_valid_cell` are left out of their
    dimension mean (the estimate is then not the full benchmark), tasks in `one_variant` were
    scored on a single variant. `with_open` is the five-dimension mean."""
    wanted = _wanted(data, tier, include_open)
    strata = _strata(data, _cells(data, [system], tier, metric, passes, include_open))
    bench, dims, task_values = _roll(data, strata, _means(strata))
    used = {task: 0 for task, _ in wanted}
    variants = {}
    for (_, task, variant, _), cells in strata:
        used[task] += len(cells)
        variants.setdefault(task, set()).add(variant)
    scored_as_failure = sum(
        1
        for cell in wanted
        if any(
            cell in run and run[cell].get("scored_as_failure")
            for p, run in data["runs"].get(system, {}).items()
            if passes is None or p in passes
        )
    )
    return {
        "system": system,
        "tier": tier,
        "metric": metric,
        "estimate": bench,
        "dimensions": dims,
        "passes": sorted(p for p in data["runs"].get(system, {}) if passes is None or p in passes),
        "with_open": fmean(dims.values())
        if include_open and len(dims) == len(data["scored"])
        else None,
        "task_values": task_values,
        "cells_used": used,
        "cells_expected": len(wanted),
        "scored_as_failure": scored_as_failure,
        "no_valid_cell": [task for task, n in used.items() if n == 0],
        "one_variant": [t for t, v in variants.items() if len(v) < len(data["tasks"][t][1])],
    }


def components(data, systems, tier, metric, include_open=False):
    """Repeat and layout variance pooled by dimension, from the cells with at least two passes: of
    one system's cell values, or (two systems) of the cell-level differences systems[0] - systems[1]
    on their common passes.

    Per stratum (task; task and variant for Generalization), with s2_c the unbiased variance across
    the n_c passes of cell c (two systems: the sum of both systems' s2_c, i.e. the repeat variance
    of one paired run):
      repeat = mean_c s2_c;   layout = sample variance of the cell means (differences) - mean_c(s2_c
      / n_c),
    the layout term only where the stratum has two or more cells. Task = mean over its variants
    that have the term, dimension = mean over its tasks that have it. Nothing is truncated here:
    a dimension's layout value can be negative by chance, and truncating each one would bias
    their sum upwards; the sums that use them (`_sd`) are truncated at 0 instead. A dimension
    without any layout term gets (sum layout / sum repeat of the scored dimensions that have one,
    not below 0) x its own repeat variance, marked `assumed`."""
    per_task = {}
    for (dim, task, _, _), cells in _strata(
        data, _cells(data, systems, tier, metric, None, include_open)
    ):
        cells = [c for c in cells if len(c[0]) > 1]
        if not cells:
            continue
        repeat = [sum(variance(x) for x in c) for c in cells]
        rep, lay = per_task.setdefault((dim, task), ([], []))
        rep.append(fmean(repeat))
        if len(cells) > 1:
            value = [fmean(c[0]) - (fmean(c[1]) if len(c) > 1 else 0.0) for c in cells]
            lay.append(
                variance(value) - fmean(r / len(c[0]) for r, c in zip(repeat, cells, strict=False))
            )
    pooled = {}
    for (dim, _), (rep, lay) in per_task.items():
        d = pooled.setdefault(dim, ([], []))
        d[0].append(fmean(rep))
        d[1].extend([fmean(lay)] if lay else [])
    out = {}
    for dim, (rep, lay) in pooled.items():
        raw = fmean(lay) if lay else None
        out[dim] = {
            "repeat": fmean(rep),
            "layout": raw,
            "layout_raw": raw,
            "assumed": False,
            "tasks_repeat": len(rep),
            "tasks_layout": len(lay),
        }
    known = [v for d, v in out.items() if data["scored"][d] and v["layout"] is not None]
    if known and sum(v["repeat"] for v in known) > 0:
        ratio = max(0.0, sum(v["layout"] for v in known)) / sum(v["repeat"] for v in known)
        for v in out.values():
            if v["layout"] is None:
                v.update(layout=ratio * v["repeat"], assumed=True)
    return out


def single_run_total(data, systems, tier, metric, include_open=False):
    """Per-cell variance of one run, layout and repeat together, pooled by dimension: of one
    system's cell values, or (two systems) of the cell-level differences systems[0] - systems[1].
    One common pass is enough.

    Per stratum (task; task and variant for Generalization) with two or more cells: the sample
    variance across its cells of their single-pass values, averaged over the passes every cell of
    the stratum has. A task whose variants have one cell each is pooled across its variants
    instead (`pooled_tasks`); that adds half the squared gap between the variants, so it errs
    wide. Task = mean over its strata, dimension = mean over its tasks. Returns {dimension:
    {"total", "tasks", "pooled_tasks"}}."""

    def spread(cells):
        passes = min(len(c[0]) for c in cells)
        return fmean(
            variance([c[0][p] - (c[1][p] if len(c) > 1 else 0.0) for c in cells])
            for p in range(passes)
        )

    by_task = {}
    for (dim, task, _, _), cells in _strata(
        data, _cells(data, systems, tier, metric, None, include_open)
    ):
        by_task.setdefault((dim, task), []).append(cells)
    out = {}
    for (dim, _), strata in by_task.items():
        replicated = [cells for cells in strata if len(cells) > 1]
        lone = [c for cells in strata for c in cells]
        if not replicated and len(lone) < 2:
            continue
        d = out.setdefault(dim, {"values": [], "pooled_tasks": 0})
        d["values"].append(fmean(map(spread, replicated)) if replicated else spread(lone))
        d["pooled_tasks"] += not replicated
    return {
        dim: {
            "total": fmean(d["values"]),
            "tasks": len(d["values"]),
            "pooled_tasks": d["pooled_tasks"],
        }
        for dim, d in out.items()
    }


def _sd_total(data, total, alloc):
    """sqrt(sum_t w_t^2 total_d / divisor(c_d)): the SD of one run (or one paired run) on fresh
    cells."""
    comp = {d: {"repeat": v["total"], "layout": 0.0} for d, v in total.items()}
    return _sd(data, comp, lambda v: v["repeat"], alloc)


def _extrapolated(data, alloc, measured):
    """True when the design takes more cells per task, in some scored dimension, than the cells
    the variances were measured on."""
    return any(_cap(alloc, d) > _cap(measured, d) for d, s in data["scored"].items() if s)


def measured_range(data, systems, tier, metric, passes):
    """{dimension: largest tier of the design in which some cell has `passes` common valid passes
    of the systems}: the cells per task up to which their variances are measured rather than
    extrapolated."""
    out = {d: 0 for d in data["scored"]}
    for cell, values in _cells(data, systems, tier, metric).items():
        if len(values[0]) >= passes:
            t, dim, _ = data["cells"][cell]
            out[dim] = max(out[dim], t)
    return out


def _divisor(data, dim, c):
    """By how much c cells per task divide the per-cell variance of a task value. A task with two
    variants averages its variant means: c cells split ceil(c/2) + floor(c/2) give 1 / (0.25
    (1/n1 + 1/n2)), which is c for even c and less for odd c; with one cell only one variant is
    scored and the gap between the variants is not in the components, so that row understates."""
    two = any(len(variants) > 1 for d, variants in data["tasks"].values() if d == dim)
    if not two or c < 2:
        return float(c)
    return 4.0 / (1.0 / (c - c // 2) + 1.0 / (c // 2))


def _sum(data, comp, term, alloc):
    """sum_d term(components of d) / (tasks in d) / divisor(c_d), signed; None unless every
    scored dimension has both components and at least one cell. Divided by (scored dimensions)^2
    it is sum_t w_t^2 term / divisor."""
    scored = [d for d, s in data["scored"].items() if s]
    if any(d not in comp or comp[d]["layout"] is None or _cap(alloc, d) < 1 for d in scored):
        return None
    return sum(
        term(comp[d]) / data["ntasks"][d] / _divisor(data, d, _cap(alloc, d)) for d in scored
    )


def _sd(data, comp, term, alloc=1):
    """sqrt(sum_t w_t^2 * term(components of t's dimension) / divisor(c_d)), w_t = 1 / (scored
    dimensions x tasks in the dimension), c_d = cells per task of the dimension in `alloc`; the
    sum is truncated at 0."""
    total = _sum(data, comp, term, alloc)
    return None if total is None else math.sqrt(max(0.0, total)) / sum(data["scored"].values())


def _sd_run(data, comp, alloc):
    """SD of one run on fresh cells from the components: sqrt(repeat part + layout part), the
    summed layout part truncated at 0, so that it is never below the fixed-cells SD."""
    rep, lay = (_sum(data, comp, lambda v, k=k: v[k], alloc) for k in ("repeat", "layout"))
    return (
        None
        if rep is None
        else math.sqrt(max(0.0, rep) + max(0.0, lay)) / sum(data["scored"].values())
    )


def _episodes(data, alloc):
    return sum(data["ntasks"][d] * _cap(alloc, d) for d, s in data["scored"].items() if s)


def precision(data, comp, total=None, measured=None):
    """Per design with c_d cells per task: episodes without Open; `sd_run`, the SD of one run's
    benchmark estimate as an estimate of the full benchmark, sqrt(sum_t w_t^2 (layout_d +
    repeat_d) / c_d); `sd_repeat`, the SD of one run on fixed cells, sqrt(sum_t w_t^2 repeat_d /
    c_d); `sd_same_cells`, the SD of the difference between two runs on the same cells, sqrt(2) x
    sd_repeat; and `sd_run_one_pass`, the first of these again from `total` (single_run_total),
    which a system with one pass also has. `extrapolated` marks designs with more cells per task
    than the design `measured` the variances come from."""
    out = []
    for label, alloc in DESIGNS:
        run = _sd_run(data, comp, alloc) if comp else None
        one = _sd_total(data, total, alloc) if total else None
        if run is None and one is None:
            continue
        fixed = None if run is None else _sd(data, comp, lambda v: v["repeat"], alloc)
        if one is not None and fixed is not None:
            one = max(one, fixed)  # two estimators of nested quantities: keep them in order
        out.append(
            {
                "design": label,
                "episodes": _episodes(data, alloc),
                "sd_run": run,
                "sd_repeat": fixed,
                "sd_same_cells": None if fixed is None else math.sqrt(2) * fixed,
                "sd_run_one_pass": one,
                "extrapolated": None if measured is None else _extrapolated(data, alloc, measured),
            }
        )
    return out


def paired(data, a, b, tier, metric):
    """System a minus system b on the cells and passes both have (Open excluded). `se` comes from
    the paired per-task differences (see _se). `components` are those of the cell-level
    differences (layout = variance of the true difference across layouts, repeat = both systems'
    repeat variances added) and need two common passes. `designs` gives, for one run of each
    system on the same fresh cells, the SD of the paired difference as an estimate of the
    full-benchmark difference: `sd` from the single-pass cell differences (single_run_total; one
    common pass is enough), `sd_components` = sqrt(sum_t w_t^2 (layout_d + repeat_d) / c_d) and
    `sd_fixed_cells` (repeat only) where the components exist; and the minimum detectable
    differences 2.8 x SD."""
    vals = _cells(data, [a, b], tier, metric)
    strata = _strata(data, vals)
    (ea, da, ta), (eb, db, tb) = (
        _roll(data, strata, _means(strata, 0)),
        _roll(data, strata, _means(strata, 1)),
    )
    comp = components(data, [a, b], tier, metric)
    total = single_run_total(data, [a, b], tier, metric)
    measured = measured_range(
        data, [a, b], tier, metric, 1
    )  # the first SD column needs one common pass
    designs = []
    for label, alloc in DESIGNS:
        sd = _sd_total(data, total, alloc) if total else None
        both = _sd_run(data, comp, alloc) if comp else None
        if sd is None and both is None:
            continue
        fixed = None if both is None else _sd(data, comp, lambda v: v["repeat"], alloc)
        if sd is not None and fixed is not None:
            sd = max(sd, fixed)  # two estimators of nested quantities: keep them in order
        designs.append(
            {
                "design": label,
                "episodes_per_system": _episodes(data, alloc),
                "sd": sd,
                "mdd": None if sd is None else 2.8 * sd,
                "sd_components": both,
                "sd_fixed_cells": fixed,
                "mdd_fixed_cells": None if fixed is None else 2.8 * fixed,
                "extrapolated": _extrapolated(data, alloc, measured),
            }
        )
    return {
        "a": a,
        "b": b,
        "tier": tier,
        "metric": metric,
        "cells": len(vals),
        "difference": None if ea is None else ea - eb,
        "dimensions": {d: da[d] - db[d] for d in da},
        "se": _se(data, ta, tb),
        "components": comp,
        "total": total,
        "designs": designs,
    }


def bootstrap(
    data, system, tier, metric, other=None, minus_tier=None, passes=None, reps=2000, seed=0
):
    """Percentile 95% interval for the benchmark estimate of `system` at `tier`; with `other`, for
    system minus other on their common cells and passes; with `minus_tier`, for the tier estimate
    minus the minus_tier estimate of the same system (strata are split by membership in the smaller
    tier and one resample feeds both).

    Cells are resampled with replacement within each stratum (task; task and variant for
    Generalization), drawing c - 1 of its c cells so that the replicate variance of a stratum
    mean is the unbiased s2 / c. A task whose variants have one cell each cannot be resampled
    within variant: its cells are resampled across the variants instead (`pooled_tasks`; this
    adds the squared variant gap, so it errs wide). Passes are resampled (p - 1 of p) only in a
    stratum left with a single cell: between-cell spread already contains the repeat noise, and a
    lone cell has no layout replication, so `one_cell` strata contribute repeat noise only and
    `unreplicated` ones (one cell, one pass) nothing."""
    outer, inner, tier_is_inner = (
        _nest(data, tier, minus_tier) if minus_tier else (tier, None, False)
    )
    vals = _cells(data, [system] + ([other] if other else []), outer, metric, passes)
    strata = _strata(data, vals, inner)

    def weights(
        idx,
    ):  # the benchmark is linear in the stratum means: weight of each stratum of `idx`
        part, w = [strata[i] for i in idx], [0.0] * len(strata)
        if _roll(data, part, [0.0] * len(part))[0] is None:
            return None  # a scored dimension has no cell: no benchmark
        for j, i in enumerate(idx):
            w[i] = _roll(data, part, [float(j == k) for k in range(len(idx))])[0]
        return w

    w = weights(range(len(strata)))
    if w and minus_tier:
        part = weights([i for i, (key, _) in enumerate(strata) if key[3]])
        w = part and [(a - b) * (1 if tier_is_inner else -1) for a, b in zip(part, w, strict=False)]
    if not w:
        return None
    signs = (1.0, -1.0) if other else (1.0,)

    def value(cell):
        return sum(s * fmean(x) for s, x in zip(signs, cell, strict=False))

    tasks = {}
    for wi, (key, cells) in zip(w, strata, strict=False):
        tasks.setdefault((key[1], key[3]), []).append((wi, cells))
    draws, const, pooled, lone, flat = (
        [],
        0.0,
        0,
        0,
        0,
    )  # draws: (values to draw from, number of draws) per unit
    for parts in tasks.values():
        if len(parts) > 1 and all(len(cells) == 1 for _, cells in parts):
            pooled += 1
            draws.append(
                ([len(parts) * wi * value(cells[0]) for wi, cells in parts], len(parts) - 1)
            )
            continue
        for wi, cells in parts:
            if len(cells) > 1:
                draws.append(([wi * value(c) for c in cells], len(cells) - 1))
                continue
            lone += 1
            flat += all(len(x) == 1 for x in cells[0])
            for s, x in zip(signs, cells[0], strict=False):
                if len(x) > 1:
                    draws.append(([wi * s * v for v in x], len(x) - 1))
                else:
                    const += wi * s * x[0]
    rng = random.Random(seed)
    out = sorted(const + sum(fmean(rng.choices(u, k=k)) for u, k in draws) for _ in range(reps))
    k = max(0, int(0.025 * (reps + 1)) - 1)
    lo, hi = (out[k], out[-1 - k]) if draws else (None, None)  # nothing replicated: no interval
    return {
        "value": const + sum(fmean(u) for u, _ in draws),
        "lo": lo,
        "hi": hi,
        "reps": reps,
        "strata": len(strata),
        "pooled_tasks": pooled,
        "one_cell": lone,
        "unreplicated": flat,
    }


def report(data, tier, include_open=False, reps=2000, seed=0, checks=None, passes=None):
    """Every number of the report as one JSON-ready dict. `checks` lists the other designs whose
    estimate is compared with the design's (by default tier 1). The comparison uses the per-task
    differences of the two estimates and a t interval: the designs may share cells, and a
    bootstrap of the cells would leave out the layout variance wherever one side has a single
    cell per stratum. When `passes` is given, only those pass numbers enter the report."""
    if passes is not None:
        allowed = set(passes)
        data = dict(
            data,
            runs={
                s: {p: run for p, run in by_pass.items() if p in allowed}
                for s, by_pass in data["runs"].items()
                if any(p in allowed for p in by_pass)
            },
        )
    if checks is None:
        checks = [1] if tier != 1 else []
    scored = [d for d, s in data["scored"].items() if s]
    out = {
        "tier": tier,
        "include_open": include_open,
        "invalid_as_failure": bool(data.get("invalid_as_failure")),
        "passes_filter": sorted(set(passes)) if passes is not None else None,
        "unmatched_episode_rows": data["unmatched"],
        "trial_episode_rows": data.get("trial", 0),
        "dimensions": scored + [d for d in data["scored"] if include_open and d not in scored],
        "coverage": coverage(data, tier, include_open),
        "estimates": [],
        "components": [],
        "precision": [],
        "paired": [],
        "tier_check": [],
    }
    systems = sorted(data["runs"])
    for metric in METRICS:
        for s in systems:
            e = estimate(data, s, tier, metric, None, include_open)
            e["interval"] = bootstrap(data, s, tier, metric, reps=reps, seed=seed)
            out["estimates"].append(e)
            comp = components(data, [s], tier, metric, include_open)
            total = single_run_total(data, [s], tier, metric, include_open)
            if comp:
                out["components"].append({"system": s, "metric": metric, "dimensions": comp})
            rows = precision(
                data, comp, total, measured_range(data, [s], tier, metric, 2 if comp else 1)
            )
            if rows:
                out["precision"].append({"system": s, "metric": metric, "designs": rows})
            main = e if not include_open else estimate(data, s, tier, metric)
            for small in checks:
                low = estimate(data, s, small, metric)
                if low["cells_used"] == main["cells_used"]:
                    # the system has no cell in one design that is not in the other
                    continue
                if None not in (low["estimate"], main["estimate"]):
                    diff = low["estimate"] - main["estimate"]
                    out["tier_check"].append(
                        {
                            "system": s,
                            "metric": metric,
                            "small": small,
                            "small_estimate": low["estimate"],
                            "small_cells": sum(low["cells_used"].values()),
                            "tier": main["estimate"],
                            "difference": diff,
                            "se": _se(data, low["task_values"], main["task_values"]),
                            "interval": _t_interval(
                                data, low["task_values"], main["task_values"], diff
                            ),
                        }
                    )
        for i, a in enumerate(systems):
            for b in systems[i + 1 :]:
                out["paired"].append(
                    dict(
                        paired(data, a, b, tier, metric),
                        interval=bootstrap(data, a, tier, metric, other=b, reps=reps, seed=seed),
                    )
                )
    return out


def _fmt(x):
    return "n/a" if x is None else f"{x:.1f}" if isinstance(x, float) else str(x)


def _span(interval):
    return (
        "n/a"
        if interval is None or interval["lo"] is None
        else f"{interval['lo']:.1f} to {interval['hi']:.1f}"
    )


def _table(title, header, rows):
    print(
        f"\n### {title}\n\n"
        + ("| " + " | ".join(header) + " |\n|" + "---|" * len(header) if rows else "(no rows)")
    )
    for row in rows:
        print("| " + " | ".join(_fmt(x) for x in row) + " |")


def _notes(interval, extra=()):
    notes = list(extra)
    if interval and interval.get("pooled_tasks"):
        notes.append(
            f"{interval['pooled_tasks']} tasks with one cell per variant resampled across variants"
        )
    if interval and interval.get("one_cell"):
        notes.append(
            f"{interval['one_cell']}/{interval['strata']} strata have one cell: no layout variance "
            "in the "
            f"interval for them ({interval['unreplicated']} with one pass add nothing)"
        )
    return "; ".join(notes)


def print_report(out):
    dims, tier = out["dimensions"], out["tier"]
    print(
        f"## Subset statistics, design {tier}"
        + (", Open included" if out["include_open"] else ", without Open")
        + (", invalid scored as 0" if out.get("invalid_as_failure") else "")
        + (
            f", passes {','.join(map(str, out['passes_filter']))}"
            if out.get("passes_filter")
            else ""
        )
        + "\n\nScale 0-100. Episode rows not in the manifest (ignored): "
        f"{out['unmatched_episode_rows']}; "
        f"trial rows (ignored): {out['trial_episode_rows']}."
    )
    _table(
        "Coverage",
        [
            "system",
            "pass",
            "expected",
            "valid",
            "invalid",
            "missing",
            "superseded",
            "valid w/o score",
            "invalid by reason",
        ],
        [
            [
                c["system"],
                c["pass"],
                c["expected"],
                c["valid"],
                c["invalid"],
                c["missing"],
                c["superseded"],
                c["no_score"],
                ", ".join(f"{k}: {v}" for k, v in sorted(c["invalid_reasons"].items())),
            ]
            for c in out["coverage"]
        ],
    )
    _table(
        "Benchmark estimate (Avg. w/o Open) with bootstrap 95% interval",
        ["system", "metric", "passes", "estimate", "95% interval", *dims]
        + (["five-dimension mean"] if out["include_open"] else [])
        + ["cells used / expected", "notes"],
        [
            [
                e["system"],
                e["metric"],
                ",".join(map(str, e["passes"])),
                e["estimate"],
                _span(e["interval"]),
                *[e["dimensions"].get(d) for d in dims],
                *([e["with_open"]] if out["include_open"] else []),
                f"{sum(e['cells_used'].values())} / {e['cells_expected']}",
                _notes(
                    e["interval"],
                    (
                        [
                            f"NO VALID CELL for {len(e['no_valid_cell'])} tasks, left out: "
                            + ", ".join(e["no_valid_cell"][:4])
                            + (", ..." if len(e["no_valid_cell"]) > 4 else "")
                        ]
                        if e["no_valid_cell"]
                        else []
                    )
                    + (
                        [f"{len(e['one_variant'])} tasks scored on one variant only"]
                        if e["one_variant"]
                        else []
                    )
                    + (
                        [f"{e['scored_as_failure']} invalid cells scored as 0"]
                        if e.get("scored_as_failure")
                        else []
                    ),
                ),
            ]
            for e in out["estimates"]
        ],
    )
    _table(
        "Variance components by dimension (points squared; systems with two or more passes on a "
        "cell)",
        ["system", "metric", "dimension", "repeat", "layout", "tasks (repeat / layout)", "notes"],
        [
            [
                c["system"],
                c["metric"],
                d,
                v["repeat"],
                v["layout"],
                f"{v['tasks_repeat']} / {v['tasks_layout']}",
                "assumed from the other dimensions' layout:repeat ratio"
                if v["assumed"]
                else "negative by chance; kept as is, the sums over dimensions are truncated at 0"
                if (v["layout_raw"] or 0) < 0
                else "",
            ]
            for c in out["components"]
            for d, v in c["dimensions"].items()
        ],
    )

    def basis(row):
        return "extrapolated" if row["extrapolated"] else "measured range"

    _table(
        "Precision by design (points)",
        [
            "system",
            "metric",
            "design",
            "episodes w/o Open",
            "SD of one run as an estimate of the full benchmark",
            "SD of one run on fixed cells",
            "SD of run minus run, same cells",
            "SD of one run as an estimate of the full benchmark, from one pass",
            "basis",
        ],
        [
            [
                p["system"],
                p["metric"],
                r["design"],
                r["episodes"],
                r["sd_run"],
                r["sd_repeat"],
                r["sd_same_cells"],
                r["sd_run_one_pass"],
                basis(r),
            ]
            for p in out["precision"]
            for r in p["designs"]
        ],
    )
    _table(
        "Paired comparisons on common cells and passes",
        [
            "a minus b",
            "metric",
            "cells",
            "difference",
            "SE (per-task differences; errs wide)",
            "95% interval (bootstrap)",
            "layout variance of the difference by dimension (* assumed)",
            "notes",
        ],
        [
            [
                f"{p['a']} - {p['b']}",
                p["metric"],
                p["cells"],
                p["difference"],
                p["se"],
                _span(p["interval"]),
                ", ".join(
                    f"{d} {v['layout']:.1f}{'*' if v['assumed'] else ''}"
                    for d, v in p["components"].items()
                    if v["layout"] is not None
                ),
                _notes(p["interval"]),
            ]
            for p in out["paired"]
        ],
    )
    _table(
        "Single-run paired difference by design (points; MDD = 2.8 x SD)",
        [
            "a minus b",
            "metric",
            "design",
            "episodes per system",
            "SD (full-benchmark difference; from one-pass cell differences)",
            "MDD",
            "the same SD from the variance components",
            "SD on fixed cells",
            "MDD on fixed cells",
            "basis",
        ],
        [
            [
                f"{p['a']} - {p['b']}",
                p["metric"],
                r["design"],
                r["episodes_per_system"],
                r["sd"],
                r["mdd"],
                r["sd_components"],
                r["sd_fixed_cells"],
                r["mdd_fixed_cells"],
                basis(r),
            ]
            for p in out["paired"]
            for r in p["designs"]
        ],
    )
    _table(
        f"Other design minus design {tier} (per-task differences, t interval)",
        [
            "system",
            "metric",
            "other design",
            "its cells",
            "its estimate",
            f"design {tier}",
            "difference",
            "SE (per-task differences)",
            "95% interval",
        ],
        [
            [
                t["system"],
                t["metric"],
                str(t["small"]),
                t["small_cells"],
                t["small_estimate"],
                t["tier"],
                t["difference"],
                t["se"],
                _span(t["interval"]),
            ]
            for t in out["tier_check"]
        ],
    )


# ---- self-check on synthetic data with known truth ----


def _demo_manifest(pairs):
    """Manifest rows with the RoboDojo shape: 42 tasks in 5 dimensions, `pairs` slot pairs, tier
    2m = first m pairs."""
    rows = []
    shape = (
        ("generalization", 12, 1),
        ("open", 8, 0),
        ("precision", 8, 1),
        ("long_horizon", 8, 1),
        ("memory", 6, 1),
    )
    for dim, n, scored in shape:
        for i in range(n):
            for m in range(pairs):
                for high in (0, 1):
                    rows.append(
                        {
                            "tier": 1 if m == 0 and high == i % 2 else 2 * m + 2,
                            "dimension": dim,
                            "task": f"{dim}_{i}",
                            "rollout_index": 2 * m + high,
                            "task_weight": scored / (4 * n),
                            "variant": "random" if high and dim == "generalization" else "standard",
                        }
                    )
    return rows


def _demo_truth(rng):
    """Per (task, variant): mean success probability of systems a and b and the between-layout
    spread."""
    truth = {}
    for row in _demo_manifest(1):
        if row["variant"] == "random":  # harder than the standard variant of the same task
            base = truth[row["task"], "standard"]
            truth[row["task"], "random"] = dict(base, a=base["a"] - 0.15, b=base["b"] - 0.15)
        else:
            a = rng.uniform(0.25, 0.8)
            truth[row["task"], "standard"] = {
                "a": a,
                "b": a + rng.uniform(-0.05, 0.2),
                "sd": rng.uniform(0.1, 0.25),
            }
    return truth


def _demo_q(rng, t):
    """One layout: success probabilities of a and b (layout effects correlated 0.6), clipped to
    [0, 1]."""
    z, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
    return {
        "a": min(1.0, max(0.0, t["a"] + t["sd"] * z)),
        "b": min(1.0, max(0.0, t["b"] + t["sd"] * (0.6 * z + 0.8 * z2))),
    }


def _demo_rows(rng, truth, manifest, tier, passes, systems="ab"):
    """Episode rows for a fresh draw of layouts: Bernoulli repeats, partial credit 0 / 0.25 / 0.5
    on failures."""
    rows = []
    for c in manifest:
        if c["tier"] <= tier:
            q = _demo_q(rng, truth[c["task"], c["variant"]])
            for s in systems:
                for p in range(1, passes + 1):
                    ok = rng.random() < q[s]
                    rows.append(
                        {
                            "system": s,
                            "task": c["task"],
                            "slot": c["rollout_index"],
                            "pass": p,
                            "state": "finished",
                            "validity": "VALID",
                            "invalid_reason": "",
                            "success": int(ok),
                            "native_score": 1.0 if ok else rng.choice((0.0, 0.25, 0.5)),
                        }
                    )
    return rows


def _demo_dims(truth, rng, pick, n=4000):
    """True dimension values of pick(layout draws of one (task, variant)) on the 0-100 scale, by
    simulation."""
    tasks = {}
    for (task, _), t in truth.items():
        tasks.setdefault(task, []).append(pick([_demo_q(rng, t) for _ in range(n)]))
    dims = {}
    for task, v in tasks.items():
        dims.setdefault(task.rsplit("_", 1)[0], []).append(fmean(v))
    return {d: fmean(v) for d, v in dims.items()}


def self_check():
    rng = random.Random(676)
    truth = _demo_truth(rng)

    def scored(dims):
        return fmean(v for d, v in dims.items() if d != "open")

    mean = {
        s: scored(_demo_dims(truth, rng, lambda qs, s=s: 100 * fmean(q[s] for q in qs)))
        for s in "ab"
    }
    layout = {
        s: _demo_dims(truth, rng, lambda qs, s=s: 1e4 * pvariance([q[s] for q in qs])) for s in "ab"
    }
    repeat = {
        s: _demo_dims(truth, rng, lambda qs, s=s: 1e4 * fmean(q[s] * (1 - q[s]) for q in qs))
        for s in "ab"
    }
    layout_diff = _demo_dims(truth, rng, lambda qs: 1e4 * pvariance([q["b"] - q["a"] for q in qs]))
    true_comp = {d: {"layout": layout["a"][d], "repeat": repeat["a"][d]} for d in layout["a"]}
    true_pair = {
        d: {"layout": layout_diff[d], "repeat": repeat["a"][d] + repeat["b"][d]}
        for d in layout_diff
    }
    results = []

    def check(name, ok, text):
        results.append(ok)
        print(("PASS " if ok else "FAIL ") + name + ": " + text)

    # 1. many layouts and passes: estimate and components recover the truth
    big = _demo_manifest(200)
    data = build(big, _demo_rows(rng, truth, big, 400, 6))
    est, score = (estimate(data, "a", 400, m)["estimate"] for m in METRICS)
    comp = components(data, ["a"], 400, "success")
    worst = {
        part: max(abs(comp[d][part] / true_comp[d][part] - 1) for d in comp)
        for part in ("repeat", "layout")
    }
    check(
        "large panel (400 layouts x 6 passes per task)",
        abs(est - mean["a"]) <= 1
        and abs(score - 25 - 0.75 * mean["a"]) <= 1
        and max(worst.values()) <= 0.2,
        f"success {est:.2f} vs truth {mean['a']:.2f}, native_score {score:.2f} vs "
        f"{25 + 0.75 * mean['a']:.2f} "
        "(limit 1 point); worst dimension error of the pooled variances: repeat "
        f"{100 * worst['repeat']:.1f}%, "
        f"layout {100 * worst['layout']:.1f}% (limit 20%)",
    )
    big_pair = paired(data, "b", "a", 400, "success")

    # 2 and 3. 300 tier-2 panels of two passes: pass 1 alone is "one run"
    small = _demo_manifest(5)
    shape = build(small, [])
    gap = mean["b"] - mean["a"]
    run, diff, single, both, se, cover = [], [], [], [], [], [0, 0, 0]
    for i in range(300):
        panel = build(small, _demo_rows(rng, truth, small, 2, 2))
        first, second = (estimate(panel, "a", 2, "success", [p])["estimate"] for p in (1, 2))
        run.append(first)
        diff.append(first - second)
        single.append(estimate(panel, "b", 2, "success", [1])["estimate"] - first)
        pair = paired(panel, "b", "a", 2, "success")
        both.append(pair["difference"])
        se.append(pair["se"])
        boots = [
            bootstrap(panel, "a", 2, "success", passes=[1], reps=200, seed=i),
            bootstrap(panel, "a", 2, "success", reps=200, seed=i),
            bootstrap(panel, "b", 2, "success", other="a", reps=200, seed=i),
        ]
        for j, (b, target) in enumerate(zip(boots, (mean["a"], mean["a"], gap), strict=False)):
            cover[j] += b["lo"] <= target <= b["hi"]
    predicted = precision(shape, true_comp)[1]
    check(
        "SD of one tier-2 run",
        abs(stdev(run) / predicted["sd_run"] - 1) <= 0.15,
        f"simulated {stdev(run):.2f} vs predicted from true components {predicted['sd_run']:.2f} "
        "(limit 15%)",
    )
    check(
        "SD of run minus run on the same cells",
        abs(stdev(diff) / predicted["sd_same_cells"] - 1) <= 0.15,
        f"simulated {stdev(diff):.2f} vs predicted {predicted['sd_same_cells']:.2f} (limit 15%)",
    )
    check(
        "bootstrap interval coverage of the truth",
        all(270 <= c <= 297 for c in cover),
        f"estimate from one pass {cover[0] / 3:.1f}%, from two passes {cover[1] / 3:.1f}%, paired "
        "difference "
        f"{cover[2] / 3:.1f}% of 300 panels (limits 90-99%)",
    )
    bias, limit = fmean(both) - gap, 3 * stdev(both) / math.sqrt(len(both))
    check(
        "paired difference unbiased",
        abs(bias) <= limit,
        f"mean of 300 panels {fmean(both):.2f} vs truth {gap:.2f} (bias {bias:+.2f}, limit 3 SE = "
        f"{limit:.2f}); "
        f"large panel {big_pair['difference']:.2f}",
    )
    check(
        "SE of the paired difference",
        abs(fmean(se) / stdev(both) - 1) <= 0.2,
        f"mean reported SE {fmean(se):.2f} vs simulated SD {stdev(both):.2f} (limit 20%)",
    )
    sd_pair, sd_true = big_pair["designs"][1]["sd"], precision(shape, true_pair)[1]["sd_run"]
    check(
        "SD of a single-run paired difference at tier 2",
        abs(sd_pair / stdev(single) - 1) <= 0.2,
        f"simulated {stdev(single):.2f} vs predicted from estimated components {sd_pair:.2f} "
        "(limit 20%); "
        f"from true components {sd_true:.2f}",
    )
    lay, lay_true = (
        _sd(shape, c, lambda v: v["layout"]) ** 2 for c in (big_pair["components"], true_pair)
    )
    check(
        "layout variance of the paired difference (large panel)",
        abs(lay / lay_true - 1) <= 0.2,
        f"sum_t w_t^2 layout_d = {lay:.2f} vs truth {lay_true:.2f} (limit 20%)",
    )

    # the last panel: rules that an average over panels would not reveal
    comp, low, two = (
        components(panel, ["a"], 2, "success"),
        estimate(panel, "a", 1, "success"),
        boots[1],
    )
    rest = [v for d, v in comp.items() if d != "generalization"]
    fill = (
        sum(v["layout"] for v in rest)
        / sum(v["repeat"] for v in rest)
        * comp["generalization"]["repeat"]
    )
    step = bootstrap(panel, "a", 1, "success", minus_tier=2, reps=200)
    check(
        "tier rules on one tier-2 panel",
        comp["generalization"]["assumed"]
        and abs(comp["generalization"]["layout"] - fill) < 1e-9
        and not any(v["assumed"] for v in rest)
        and len(low["one_variant"]) == 12
        and two["pooled_tasks"] == 12
        and abs(two["value"] - estimate(panel, "a", 2, "success")["estimate"]) < 1e-9
        and abs(step["value"] - (low["estimate"] - two["value"])) < 1e-9
        and step["one_cell"] == 68,
        f"Generalization layout variance assumed {comp['generalization']['layout']:.1f} = ratio of "
        "the other three x "
        f"its repeat variance; tier 1 scores {len(low['one_variant'])} tasks on one variant; "
        "bootstrap point values "
        f"equal the estimates (tier 1 minus tier 2 = {step['value']:+.2f})",
    )

    # 4. invalid and missing cells are reported and never counted as failures
    clean = _demo_rows(rng, truth, small, 2, 2, "a")
    broken = {
        ("precision_0", 0): {"validity": "INVALID", "invalid_reason": "sim_crash", "success": 0},
        ("precision_0", 1): {"state": "no_episode_record", "validity": "", "success": ""},
        ("memory_0", 0): None,
    }

    def variant(mode):
        rows = []
        for r in clean:
            cell = (r["task"], r["slot"])
            if cell in broken and r["pass"] == 2:
                r = dict(r, success=1, native_score=1.0)
            if cell in broken and r["pass"] == 1:
                if mode == "failed":
                    rows.append(dict(r, success=0, native_score=0.0))
                elif mode == "dirty" and broken[cell]:
                    rows.append(dict(r, **broken[cell]))
                continue
            rows.append(r)
            if (
                mode == "dirty" and cell == ("memory_1", 0) and r["pass"] == 1
            ):  # a failed rerun after the valid row
                rows.append(dict(r, state="running", validity="", success=""))
        return build(small, rows)

    dirty, dropped, failed = variant("dirty"), variant("dropped"), variant("failed")
    cov = coverage(dirty, 2)[0]
    e, first = estimate(dirty, "a", 2, "success"), estimate(dirty, "a", 2, "success", [1])
    reference = estimate(dropped, "a", 2, "success")["estimate"]
    as_failures = estimate(failed, "a", 2, "success")["estimate"]
    check(
        "invalid and missing cells",
        (cov["expected"], cov["valid"], cov["invalid"], cov["missing"], cov["superseded"])
        == (68, 65, 2, 1, 1)
        and cov["invalid_reasons"] == {"sim_crash": 1, "no_episode_record": 1}
        and abs(e["estimate"] - reference) < 1e-9
        and as_failures < e["estimate"] - 1
        and first["no_valid_cell"] == ["precision_0"]
        and first["cells_used"]["memory_0"] == 1,
        f"pass 1 coverage: expected {cov['expected']}, valid {cov['valid']}, invalid "
        f"{cov['invalid']} "
        f"{cov['invalid_reasons']}, missing {cov['missing']}, superseded {cov['superseded']}; "
        "estimate "
        f"{e['estimate']:.2f} = {reference:.2f} without those episodes (as failures it would be "
        f"{as_failures:.2f}); "
        f"pass 1 alone flags no valid cell for {first['no_valid_cell']}",
    )
    for name, ok, text in _hand_checks():
        check(name, ok, text)
    return all(results)


def _hand_checks():
    """Small cases worked out by hand; each fails if one aggregation or variance rule is replaced
    by a plausible wrong one (flat task mean, pooled Generalization cells, a wrong design cap, no
    layout variance, a stopped episode counted)."""
    # 2 Generalization, 3 Precision, 2 Long-Horizon, 2 Memory tasks and 1 Open task; tiers 1-4 on
    # slots
    # 22, 41, 20, 26 (for Generalization: standard, random, standard, random).
    shape = (
        ("generalization", 2, 1),
        ("precision", 3, 1),
        ("long_horizon", 2, 1),
        ("memory", 2, 1),
        ("open", 1, 0),
    )
    slots = {1: 22, 2: 41, 3: 20, 4: 26}
    manifest = [
        {
            "tier": t,
            "dimension": d,
            "task": f"{d}{i}",
            "rollout_index": slot,
            "task_weight": w,
            "variant": "random" if d == "generalization" and slot >= 25 else "standard",
        }
        for d, n, w in shape
        for i in range(n)
        for t, slot in slots.items()
    ]
    value = {
        "generalization": {1: 100, 2: 0, 3: 100, 4: 0},
        "precision": {1: 0, 2: 0, 3: 100, 4: 0},
        "long_horizon": {1: 0, 2: 0, 3: 100, 4: 0},
        "memory": {1: 0, 2: 0, 3: 100, 4: 100},
        "open": {1: 100, 2: 100, 3: 100, 4: 100},
    }

    def row(d, i, t, p=1, **extra):
        return dict(
            {
                "system": "h",
                "task": f"{d}{i}",
                "slot": slots[t],
                "pass": p,
                "state": "finished",
                "validity": "VALID",
                "invalid_reason": "",
                "success": int(value[d][t] > 0),
                "native_score": value[d][t] / 100,
            },
            **extra,
        )

    rows = [row(d, i, t) for d, n, _ in shape for i in range(n) for t in slots]
    data = build(manifest, rows)
    est = {
        k: estimate(data, "h", design, "native_score")["estimate"]
        for k, design in (("1", 1), ("2", 2), ("3", 3), ("4", 4), ("balanced", dict(BALANCED)))
    }
    want = {"1": 25.0, "2": 12.5, "3": 37.5, "4": 37.5, "balanced": 125 / 3}
    out = [
        (
            "hand case: aggregation",
            all(abs(est[k] - want[k]) < 1e-9 for k in want)
            and _episodes(data, dict(BALANCED)) == 27
            and len(_wanted(data, dict(BALANCED), False)) == 27
            and len(_wanted(data, dict(BALANCED), True)) == 27
            and len(_wanted(data, 2, True)) == 20,
            "estimates "
            + ", ".join(f"{k}: {est[k]:.2f}" for k in want)
            + " (a flat task mean gives 11.11 at 2 per "
            "task, pooled Generalization cells 41.67 at 3 per task, 4 cells everywhere 37.50 for "
            "balanced)",
        )
    ]
    # Variance of a design from given components: layout 300 and repeat 100 in every dimension.
    comp = {d: {"repeat": 100.0, "layout": 300.0} for d, _, w in shape if w}
    two = next(r for r in precision(data, comp, None, 2) if r["design"] == "2 per task")
    three = next(r for r in precision(data, comp, None, 2) if r["design"] == "3 per task")
    tasks = 1 / 2 + 1 / 3 + 1 / 2 + 1 / 2
    out.append(
        (
            "hand case: precision of a design",
            abs(two["sd_run"] - math.sqrt(400 / 2 * tasks) / 4) < 1e-9
            and abs(two["sd_run"] / two["sd_repeat"] - 2) < 1e-9
            and abs(two["sd_same_cells"] - math.sqrt(2) * two["sd_repeat"]) < 1e-9
            and abs(
                three["sd_repeat"]
                - math.sqrt(100 * (1 / (2 * 8 / 3) + (1 / 3 + 1 / 2 + 1 / 2) / 3)) / 4
            )
            < 1e-9
            and two["extrapolated"] is False
            and three["extrapolated"] is True,
            f"2 per task: SD of one run {two['sd_run']:.3f} = 2 x SD on fixed cells "
            f"{two['sd_repeat']:.3f}; 3 per "
            f"task (a Generalization task splits 2 + 1): {three['sd_repeat']:.3f}, marked "
            "extrapolated",
        )
    )
    # A negative layout estimate in one dimension enters the sum as it is; only the sum is
    # truncated.
    mixed = {
        d: {"repeat": 100.0, "layout": (-150.0 if d == "generalization" else 100.0)} for d in comp
    }
    low = {d: {"repeat": 0.0, "layout": -50.0} for d in comp}
    sd_mixed = _sd(data, mixed, lambda v: v["layout"] + v["repeat"], 2)
    # Two cells whose two passes are 0 and 100: equal cell means, so the layout estimate is 0 - 5000
    # / 2.
    flip = build(
        manifest,
        [
            dict(row("memory", i, t, p), native_score=p - 1)
            for i in range(2)
            for t in (1, 2)
            for p in (1, 2)
        ],
    )
    measured = components(flip, ["h"], 2, "native_score")["memory"]
    out.append(
        (
            "hand case: negative layout estimates",
            abs(sd_mixed - math.sqrt((-50 / 2 + 200 / 3 + 200 / 2 + 200 / 2) / 2) / 4) < 1e-9
            and _sd(data, low, lambda v: v["layout"] + v["repeat"], 2) == 0.0
            and measured["repeat"] == 5000.0
            and measured["layout"] == -2500.0,
            f"SD {sd_mixed:.3f} with -150 kept in the sum; an all-negative sum gives 0; a measured "
            "layout "
            f"variance of {measured['layout']:.0f} stays negative",
        )
    )
    # One pass is enough for the variance of one run on fresh cells.
    tot2, tot4 = (single_run_total(data, ["h"], k, "native_score") for k in (2, 4))
    out.append(
        (
            "hand case: variance of one run from one pass",
            tot2["generalization"] == {"total": 5000.0, "tasks": 2, "pooled_tasks": 2}
            and tot2["memory"]["total"] == 0.0
            and tot4["generalization"]["total"] == 0.0
            and tot4["generalization"]["pooled_tasks"] == 0
            and abs(tot4["precision"]["total"] - 2500) < 1e-9
            and abs(tot4["memory"]["total"] - 10000 / 3) < 1e-9
            and abs(_sd_total(data, tot2, 2) - math.sqrt(5000 / 2 / 2) / 4) < 1e-9,
            "2 per task: Generalization pooled across variants "
            f"{tot2['generalization']['total']:.0f}; 4 per task: "
            f"Precision {tot4['precision']['total']:.0f}, Memory {tot4['memory']['total']:.0f}",
        )
    )
    # A design with per-dimension cells is compared with tiers although the manifest has an Open
    # dimension.
    rep = report(data, dict(BALANCED), reps=50, checks=[1, 2])
    chk = {c["small"]: c for c in rep["tier_check"] if c["metric"] == "native_score"}
    se, df = _se_df([[1.0, 3.0], [2.0, 2.0, 5.0]])
    out.append(
        (
            "hand case: design checks and t interval",
            _nest(data, 1, dict(BALANCED)) == (dict(BALANCED), 1, True)
            and set(chk) == {1, 2}
            and abs(chk[1]["difference"] - (25 - 125 / 3)) < 1e-9
            and abs(chk[2]["difference"] - (12.5 - 125 / 3)) < 1e-9
            and chk[1]["interval"] is not None
            and abs(se - math.sqrt(2) / 2) < 1e-9
            and abs(df - 8 / 3) < 1e-9
            and abs(t975(10) - 2.228) < 0.002
            and abs(t975(30) - 2.042) < 0.002,
            f"tier 1 minus balanced {chk[1]['difference']:.2f}, tier 2 minus balanced "
            f"{chk[2]['difference']:.2f}; "
            f"SE {se:.4f} with {df:.2f} degrees of freedom",
        )
    )
    # Two systems with one pass each: the paired SD comes from the cell differences, not from the
    # components.
    other = [dict(r, system="k", native_score=0.0, success=0) for r in rows]
    pair = paired(build(manifest, rows + other), "h", "k", 2, "native_score")
    by = {r["design"]: r for r in pair["designs"]}
    out.append(
        (
            "hand case: paired difference with one pass each",
            abs(pair["difference"] - 12.5) < 1e-9
            and not pair["components"]
            and abs(by["2 per task"]["sd"] - math.sqrt(5000 / 2 / 2) / 4) < 1e-9
            and abs(by["2 per task"]["mdd"] - 2.8 * by["2 per task"]["sd"]) < 1e-9
            and by["2 per task"]["sd_components"] is None
            and by["2 per task"]["sd_fixed_cells"] is None
            and by["2 per task"]["extrapolated"] is False
            and by["3 per task"]["extrapolated"] is True
            and abs(by["4 per task"]["sd"] - math.sqrt(5000 / 2 / 4) / 4) < 1e-9,
            f"difference {pair['difference']:.1f}, SD at 2 per task {by['2 per task']['sd']:.3f} "
            "from single-pass "
            "cell differences; nothing from the components, which need two passes",
        )
    )
    # The design-check interval is difference +/- t x SE with Satterthwaite degrees of freedom: only
    # the three
    # Precision tasks differ here, so df = 2 and t = 4.303, not 1.96.
    uneven = build(
        manifest,
        [
            dict(r, native_score=0.0)
            if r["task"] in ("precision1", "precision2") and r["slot"] == 20
            else r
            for r in rows
        ],
    )
    low2, bal = (estimate(uneven, "h", d, "native_score") for d in (2, dict(BALANCED)))
    span = _t_interval(
        uneven, low2["task_values"], bal["task_values"], low2["estimate"] - bal["estimate"]
    )
    se_u = _se(uneven, low2["task_values"], bal["task_values"])
    fixed_only = {d: {"repeat": 100.0, "layout": -50.0} for d in comp}
    out.append(
        (
            "hand case: t interval and ordered totals",
            abs(low2["estimate"] - bal["estimate"] + 425 / 18) < 1e-9
            and abs(se_u - math.sqrt(1e4 / 27 / 3) / 4) < 1e-9
            and abs(span["df"] - 2) < 1e-9
            and abs((span["hi"] - span["lo"]) / 2 - 4.303 * se_u) < 1e-9
            and t975(1.9) == 12.706
            and t975(2.9) == 4.303
            and _sd_run(data, fixed_only, 2) == _sd(data, fixed_only, lambda v: v["repeat"], 2)
            and precision(data, fixed_only, tot4, 2)[1]["sd_run_one_pass"]
            >= precision(data, fixed_only, tot4, 2)[1]["sd_repeat"],
            f"tier 2 minus balanced {low2['estimate'] - bal['estimate']:.2f} +/- "
            f"{(span['hi'] - span['lo']) / 2:.2f} "
            f"(SE {se_u:.3f}, 2 degrees of freedom); a negative layout sum leaves the SD of one "
            "run at the "
            "fixed-cells value",
        )
    )
    # A stopped episode is never a result; its valid rerun is; trial rows never enter.
    cell = ("memory0", 22)
    stopped = build(manifest, rows + [row("memory", 0, 1, stopped="signal", native_score=1.0)])
    rerun = build(
        manifest, [row("memory", 0, 1, stopped="watchdog", native_score=1.0), row("memory", 0, 1)]
    )
    alone = build(manifest, [row("memory", 0, 1, stopped="signal")])
    trial = build(
        manifest,
        rows
        + [
            row("memory", 0, 1, role="trial", native_score=1.0),
            row("memory", 0, 1, batch="probe1", native_score=1.0),
            row("memory", 0, 1, batch="smoke-gpt", native_score=1.0),
        ],
    )
    out.append(
        (
            "hand case: stopped and trial episodes",
            stopped["runs"]["h"][1][cell]["native_score"] == 0.0
            and rerun["runs"]["h"][1][cell]["native_score"] == 0.0
            and rerun["runs"]["h"][1][cell]["superseded"] == 1
            and alone["runs"]["h"][1][cell]["native_score"] is None
            and "stopped" in alone["runs"]["h"][1][cell]["why"]
            and trial["trial"] == 3
            and trial["runs"]["h"][1][cell]["native_score"] == 0.0
            and trial["runs"]["h"][1][cell]["superseded"] == 0,
            "a stopped row never replaces or becomes a result; a trial row is ignored",
        )
    )
    # Fixed-denominator scoring: invalid non-stopped episodes count as 0 in estimate() and paired()
    # while staying invalid in coverage(); stopped episodes remain excluded even under the flag.
    crashed = [
        dict(r, system="k", state="no_episode_record", validity="", success="", native_score="")
        if r["task"] == "memory0" and r["slot"] == 22
        else dict(r, system="k", stopped="signal", success=0, native_score=0.0)
        if r["task"] == "memory1" and r["slot"] == 22
        else dict(r, system="k", success=1, native_score=1.0)
        for r in rows
    ]
    fixed = build(manifest, rows + crashed, invalid_as_failure=True)
    est_k = estimate(fixed, "k", 2, "success")
    pair_hk = paired(fixed, "h", "k", 2, "success")
    cov_k = next(c for c in coverage(fixed, 2) if c["system"] == "k")
    # Pass filtering restricts multi-pass systems to the selected pass(es).
    two_pass = build(
        manifest, rows + [dict(r, **{"pass": 2, "success": 1, "native_score": 1.0}) for r in rows]
    )
    rep_p1 = report(two_pass, 2, reps=50, checks=[], passes=[1])
    out.append(
        (
            "hand case: invalid-as-failure and pass filter",
            est_k["scored_as_failure"] == 1
            and cov_k["invalid"] == 2
            and fixed["runs"]["k"][1][("memory1", 22)]["success"] is None
            and abs(est_k["task_values"]["memory0"] - 50.0) < 1e-9
            and pair_hk["cells"] == 17
            and rep_p1["estimates"][0]["passes"] == [1]
            and abs(
                rep_p1["estimates"][0]["estimate"] - estimate(data, "h", 2, "success")["estimate"]
            )
            < 1e-9,
            "invalid cells score 0 without shrinking denominators; --passes locks the pass set",
        )
    )
    return out


def parse_design(text):
    """ "3" -> 3 cells per task; "balanced" -> BALANCED; "generalization=2,precision=3" ->
    per-dimension cells."""
    if text == "balanced":
        return dict(BALANCED)
    if text.isdigit():
        return int(text)
    return {k: int(v) for k, v in (item.split("=") for item in text.split(","))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--self-check", action="store_true", help="validate the estimators on synthetic data"
    )
    rep = parser.add_subparsers(dest="command").add_parser(
        "report", help="print the tables for episode CSV files"
    )
    rep.add_argument("--manifest", required=True)
    rep.add_argument("--episodes", nargs="+", required=True)
    rep.add_argument("--tier", type=int, default=2, choices=range(1, 11), help="cells per task")
    rep.add_argument(
        "--design",
        help='per-dimension tiers instead of --tier, e.g. "generalization=2,precision=3,'
        'long_horizon=3,memory=4", or "balanced" for exactly that',
    )
    rep.add_argument(
        "--check-against",
        nargs="*",
        help='other designs to compare with: tiers, "balanced" or a '
        "per-dimension list as for --design (default: tier 1)",
    )
    rep.add_argument(
        "--passes",
        type=int,
        nargs="+",
        help="only include these pass numbers (e.g. --passes 1 to keep all systems on 1 pass)",
    )
    rep.add_argument(
        "--invalid-as-failure",
        action="store_true",
        help="score launched, non-stopped invalid episodes as 0 so denominators stay fixed",
    )
    rep.add_argument("--include-open", action="store_true")
    rep.add_argument("--json", help="also write every number to this file")
    args = parser.parse_args()
    if args.self_check:
        sys.exit(0 if self_check() else 1)
    if args.command != "report":
        parser.error("give `report ...` or --self-check")
    design = parse_design(args.design) if args.design else args.tier
    checks = None if args.check_against is None else [parse_design(x) for x in args.check_against]
    out = report(
        load(args.manifest, args.episodes, invalid_as_failure=args.invalid_as_failure),
        design,
        args.include_open,
        checks=checks,
        passes=args.passes,
    )
    print_report(out)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(out, handle, indent=1)


if __name__ == "__main__":
    main()
