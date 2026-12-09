#!/usr/bin/env bash
# Recompute every result of README.md from the per-episode table episodes.csv into OUT_DIR.
# usage: reproduce.sh OUT_DIR     (Python 3.10 or newer, standard library only)
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: reproduce.sh OUT_DIR}"
mkdir -p "$out"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
E="$H/episodes.csv"
M="$H/manifests/cells-tier10.csv"
F="$H/manifests/cells-fast50.csv"
T="$H/manifests/cells-trend.csv"
py() { local script="$1"; shift; PYTHONDONTWRITEBYTECODE=1 python3 "$H/$script" "$@"; }

# Estimates, variance components, precision by size, paired comparisons and nested checks.
py subset_stats.py report --manifest "$M" --episodes "$E" --tier 2 --check-against 1 balanced \
  --json "$tmp/panel-tier2.json" > "$out/panel-tier2.md" 2>&1
py subset_stats.py report --manifest "$M" --episodes "$E" --tier 2 --include-open \
  > "$out/panel-tier2-with-open.md" 2>&1
py subset_stats.py report --manifest "$M" --episodes "$E" --tier 4 --check-against 1 2 balanced \
  > "$out/subset-tier4.md" 2>&1
py subset_stats.py report --manifest "$M" --episodes "$E" --tier 6 --check-against 2 4 \
  > "$out/reference-tier6.md" 2>&1
# The Fast-50 cells on their own (five Fast tasks, equal weights), for the systems that ran them.
py subset_stats.py report --manifest "$F" --episodes "$E" --tier 10 > "$out/fast50-cells.md" 2>&1
py size_rule.py "$tmp/panel-tier2.json" > "$out/size-rule.md" 2>&1
# Fast-50 against the subset designs at equal size.
for d in 4 balanced 2 1; do
  py fast50_compare.py --subset-manifest "$M" --fast-manifest "$F" --episodes "$E" --design "$d" \
    --n 50 68 96 136 > "$out/fast50-$d.md" 2>&1
done
# Checks without shared cells, and the layout-index trend.
py split_check.py --manifest "$M" --episodes "$E" --design 1 --max-tier 2 > "$out/split-halves.md" 2>&1
py split_check.py --manifest "$M" --episodes "$E" --design 2 --max-tier 4 \
  > "$out/split-panel-vs-extras.md" 2>&1
py split_check.py --manifest "$M" --episodes "$E" --design 4 --max-tier 6 \
  > "$out/split-subset-vs-tiers5-6.md" 2>&1
py split_check.py --manifest "$M" --episodes "$E" --sides --max-tier 6 > "$out/trend-sides.md" 2>&1
py split_check.py --manifest "$M" --episodes "$E" --trend "$T" --max-tier 6 \
  > "$out/trend-early-layouts.md" 2>&1
py cost_table.py --manifest "$M" --episodes "$E" > "$out/cost.md" 2>&1

# Added after the results were in, not fixed in advance: does the subset widen or narrow the gap
# between two systems against the panel? Paired gaps on common cells and passes (as in
# subset-tier4.md), their ratio, and the change with a t interval from the per-task changes.
PYTHONDONTWRITEBYTECODE=1 python3 - "$H" "$M" "$E" > "$out/gap-subset-vs-panel.md" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
import subset_stats as st

data = st.load(sys.argv[2], [sys.argv[3]])
print("| a minus b | metric | gap on the subset (tier 4) | gap on the panel (tier 2) | ratio | "
      "subset minus panel | 95% interval (t) |")
print("|---|---|---:|---:|---:|---:|---|")
for a, b in (("full", "direct"),):  # P1 ran the panel only
    for metric in st.METRICS:
        gaps = {}
        for tier in (4, 2):
            strata = st._strata(data, st._cells(data, [a, b], tier, metric))
            (ea, _, ta), (eb, _, tb) = (st._roll(data, strata, st._means(strata, k)) for k in (0, 1))
            gaps[tier] = ea - eb, {t: ta[t] - tb[t] for t in ta if t in tb}
        (s, xs), (p, xp) = gaps[4], gaps[2]
        ci = st._t_interval(data, xs, xp, s - p)
        print(f"| {a} - {b} | {metric} | {s:.1f} | {p:.1f} | {s / p:.2f} | {s - p:+.1f} | "
              f"{ci['lo']:+.1f} to {ci['hi']:+.1f} |")
PY

# The smaller subset of tasks drawn on 2026-12-07 (rules in task_subset.py): precision by design,
# the size rule and the checks of the drawn tasks; then the usual reports on its 32 cells.
py task_subset.py curve --manifest "$M" --episodes "$E" > "$out/task-subset.md" 2>&1
py task_subset.py manifest --manifest "$M" --tasks-per-dimension 4 --max-tier 2 \
  > "$tmp/task-subset-cells.csv"
py subset_stats.py report --manifest "$tmp/task-subset-cells.csv" --episodes "$E" --tier 2 \
  > "$out/task-subset-report.md" 2>&1
py fast50_compare.py --subset-manifest "$tmp/task-subset-cells.csv" --fast-manifest "$F" \
  --episodes "$E" --design 2 --n 32 50 > "$out/task-subset-fast50.md" 2>&1
py cost_table.py --manifest "$tmp/task-subset-cells.csv" --episodes "$E" \
  > "$out/task-subset-cost.md" 2>&1

# Sensitivity: invalid episodes of the full system that its own actions may have caused count as
# failures (success 0, score 0) and their reruns are dropped. make_toast slot 41 pass 2: a simulator
# physics crash, rerun as an infrastructure failure. fill_egg_holder slot 27 pass 1: AlphaApollo's
# servo raised on a joint outside its limits; not rerun, so the main results leave the cell out.
as_failures() { # OUT_CSV TASK:SLOT:PASS ...
  python3 - "$E" "$@" <<'PY'
import csv
import sys

source, target, cells = sys.argv[1], sys.argv[2], {tuple(c.split(":")) for c in sys.argv[3:]}
with open(source, newline="") as handle:
    reader = csv.DictReader(handle)
    fields, rows = reader.fieldnames, list(reader)
kept, changed = [], set()
for r in rows:
    key = (r["task"], r["slot"], r["pass"])
    if r["system"] == "full" and r["role"] == "formal" and key in cells:
        if r["validity"] == "VALID":
            continue  # the rerun
        r = dict(r, validity="VALID", invalid_reason="", success="0", native_score="0")
        changed.add(key)
    kept.append(r)
assert changed == cells, (changed, cells)
with open(target, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(kept)
PY
}
as_failures "$tmp/make-toast-failure.csv" make_toast:41:2
as_failures "$tmp/system-caused-failure.csv" make_toast:41:2 fill_egg_holder:27:1
for t in 2 4; do
  py subset_stats.py report --manifest "$M" --episodes "$tmp/make-toast-failure.csv" --tier "$t" \
    > "$out/sensitivity-make-toast-tier$t.md" 2>&1
  py subset_stats.py report --manifest "$M" --episodes "$tmp/system-caused-failure.csv" \
    --tier "$t" > "$out/sensitivity-system-caused-tier$t.md" 2>&1
done

# Model-gateway congestion and the episode clock, over the formal GPT episodes.
python3 - "$E" > "$out/congestion.md" <<'PY'
import csv
import sys

rows = [r for r in csv.DictReader(open(sys.argv[1], newline="")) if r["role"] == "formal" and r["system"] != "direct"]
print("| System | Launched | Valid | With gateway counters | Gateway queue > 0 | 429 count rose | Hit the episode clock |")
print("|---|---:|---:|---:|---:|---:|---:|")
clock = []
for system in sorted({r["system"] for r in rows}):
    mine = [r for r in rows if r["system"] == system]
    valid = [r for r in mine if r["state"] == "finished" and r["validity"] == "VALID" and not r["stopped"]]
    counted = [r for r in mine if r["gw_queued"] != ""]
    queued = sum(float(r["gw_queued"]) > 0 for r in counted)
    limited = sum(float(r["gw_429_delta"] or 0) > 0 for r in counted)
    hit = [r for r in valid if r["terminal_reason"] == "episode_wall_time_exhausted"]
    clock += hit
    print(f"| {system} | {len(mine)} | {len(valid)} | {len(counted)} | {queued} | {limited} | {len(hit)} |")
print()
for r in clock:
    print(f"- {r['system']} `{r['task']}` slot {r['slot']} pass {r['pass']}: {r['env_steps']} of "
          f"{r['env_step_limit']} steps; gateway queue {r['gw_queued'] or 'n/a'}, 429 change {r['gw_429_delta'] or 'n/a'}")
PY
echo "results written to $out"
