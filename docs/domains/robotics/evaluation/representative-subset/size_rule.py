#!/usr/bin/env python3
"""Apply the size rule fixed on 2026-12-05 14:30 (handoff, item 3) to a panel report's JSON.

Precision is "enough" when the full system's SD of one run on fixed cells (success rate, points) is
at most 3.3 (two thirds of Fast-50's 5.0). Take the smallest candidate of at most 136 episodes that
meets it; when both 96 (balanced) and 102 meet it, take 96. If none meets it, take the most precise
candidate of at most 136 and state the shortfall. Candidates: 1, 2, 3, 4 cells per task and balanced
2/3/3/4.

usage: size_rule.py PANEL_JSON [--system full] [--limit 3.3]
"""

import argparse
import json

CANDIDATES = ("1 per task", "2 per task", "balanced 2/3/3/4", "3 per task", "4 per task")

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("panel_json")
parser.add_argument("--system", default="full")
parser.add_argument("--limit", type=float, default=3.3)
args = parser.parse_args()
out = json.load(open(args.panel_json))
rows = next(
    p["designs"]
    for p in out["precision"]
    if p["system"] == args.system and p["metric"] == "success"
)
by = {r["design"]: r for r in rows if r["design"] in CANDIDATES}
print(
    f"| design | episodes | SD on fixed cells | meets {args.limit} | basis |\n|---|---|---|---|---|"
)
for name in sorted(by, key=lambda n: by[n]["episodes"]):
    r = by[name]
    ok = r["sd_repeat"] is not None and r["sd_repeat"] <= args.limit
    print(
        f"| {name} | {r['episodes']} | {r['sd_repeat']:.2f} | {'yes' if ok else 'no'} | "
        f"{'extrapolated' if r['extrapolated'] else 'measured range'} |"
    )
meets = sorted(
    (by[n]["episodes"], n)
    for n in by
    if by[n]["sd_repeat"] is not None and by[n]["sd_repeat"] <= args.limit
)
if meets:
    print(f"\nRule: smallest candidate that meets it -> {meets[0][1]} ({meets[0][0]} episodes)")
else:
    best = min(by, key=lambda n: by[n]["sd_repeat"])
    print(
        f"\nRule: none meets it -> the most precise, {best} ({by[best]['episodes']} episodes, "
        f"SD {by[best]['sd_repeat']:.2f}, short by {by[best]['sd_repeat'] - args.limit:.2f})"
    )
