"""Best correct model-generated candidates, without a reference floor."""

import statistics
from collections import defaultdict

from curves import gm, workloads


def summarize(rows, *, methods, tasks, seeds, rounds, baselines):
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Distinct seeds required for sample std")
    groups = defaultdict(list)
    for row in rows:
        if row["method"] not in methods or row["task"] not in tasks or row["seed"] not in seeds:
            raise ValueError("Unexpected comparison identity")
        groups[(row["method"], row["task"], row["seed"])].append(row["record"])
    curves = []
    cells = []
    for method in methods:
        for task in tasks:
            bests = []
            counts = []
            no_correct = []
            for seed in seeds:
                records = sorted(groups[(method, task, seed)], key=lambda r: r["round"])
                if [r["round"] for r in records] != list(range(1, len(records) + 1)) or len(
                    records
                ) > rounds:
                    raise ValueError("Missing, duplicate or excessive completed rounds")
                best = None
                for record in records:
                    value = None
                    if (
                        record["official_valid"]
                        and record["feedback"]["all_workloads_correct"] is True
                    ):
                        cm = workloads(record["feedback"]["workload_metrics"])
                        reference = baselines.get(task)
                        if reference is not None and reference.keys() != cm.keys():
                            raise ValueError("Baseline/candidate workload IDs differ")
                        ratios = [
                            (reference[k] if reference is not None else w["reference_latency_ms"])
                            / w["latency_ms"]
                            for k, w in cm.items()
                        ]
                        value = gm(ratios)
                        best = value if best is None else max(best, value)
                    curves.append(
                        {
                            "method": method,
                            "task": task,
                            "seed": seed,
                            "round": record["round"],
                            "candidate_speedup": value,
                            "best_generated_speedup": best,
                        }
                    )
                counts.append(len(records))
                no_correct.append(best is None)
                bests.append(best if best is not None else 0.0)
            cells.append(
                {
                    "method": method,
                    "task": task,
                    "seeds": seeds,
                    "round_counts": counts,
                    "seed_bests": bests,
                    "no_correct": no_correct,
                    "complete": all(c == rounds for c in counts),
                    "avg": statistics.mean(bests) if all(counts) else None,
                    "std": statistics.stdev(bests) if all(counts) else None,
                    "max": max(bests) if all(counts) else None,
                }
            )
    return curves, cells
