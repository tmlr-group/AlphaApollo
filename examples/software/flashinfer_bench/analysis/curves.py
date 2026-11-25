"""Retrospective best-so-far curves; baseline measurements never enter tuning feedback."""

import argparse
import csv
import json
import math
from pathlib import Path


def gm(values):
    if not values or any(
        type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in values
    ):
        raise ValueError("Expected positive finite latencies/ratios")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def workloads(rows):
    mapped = {w["uuid"]: w for w in rows}
    if not mapped or len(mapped) != len(rows) or any(w["status"] != "PASSED" for w in rows):
        raise ValueError("Baseline/eligible candidate requires unique, all-passed workloads")
    return mapped


def table(snapshot, baselines, anchors):
    output = []
    groups = {}
    for row in snapshot["rows"]:
        groups.setdefault((row["task"], row["seed"]), []).append(row["result"])
    for (task, seed), records in sorted(groups.items()):
        baseline = baselines["baselines"][task]
        if baseline["status"] != "complete" or baseline["result"]["correct"] is not True:
            raise ValueError("Baseline missing or incorrect")
        report = baseline["result"]["metadata"]["flashinfer"]
        if report["scorable"] is not True:
            raise ValueError("Unscorable baseline")
        bm = workloads(report["workloads"])
        refs = anchors["anchors"][f"{task}/seed-{seed}"]["reference_latency_ms"]
        if refs.keys() != bm.keys():
            raise ValueError("Round-zero workload identities differ")
        gm(list(refs.values()))
        gm([w["latency_ms"] for w in bm.values()])
        best_old = 1.0
        best_new = gm([bm[k]["latency_ms"] / refs[k] for k in bm])
        output.append(
            dict(
                task=task,
                seed=seed,
                round=0,
                eligible=True,
                vs_pytorch=best_old,
                vs_baseline=best_new,
            )
        )
        seen = set()
        for record in sorted(records, key=lambda r: r["round"]):
            number = record["round"]
            if type(number) is not int or number <= 0 or number in seen:
                raise ValueError("Duplicate or invalid evolutionary round")
            seen.add(number)
            eligible = (
                record["official_valid"] is True
                and record["feedback"]["all_workloads_correct"] is True
            )
            if eligible:
                cm = workloads(record["feedback"]["workload_metrics"])
                if cm.keys() != bm.keys():
                    raise ValueError("Candidate and baseline workloads differ")
                gm([w["latency_ms"] for w in cm.values()])
                gm([w["reference_latency_ms"] for w in cm.values()])
                old = gm([cm[k]["reference_latency_ms"] / cm[k]["latency_ms"] for k in bm])
                new = gm([bm[k]["latency_ms"] / cm[k]["latency_ms"] for k in bm])
                if not math.isclose(old, record["search_reward"], rel_tol=1e-9):
                    raise ValueError("Stored reward and workload timings disagree")
                best_old, best_new = max(best_old, old), max(best_new, new)
            output.append(
                dict(
                    task=task,
                    seed=seed,
                    round=number,
                    eligible=eligible,
                    vs_pytorch=best_old,
                    vs_baseline=best_new,
                )
            )
    if not output:
        raise ValueError("No completed generation rounds")
    return output


def plot(rows, prefix):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {}
    for point in rows:
        groups.setdefault(point["task"], {}).setdefault(point["seed"], []).append(point)
    tasks = sorted(groups)
    seeds = sorted({seed for group in groups.values() for seed in group})
    seed_indices = {seed: index for index, seed in enumerate(seeds)}
    fig, axes = plt.subplots(2, len(tasks), figsize=(4.8 * len(tasks), 8), squeeze=False)
    colors, markers, styles = ["#0072B2", "#D55E00", "#009E73"], ["o", "s", "^"], ["-", "--", "-."]
    handles = {}
    for col, task in enumerate(tasks):
        for seed, points in sorted(groups[task].items()):
            index = seed_indices[seed]
            for row, field in enumerate(("vs_pytorch", "vs_baseline")):
                (line,) = axes[row, col].plot(
                    [r["round"] for r in points],
                    [r[field] for r in points],
                    color=colors[index % 3],
                    marker=markers[index % 3],
                    linestyle=styles[index % 3],
                    drawstyle="steps-post",
                    label=f"Seed {seed}",
                    markerfacecolor="white",
                )
                handles.setdefault(seed, line)
        for row in range(2):
            ax = axes[row, col]
            ax.set_xlabel("Evolution round\n" + task)
            ax.axhline(1, color="black", linewidth=0.8, linestyle=":")
            ax.set_ylim(bottom=0)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Best-so-far speedup (× PyTorch reference)")
    axes[1, 0].set_ylabel("Best-so-far speedup (× supplied baseline)")
    fig.legend(
        [handles[seed] for seed in seeds],
        [f"Seed {seed}" for seed in seeds],
        loc="upper center",
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for extension in ("png", "pdf", "svg"):
        fig.savefig(str(prefix) + "." + extension, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("baselines", type=Path)
    parser.add_argument("anchors", type=Path, help="Frozen round-zero reference measurements")
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    rows = table(
        *(json.loads(p.read_text()) for p in (args.snapshot, args.baselines, args.anchors))
    )
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(args.output_prefix) + ".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output_prefix)


if __name__ == "__main__":
    main()
