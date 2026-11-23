"""Render explicit snapshot selections, including honestly incomplete experiments."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from best_generated import summarize
from comparison_data import load_sources
from curves import workloads


def build(config, output):
    if not config.get("protocol_note", "").strip():
        raise ValueError("Disclose denominator and protocol differences")
    rows, provenance = load_sources(config["sources"])
    baselines = {}
    reference_tasks = config["reference_tasks"]
    if any(task not in reference_tasks for task in config["tasks"]):
        path = Path(config["baseline_snapshot"])
        raw = path.read_bytes()
        snapshot = json.loads(raw)
        provenance.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
        for task in config["tasks"]:
            if task in reference_tasks:
                continue
            baseline = snapshot["baselines"][task]
            if baseline["status"] != "complete" or baseline["result"]["correct"] is not True:
                raise ValueError("Baseline incomplete or incorrect")
            report = baseline["result"]["metadata"]["flashinfer"]
            if report.get("scorable") is not True:
                raise ValueError("Baseline unscorable")
            baselines[task] = {
                k: w["latency_ms"] for k, w in workloads(report["workloads"]).items()
            }
    points, cells = summarize(
        rows,
        methods=config["methods"],
        tasks=config["tasks"],
        seeds=config["seeds"],
        rounds=config["rounds"],
        baselines=baselines,
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, data in [("curves", points), ("statistics", cells)]:
        (output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
        if data:
            with (output / f"{name}.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=data[0])
                writer.writeheader()
                writer.writerows(data)
    (output / "provenance.json").write_text(
        json.dumps({"config": config, "files": provenance}, indent=2)
    )
    lines = [
        "| Method | " + " | ".join(config["tasks"]) + " |",
        "|---|" + "---:|" * len(config["tasks"]),
    ]
    for method in config["methods"]:
        selected = [c for c in cells if c["method"] == method]
        values = []
        for cell in selected:
            value = (
                "pending"
                if cell["avg"] is None
                else f"{cell['avg']:.3f} ± {cell['std']:.3f}; max {cell['max']:.3f}"
            )
            if not cell["complete"]:
                value += " (partial: " + ",".join(map(str, cell["round_counts"])) + ")"
            values.append(value)
        lines.append("| " + method + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "Seed bests use sample standard deviation (ddof=1). "
        + "No reference floor. Missing seeds are pending; "
        + "completed failed candidates do not improve the incumbent. "
        + "Unequal round counts are not a final ranking.",
        "",
        config["protocol_note"],
    ]
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    return points, cells


def plot(config, points, cells, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#0072B2", "#D55E00", "#009E73"]
    styles = ["-", "--", "-."]
    methods, tasks = config["methods"], config["tasks"]
    fig, axes = plt.subplots(
        len(methods),
        len(tasks),
        squeeze=False,
        figsize=(4.6 * len(tasks), 3.4 * len(methods)),
        sharey="col",
    )
    for mi, method in enumerate(methods):
        for ti, task in enumerate(tasks):
            ax = axes[mi, ti]
            for si, seed in enumerate(config["seeds"]):
                rows = [
                    r for r in points if (r["method"], r["task"], r["seed"]) == (method, task, seed)
                ]
                ax.plot(
                    [r["round"] for r in rows],
                    [r["best_generated_speedup"] for r in rows],
                    color=colors[si % 3],
                    ls=styles[si % 3],
                    marker="o",
                    ms=3,
                    label=f"Seed {seed}",
                    drawstyle="steps-post",
                )
            ax.set_xlabel("Evolution round\n" + task)
            if ti == 0:
                ax.set_ylabel(
                    method
                    + (
                        " (partial)"
                        if not all(c["complete"] for c in cells if c["method"] == method)
                        else ""
                    )
                    + "\nBest generated speedup (×)"
                )
            ax.set_xlim(0.7, config["rounds"] + 0.3)
            ax.set_xticks(range(1, config["rounds"] + 1))
            ax.axhline(1, color="black", ls=":", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(Path(output) / f"comparison.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    points, cells = build(config, a.output)
    if not a.no_plot:
        plot(config, points, cells, a.output)
