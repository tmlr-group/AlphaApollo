import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent
DATA_PATH = OUTPUT_DIR / "matched-summary.csv"
CELLS = ("K562", "RPE1", "HepG2", "Jurkat")
METHODS = (
    ("Random", "Random", "#e1e2e4", "#a5a7ab", ""),
    ("Mean", "Mean", "#f1f2f3", "#95989d", "//"),
    ("Qwen-only", "Qwen 3.8 27B", "#c1cde3", "#7c90b3", ""),
    ("Pi + Qwen", "Pi", "#849cc2", "#546b92", ""),
    ("GenePT-linear", "GenePT-linear", "#cfbddf", "#8e7b9b", ""),
    ("GEARS", "GEARS", "#dcc095", "#9c8059", ""),
    ("STATE-only", "Virtual Cell", "#819197", "#5b6c74", ""),
    ("Apollo (DB-on)", "AlphaApollo", "#00766e", "#00594f", ""),
)
PANELS = (
    ("a", "Recall@5% budget", "rb5", [0, 10, 20, 30, 40, 50], 50),
    ("b", "Recall@FDR20%", "rf20", [0, 4, 8, 12, 16], 17),
)

with DATA_PATH.open(newline="") as source:
    rows = list(csv.DictReader(source))
records = {(row["cell"], row["method"]): row for row in rows}
assert len(records) == len(rows) == len(CELLS) * len(METHODS)
assert all(int(row["tasks"]) == 150 for row in rows)

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "text.color": "#202528",
    "axes.labelcolor": "#202528",
    "axes.edgecolor": "#31383a",
    "axes.linewidth": 0.9,
    "xtick.color": "#202528",
    "ytick.color": "#202528",
    "pdf.fonttype": 42,
    "hatch.linewidth": 0.55,
})

fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=120)
fig.subplots_adjust(left=.061, right=.973, bottom=.265, top=.867, wspace=.19)
centers = np.arange(len(CELLS))
spacing = .101

for ax, (letter, label, metric, ticks, upper_limit) in zip(axes, PANELS):
    ax.text(-.083, 1.055, letter, transform=ax.transAxes, va="bottom",
            fontsize=17, fontweight="bold")
    ax.text(.0, 1.055, label, transform=ax.transAxes, va="bottom",
            fontsize=16, fontweight="semibold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e8e9", linewidth=.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("Recall (%)", fontsize=14, labelpad=10)
    ax.set_ylim(0, upper_limit)
    ax.set_yticks(ticks)
    ax.set_xlim(-.48, len(CELLS)-.52)
    ax.set_xticks(centers, CELLS)
    ax.tick_params(axis="both", direction="out", width=.8, labelsize=13, length=4)
    ax.tick_params(axis="x", length=0, pad=10)

    for index, (method, _, fill, outline, hatch) in enumerate(METHODS):
        x = centers + spacing * (index - (len(METHODS) - 1) / 2)
        mean = np.array([100 * float(records[cell, method][f"{metric}_mean"])
                         for cell in CELLS])
        sd = np.array([100 * float(records[cell, method][f"{metric}_sd"])
                       for cell in CELLS])
        ax.bar(x, mean, width=spacing*.88, color=fill, edgecolor=outline,
               linewidth=.55, hatch=hatch, zorder=2)
        ax.errorbar(x, mean, yerr=(np.minimum(mean, sd), sd), fmt="none",
                    ecolor="#202528", linewidth=.85, capsize=2.0, capthick=.85, zorder=3)

handles = [
    Patch(facecolor=fill, edgecolor=outline, label=label, linewidth=.7, hatch=hatch)
    for _, label, fill, outline, hatch in METHODS
]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .112),
           ncols=len(METHODS), frameon=False, fontsize=11.4, handlelength=1.57,
           handleheight=1.1, handletextpad=.55, columnspacing=1.4, borderaxespad=0)
fig.text(.5, .061,
         "PerturbHD common-candidate evaluation · 50 Hallmarks per split · "
         "mean ± sample SD across 3 official TEST splits.",
         ha="center", fontsize=11.2, color="#364143")
fig.text(.5, .025,
         "FDR = false discovery rate. Lower error bars that extend below zero are clipped at zero.",
         ha="center", fontsize=10.5, color="#4e5859")

fig.savefig(OUTPUT_DIR / "perturbhd-results.png", dpi=240, facecolor="white")
fig.savefig(OUTPUT_DIR / "perturbhd-results.pdf", facecolor="white")
