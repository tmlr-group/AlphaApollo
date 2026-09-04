"""Analyze completed Issue #423 AppWorld matched-seed results."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from examples.appworld.gepa_combee_protocol import read_arms

BOOTSTRAP_SEED = 423
BOOTSTRAP_SAMPLES = 10_000


def paired_bootstrap_interval(
    differences: Sequence[float],
    *,
    seed: int = BOOTSTRAP_SEED,
    samples: int = BOOTSTRAP_SAMPLES,
) -> tuple[float, float]:
    if not differences:
        raise ValueError("paired bootstrap requires at least one difference")
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    rng = random.Random(seed)
    values = [float(value) for value in differences]
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(samples))
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _percentile(values: Sequence[float], quantile: float) -> float:
    position = (len(values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def _read_result(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"result must be a JSON object: {path}")
    return value


def collect_rows(manifest: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in read_arms(manifest):
        path = arm.arm_root / "test-normal" / "result.json"
        if not path.is_file():
            continue
        result = _read_result(path)
        metrics = result["metrics"]
        usage = result.get("usage", {})
        rows.append(
            {
                "seed": arm.seed,
                "method": arm.method,
                "tgc": float(metrics["task_goal_completion"]),
                "sgc": float(metrics["scenario_goal_completion"]),
                "mean_score": float(metrics["mean_score"]),
                "luna_calls": int(usage.get("calls", 0)),
                "input_tokens": int(usage.get("input_tokens", 0)),
                "cached_input_tokens": int(usage.get("cached_input_tokens", 0)),
                "output_tokens": int(usage.get("output_tokens", 0)),
                "wall_time_s": float(result.get("wall_time_s", 0.0)),
                "environment_failures": int(result.get("environment_failures", 0)),
                "model_failures": int(result.get("model_failures", 0)),
            }
        )
    return rows


def analyze(manifest: Path, *, output: Path) -> tuple[Path, Path, Path]:
    rows = collect_rows(manifest)
    paired: list[dict[str, float | int]] = []
    by_seed = {(int(row["seed"]), str(row["method"])): row for row in rows}
    for seed in range(4):
        gepa = by_seed.get((seed, "gepa"))
        combee = by_seed.get((seed, "combee"))
        if gepa is None or combee is None:
            continue
        paired.append(
            {
                "seed": seed,
                "combee_minus_gepa": float(combee["mean_score"]) - float(gepa["mean_score"]),
            }
        )
    differences = [float(row["combee_minus_gepa"]) for row in paired]
    complete = len(paired) == 4
    interval = paired_bootstrap_interval(differences) if complete else None
    if interval is None:
        conclusion = "incomplete"
    elif interval[0] > 0:
        conclusion = "positive"
    elif interval[1] < 0:
        conclusion = "negative"
    else:
        conclusion = "unresolved"
    summary = {
        "schema_version": 1,
        "complete": complete,
        "rows": rows,
        "paired_differences": paired,
        "mean_paired_difference": (sum(differences) / len(differences) if differences else None),
        "paired_bootstrap": {
            "analysis_seed": BOOTSTRAP_SEED,
            "samples": BOOTSTRAP_SAMPLES,
            "confidence_interval_95": list(interval) if interval is not None else None,
            "conclusion": conclusion,
        },
        "cost": {
            "subscription": "included",
            "incremental_api_charge": "not applicable",
            "api_equivalent_cost": "N/A",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "results.json"
    csv_path = output / "results.csv"
    report_path = output / "REPORT.md"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    fieldnames = list(rows[0]) if rows else ["seed", "method", "tgc", "sgc", "mean_score"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    report_path.write_text(_markdown(summary), encoding="utf-8")
    return json_path, csv_path, report_path


def _markdown(summary: dict[str, Any]) -> str:
    rows = summary["rows"]
    paired = summary["paired_differences"]
    bootstrap = summary["paired_bootstrap"]
    lines = [
        "# Issue #423 AppWorld GEPA/ComBEE Results",
        "",
        "Models were invoked through the Codex subscription harness: "
        "`gpt-5.6-luna` for AppWorld tasks and `gpt-5.6-terra` for RSI.",
        "",
        "| Seed | Arm | TGC | SGC | Mean | Luna calls | Wall time (s) |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['method']} | {row['tgc']:.1f} | "
            f"{row['sgc']:.1f} | {row['mean_score']:.2f} | "
            f"{row['luna_calls']} | {row['wall_time_s']:.1f} |"
        )
    lines.extend(["", "## Matched comparison", ""])
    if not paired:
        lines.append("No complete matched seed is available yet.")
    else:
        values = ", ".join(f"seed {row['seed']}: {row['combee_minus_gepa']:+.2f}" for row in paired)
        lines.append(f"Raw `ComBEE - GEPA` mean-score differences: {values}.")
    interval = bootstrap["confidence_interval_95"]
    if interval is None:
        lines.append(
            "The preregistered four-seed 10,000-sample paired bootstrap is not reported "
            "until all four matched seeds finish."
        )
    else:
        lines.append(
            f"Mean difference: {summary['mean_paired_difference']:+.2f}; paired bootstrap "
            f"95% CI [{interval[0]:+.2f}, {interval[1]:+.2f}]; conclusion: "
            f"**{bootstrap['conclusion']}**."
        )
    lines.extend(
        [
            "",
            "## Accounting and protocol notes",
            "",
            "- Subscription cost: included; incremental API charge: not applicable; "
            "API-equivalent cost: N/A.",
            "- AppWorld rollout and evaluation were serial. ComBEE parallelism was limited "
            "to the six independent Map calls within one proposal.",
            "- Luna and Terra were invoked through the Codex subscription.",
            "- `test_normal` contributed only aggregate final metrics and never search feedback.",
            "",
        ]
    )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for path in analyze(args.manifest, output=args.output):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
