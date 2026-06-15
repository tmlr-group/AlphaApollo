#!/usr/bin/env python3
"""Plot Perturbation Prediction metric evolution from AlphaApollo output JSON."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

_mpl_cache = Path("/tmp/alphaapollo_matplotlib_cache")
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _metric_value(checker_result: dict, metric: str) -> float | None:
    if not isinstance(checker_result, dict):
        return None

    if metric == "score":
        value = checker_result.get("score")
    else:
        metrics = checker_result.get("metrics")
        value = metrics.get(metric) if isinstance(metrics, dict) else None

    if isinstance(value, (int, float)):
        return float(value)
    return None


def _checker_from_tool_event(event: dict) -> dict | None:
    raw_info = event.get("tool_info")
    if isinstance(raw_info, dict):
        checker = raw_info.get("checker_result")
        if isinstance(checker, dict):
            return checker

    payloads = event.get("tool_payloads")
    if isinstance(payloads, list):
        for payload in payloads:
            if isinstance(payload, dict) and isinstance(payload.get("checker_result"), dict):
                return payload["checker_result"]
            if isinstance(payload, dict) and {"valid", "score", "prediction_file"}.issubset(payload.keys()):
                return payload

    payload = event.get("tool_payload")
    if isinstance(payload, dict) and isinstance(payload.get("checker_result"), dict):
        return payload["checker_result"]
    if isinstance(payload, dict) and {"valid", "score", "prediction_file"}.issubset(payload.keys()):
        return payload

    raw_observation = event.get("raw_observation")
    if isinstance(raw_observation, str):
        pattern_start = "<tool_response>"
        pattern_end = "</tool_response>"
        search_pos = 0
        while True:
            start = raw_observation.find(pattern_start, search_pos)
            end = raw_observation.find(pattern_end, start + len(pattern_start))
            if start == -1 or end == -1 or end <= start:
                break
            payload = raw_observation[start + len(pattern_start):end].strip()
            search_pos = end + len(pattern_end)
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("checker_result"), dict):
                return parsed["checker_result"]
            if isinstance(parsed, dict) and {"valid", "score", "prediction_file"}.issubset(parsed.keys()):
                return parsed

    return None


def collect_points(data: dict, metric: str = "score", include_tool_events: bool = True) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []

    for step_output in data.get("step_outputs", []):
        if not isinstance(step_output, dict) or step_output.get("role") != "policy":
            continue

        round_idx = step_output.get("evolving_round")
        step_idx = step_output.get("step")
        if not isinstance(round_idx, int) or not isinstance(step_idx, int):
            continue

        candidates: list[tuple[str, dict]] = []
        checker = step_output.get("checker_result")
        if isinstance(checker, dict):
            candidates.append(("policy_step", checker))

        if include_tool_events:
            for event_idx, event in enumerate(step_output.get("tool_events") or []):
                if not isinstance(event, dict):
                    continue
                event_checker = _checker_from_tool_event(event)
                if isinstance(event_checker, dict):
                    tool_name = event.get("tool_name") or f"tool_{event_idx}"
                    candidates.append((str(tool_name), event_checker))

        seen = set()
        for candidate_idx, (source, checker_result) in enumerate(candidates):
            value = _metric_value(checker_result, metric)
            if value is None:
                continue
            prediction_file = checker_result.get("prediction_file")
            dedup_key = (round_idx, step_idx, source, prediction_file, value)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            metrics = checker_result.get("metrics") if isinstance(checker_result.get("metrics"), dict) else {}
            x = round_idx + step_idx / 10.0 + candidate_idx * 0.012
            points.append(
                {
                    "x": x,
                    "round": round_idx,
                    "step": step_idx,
                    "source": source,
                    "metric": metric,
                    "value": value,
                    "valid": bool(checker_result.get("valid", False)),
                    "score": checker_result.get("score"),
                    "prediction_file": prediction_file,
                    "mean_rowwise_pearson": metrics.get("mean_rowwise_pearson"),
                    "mean_rowwise_spearman": metrics.get("mean_rowwise_spearman"),
                    "mean_rowwise_cosine": metrics.get("mean_rowwise_cosine"),
                    "mean_rowwise_rmse": metrics.get("mean_rowwise_rmse"),
                    "mean_rowwise_mae": metrics.get("mean_rowwise_mae"),
                }
            )

    return sorted(points, key=lambda p: (p["round"], p["step"], p["x"], p["source"]))


def collect_step_points(
    data: dict,
    metric: str = "score",
    include_tool_events: bool = True,
    steps_per_round: int = 4,
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []

    for step_output in data.get("step_outputs", []):
        if not isinstance(step_output, dict) or step_output.get("role") != "policy":
            continue

        round_idx = step_output.get("evolving_round")
        step_idx = step_output.get("step")
        if not isinstance(round_idx, int) or not isinstance(step_idx, int):
            continue

        global_step = round_idx * steps_per_round + step_idx
        candidates: list[tuple[str, dict]] = []
        checker = step_output.get("checker_result")
        if isinstance(checker, dict):
            candidates.append(("policy_step", checker))

        if include_tool_events:
            for event_idx, event in enumerate(step_output.get("tool_events") or []):
                if not isinstance(event, dict):
                    continue
                event_checker = _checker_from_tool_event(event)
                if isinstance(event_checker, dict):
                    tool_name = event.get("tool_name") or f"tool_{event_idx}"
                    candidates.append((str(tool_name), event_checker))

        valid_metric_candidates = []
        for source, checker_result in candidates:
            value = _metric_value(checker_result, metric)
            if value is None:
                continue
            valid_metric_candidates.append((source, checker_result, value))

        if not valid_metric_candidates:
            action = ""
            actions = step_output.get("policy_actions")
            if isinstance(actions, list) and actions:
                action = str(actions[0])
            tool_events = step_output.get("tool_events") or []
            points.append({
                "x": global_step,
                "global_step": global_step,
                "round": round_idx,
                "step": step_idx,
                "source": "no_checker_metric",
                "metric": metric,
                "value": None,
                "valid": None,
                "has_checker_metric": False,
                "score": None,
                "prediction_file": None,
                "tool_names": "|".join(str(e.get("tool_name")) for e in tool_events if isinstance(e, dict)),
                "action_has_answer": "<answer>" in action,
                "action_has_tool": any(f"<{tag}>" in action for tag in [
                    "python_code",
                    "perturbation_data_summary",
                    "perturbation_baseline",
                    "perturbation_validate",
                    "perturbation_model",
                    "perturbation_prediction_check",
                ]),
            })
            continue

        for candidate_idx, (source, checker_result, value) in enumerate(valid_metric_candidates):
            metrics = checker_result.get("metrics") if isinstance(checker_result.get("metrics"), dict) else {}
            points.append({
                "x": global_step + candidate_idx * 0.08,
                "global_step": global_step,
                "round": round_idx,
                "step": step_idx,
                "source": source,
                "metric": metric,
                "value": value,
                "valid": bool(checker_result.get("valid", False)),
                "has_checker_metric": True,
                "score": checker_result.get("score"),
                "prediction_file": checker_result.get("prediction_file"),
                "mean_rowwise_pearson": metrics.get("mean_rowwise_pearson"),
                "mean_rowwise_spearman": metrics.get("mean_rowwise_spearman"),
                "mean_rowwise_cosine": metrics.get("mean_rowwise_cosine"),
                "mean_rowwise_rmse": metrics.get("mean_rowwise_rmse"),
                "mean_rowwise_mae": metrics.get("mean_rowwise_mae"),
                "tool_names": source,
                "action_has_answer": None,
                "action_has_tool": None,
            })

    return sorted(points, key=lambda p: (p["global_step"], p["x"], p["source"]))


def best_so_far(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_points = []
    best = None
    best_value = None
    for point in points:
        if point.get("value") is None:
            continue
        value = point["value"]
        if best_value is None or value > best_value:
            best = point
            best_value = value
        if best is not None:
            best_points.append({**best, "x": point["x"]})
    return best_points


def write_csv(points: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    preferred = [
        "global_step", "round", "step", "source", "metric", "value", "valid",
        "has_checker_metric", "score", "mean_rowwise_pearson",
        "mean_rowwise_spearman", "mean_rowwise_cosine", "mean_rowwise_rmse",
        "mean_rowwise_mae", "prediction_file", "tool_names",
        "action_has_answer", "action_has_tool",
    ]
    all_keys = set()
    for point in points:
        all_keys.update(point.keys())
    fieldnames = [key for key in preferred if key in all_keys] + sorted(all_keys - set(preferred) - {"x"})
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for point in points:
            writer.writerow({key: point.get(key) for key in fieldnames})


def plot(points: list[dict[str, Any]], output_path: Path, metric: str) -> None:
    if not points:
        raise RuntimeError("No perturbation prediction metric points found.")

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    best_points = best_so_far(points)
    xs = [p["x"] for p in points]
    ys = [p["value"] for p in points]
    colors = ["#2563eb" if p["valid"] else "#dc2626" for p in points]

    fig, ax = plt.subplots(figsize=(14, 6), dpi=180)
    ax.scatter(xs, ys, c=colors, s=36, edgecolors="white", linewidths=0.55, zorder=3)
    ax.plot(
        [p["x"] for p in best_points],
        [p["value"] for p in best_points],
        color="#111827",
        linewidth=1.6,
        label="best so far",
        zorder=2,
    )

    max_round = max(p["round"] for p in points)
    ax.set_xlim(-0.2, max_round + 0.9)
    ax.set_xticks(range(max_round + 1))
    ax.set_xlabel("Evolution round")
    ax.set_ylabel(metric)
    ax.set_title(f"Perturbation Prediction Evolution Curve ({metric})")
    ax.grid(axis="y", color="#dfe3ea", linewidth=0.8, alpha=0.85)
    ax.grid(axis="x", color="#f0f2f5", linewidth=0.5, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_items = [
        Line2D([0], [0], marker="o", color="w", label="valid prediction", markerfacecolor="#2563eb", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="invalid prediction", markerfacecolor="#dc2626", markersize=7),
        Line2D([0], [0], color="#111827", label="best so far", linewidth=1.6),
    ]
    ax.legend(handles=legend_items, loc="best", frameon=False)

    y_min = min(ys)
    y_max = max(ys)
    pad = max((y_max - y_min) * 0.12, 0.01)
    ax.set_ylim(y_min - pad, y_max + pad)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_steps(points: list[dict[str, Any]], output_path: Path, metric: str, steps_per_round: int = 4) -> None:
    if not points:
        raise RuntimeError("No policy step points found.")

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    metric_points = [p for p in points if p.get("value") is not None]
    no_metric_points = [p for p in points if p.get("value") is None]
    if metric_points:
        y_values = [p["value"] for p in metric_points]
        y_min = min(y_values)
        y_max = max(y_values)
        pad = max((y_max - y_min) * 0.2, 0.004)
        no_metric_y = y_min - pad * 0.75
    else:
        y_min, y_max, pad, no_metric_y = 0.0, 1.0, 0.05, 0.0

    fig, ax = plt.subplots(figsize=(18, 6), dpi=180)

    if no_metric_points:
        ax.scatter(
            [p["x"] for p in no_metric_points],
            [no_metric_y for _ in no_metric_points],
            c="#9ca3af",
            s=22,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.35,
            zorder=2,
        )

    if metric_points:
        colors = ["#2563eb" if p.get("valid") else "#dc2626" for p in metric_points]
        ax.scatter(
            [p["x"] for p in metric_points],
            [p["value"] for p in metric_points],
            c=colors,
            s=38,
            edgecolors="white",
            linewidths=0.55,
            zorder=4,
        )
        best_points = best_so_far(metric_points)
        ax.plot(
            [p["x"] for p in best_points],
            [p["value"] for p in best_points],
            color="#111827",
            linewidth=1.6,
            zorder=3,
        )

    max_global_step = max(int(p["global_step"]) for p in points)
    max_round = max(int(p["round"]) for p in points)
    ax.set_xlim(-1, max_global_step + 1)
    round_tick_positions = [r * steps_per_round for r in range(max_round + 1)]
    ax.set_xticks(round_tick_positions)
    ax.set_xticklabels([str(r) for r in range(max_round + 1)])
    ax.set_xlabel(f"Evolution round (each round has up to {steps_per_round} policy steps)")
    ax.set_ylabel(metric)
    ax.set_title(f"Perturbation Prediction Step-Level Evolution ({metric})")

    for r in range(max_round + 1):
        ax.axvline(r * steps_per_round, color="#d1d5db", linewidth=0.8, zorder=0)
        for step in range(1, steps_per_round):
            ax.axvline(r * steps_per_round + step, color="#eef2f7", linewidth=0.45, zorder=0)

    ax.grid(axis="y", color="#dfe3ea", linewidth=0.8, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_items = [
        Line2D([0], [0], marker="o", color="w", label="valid checker metric", markerfacecolor="#2563eb", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="invalid checker metric", markerfacecolor="#dc2626", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="no checker metric", markerfacecolor="#9ca3af", markersize=7),
        Line2D([0], [0], color="#111827", label="best so far", linewidth=1.6),
    ]
    ax.legend(handles=legend_items, loc="best", frameon=False)

    ax.set_ylim(no_metric_y - pad * 0.5, y_max + pad)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--metric", default="score")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--no-tool-events", action="store_true")
    parser.add_argument("--all-steps", action="store_true")
    parser.add_argument("--steps-per-round", type=int, default=4)
    args = parser.parse_args()

    data = _load_json(args.json_path)
    if args.all_steps:
        points = collect_step_points(
            data,
            metric=args.metric,
            include_tool_events=not args.no_tool_events,
            steps_per_round=args.steps_per_round,
        )
        plot_steps(points, args.output_path, args.metric, steps_per_round=args.steps_per_round)
    else:
        points = collect_points(
            data,
            metric=args.metric,
            include_tool_events=not args.no_tool_events,
        )
        plot(points, args.output_path, args.metric)
    if args.csv is not None:
        write_csv(points, args.csv)

    metric_points = [p for p in points if p.get("value") is not None]
    best = max(metric_points, key=lambda p: p["value"]) if metric_points else None
    print(f"saved {args.output_path}")
    print(f"points {len(points)}")
    if best:
        print(
            "best "
            f"round={best['round']} step={best['step']} global_step={best.get('global_step')} source={best['source']} "
            f"{args.metric}={best['value']}"
        )


if __name__ == "__main__":
    main()
