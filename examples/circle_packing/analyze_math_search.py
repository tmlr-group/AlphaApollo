"""Export auditable round traces and fitness curves for Math search runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

METHODS = (
    "topk",
    "best_of_n",
    "beam_search",
    "openevolve_native",
    "adaevolve",
)
LABELS = {
    "topk": "Top-K",
    "best_of_n": "Best-of-N",
    "beam_search": "Beam Search",
    "openevolve_native": "OpenEvolve Native",
    "adaevolve": "AdaEvolve",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_root", type=Path)
    parser.add_argument("--expected-rounds", type=int, default=20)
    args = parser.parse_args()

    root = args.experiment_root.resolve()
    summary_dir = root / "summary"
    trace_dir = summary_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        method_rows, paths = _load_method(root, method)
        if len(method_rows) != args.expected_rounds:
            raise RuntimeError(
                f"{method} has {len(method_rows)} observed candidates; "
                f"expected {args.expected_rounds}"
            )
        _write_jsonl(trace_dir / f"{method}.jsonl", method_rows)
        rows.extend(method_rows)

        valid_rows = [row for row in method_rows if row["valid"]]
        best = max(valid_rows, key=lambda row: row["fitness"]) if valid_rows else None
        initial_fitness = method_rows[0]["initial_fitness"]
        initial_is_best = initial_fitness is not None and (
            best is None or initial_fitness >= best["fitness"]
        )
        summaries[method] = {
            "label": LABELS[method],
            "rounds": len(method_rows),
            "valid_rounds": len(valid_rows),
            "invalid_rounds": len(method_rows) - len(valid_rows),
            "initial_fitness": initial_fitness,
            "initial_sum_radii": method_rows[0]["initial_sum_radii"],
            "initial_candidate_id": method_rows[0]["initial_candidate_id"],
            "initial_source_sha256": method_rows[0]["initial_source_sha256"],
            "best_fitness": initial_fitness if initial_is_best else best["fitness"],
            "best_sum_radii": (
                method_rows[0]["initial_sum_radii"] if initial_is_best else best["sum_radii"]
            ),
            "best_candidate_id": (
                method_rows[0]["initial_candidate_id"] if initial_is_best else best["candidate_id"]
            ),
            "workflow_memory": str(paths["workflow_memory"]),
            "trajectories": str(paths["trajectories"]),
            "workflow_results": str(paths["workflow_results"]),
        }

    _write_csv(summary_dir / "fitness.csv", rows)
    (summary_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _plot(summary_dir, rows)
    return 0


def _load_method(root: Path, method: str) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    method_root = root / "runs" / method
    workflow_memory = _one_file(method_root, "workflow-memory.jsonl")
    trajectories = _one_file(method_root, "trajectories.jsonl")
    workflow_results = _one_file(method_root, "workflow_results.jsonl")
    records = [
        json.loads(line) for line in workflow_memory.read_text(encoding="utf-8").splitlines()
    ]
    initial_records = [
        record for record in records if record.get("kind") == "math_initial_candidate_observed"
    ]
    if len(initial_records) != 1:
        raise RuntimeError(
            f"{method} has {len(initial_records)} initial-program records; expected one"
        )
    initial = initial_records[0]
    initial_metrics = initial.get("metrics")
    initial_metrics = initial_metrics if isinstance(initial_metrics, dict) else {}
    initial_fitness = _finite_number(initial.get("reward"))
    initial_sum_radii = _finite_number(initial_metrics.get("sum_radii"))
    sampled = {
        int(record["candidate_index"]): record
        for record in records
        if record.get("kind") == "math_candidate_sampled"
    }
    observed = sorted(
        (record for record in records if record.get("kind") == "math_candidate_observed"),
        key=lambda record: int(record["candidate_index"]),
    )

    best_so_far = initial_fitness
    rows: list[dict[str, Any]] = []
    for record in observed:
        index = int(record["candidate_index"])
        selection = sampled.get(index)
        if selection is None:
            raise RuntimeError(f"{method} round {index + 1} has no sampling record")
        valid = bool(record["valid"])
        reward = _finite_number(record.get("reward"))
        metrics = record.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        fitness = reward if valid else None
        if fitness is not None:
            best_so_far = fitness if best_so_far is None else max(best_so_far, fitness)
        rows.append(
            {
                "method": method,
                "label": LABELS[method],
                "round": index + 1,
                "candidate_id": record["candidate_id"],
                "step_id": record["step_id"],
                "logical_iteration": record.get("logical_iteration"),
                "attempt_number": record.get("attempt_number"),
                "iteration_finished": record.get("iteration_finished"),
                "selection_reused": selection.get("selection_reused"),
                "parent_candidate_id": selection.get("parent_candidate_id"),
                "parent_program_id": selection.get("parent_id"),
                "context_candidate_ids": [
                    item["candidate_id"]
                    for item in selection.get("context", [])
                    if isinstance(item, dict) and isinstance(item.get("candidate_id"), str)
                ],
                "context_program_ids": [
                    item["program_id"]
                    for item in selection.get("context", [])
                    if isinstance(item, dict) and isinstance(item.get("program_id"), str)
                ],
                "sibling_candidate_ids": selection.get("sibling_candidate_ids", []),
                "sibling_program_ids": selection.get("sibling_ids", []),
                "sampling_mode": selection.get("sampling_mode"),
                "paradigm": selection.get("paradigm"),
                "fitness": fitness,
                "raw_reward": reward,
                "best_so_far": best_so_far,
                "sum_radii": _finite_number(metrics.get("sum_radii")),
                "valid": valid,
                "failure_status": None if valid else (record.get("error") or "invalid_candidate"),
                "entry_id": record.get("entry_id"),
                "raw_response_sha256": record.get("raw_response_sha256"),
                "evaluated_solution_sha256": record.get("evaluated_solution_sha256"),
                "initial_candidate_id": initial.get("candidate_id"),
                "initial_fitness": initial_fitness,
                "initial_sum_radii": initial_sum_radii,
                "initial_source_sha256": initial.get("source_sha256"),
            }
        )
    return rows, {
        "workflow_memory": workflow_memory,
        "trajectories": trajectories,
        "workflow_results": workflow_results,
    }


def _one_file(root: Path, name: str) -> Path:
    matches = sorted(root.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"expected one {name} under {root}, found {len(matches)}")
    return matches[0]


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = (
        "method",
        "label",
        "round",
        "candidate_id",
        "step_id",
        "logical_iteration",
        "attempt_number",
        "iteration_finished",
        "selection_reused",
        "parent_candidate_id",
        "parent_program_id",
        "context_candidate_ids",
        "context_program_ids",
        "sibling_candidate_ids",
        "sibling_program_ids",
        "sampling_mode",
        "paradigm",
        "fitness",
        "raw_reward",
        "best_so_far",
        "sum_radii",
        "valid",
        "failure_status",
        "entry_id",
        "raw_response_sha256",
        "evaluated_solution_sha256",
        "initial_candidate_id",
        "initial_fitness",
        "initial_sum_radii",
        "initial_source_sha256",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            encoded = dict(row)
            for field in (
                "context_candidate_ids",
                "context_program_ids",
                "sibling_candidate_ids",
                "sibling_program_ids",
                "paradigm",
            ):
                encoded[field] = json.dumps(row[field], separators=(",", ":"))
            writer.writerow(encoded)


def _plot(summary_dir: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    markers = ("o", "s", "^", "D", "P")
    for marker, method in zip(markers, METHODS, strict=True):
        method_rows = [row for row in rows if row["method"] == method]
        rounds = [0, *(row["round"] for row in method_rows)]
        initial = method_rows[0]["initial_fitness"]
        fitness = [
            float("nan") if value is None else value
            for value in [initial, *(row["fitness"] for row in method_rows)]
        ]
        best = [
            float("nan") if value is None else value
            for value in [initial, *(row["best_so_far"] for row in method_rows)]
        ]
        axes[0].plot(
            rounds, fitness, marker=marker, markersize=4, linewidth=1.2, label=LABELS[method]
        )
        axes[1].plot(
            rounds,
            best,
            marker=marker,
            markevery=(len(rounds) - 1,),
            linewidth=1.8,
            label=LABELS[method],
        )

    axes[0].set_title("Circle Packing: evaluated fitness by round")
    axes[0].set_ylabel("Environment fitness")
    axes[1].set_title("Circle Packing: best fitness so far")
    axes[1].set_xlabel("Evaluated solution (round)")
    axes[1].set_ylabel("Best valid fitness")
    for axis in axes:
        axis.grid(True, linewidth=0.5, alpha=0.3)
        axis.set_xlim(0, 20)
        axis.set_xticks(range(0, 21))
        axis.legend(ncol=3, frameon=False)
    fig.savefig(summary_dir / "fitness.png", dpi=180)
    fig.savefig(summary_dir / "fitness.pdf")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
