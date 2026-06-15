"""tool_usage_stats.py — Tool call frequency statistics (EVAL-04).

Reads the history column from a main_generation.py output parquet, counts
occurrences of <med_search>, <drug_kb>, and <guideline_search> tags per episode,
and writes a JSON summary. Multi-checkpoint mode prints a Markdown delta table
comparing tool usage across checkpoints.

Usage (single checkpoint):
    python -m alphaapollo.eval.tool_usage_stats \\
        --input /path/to/output.parquet \\
        --output /path/to/tool_stats.json \\
        --checkpoint checkpoint-1000

Usage (multi-checkpoint delta table):
    python -m alphaapollo.eval.tool_usage_stats \\
        --inputs /path/ck1.json /path/ck2.json
"""
import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from alphaapollo.eval._metrics import print_markdown_table

logger = logging.getLogger(__name__)

TOOL_TAGS = ["med_search", "drug_kb", "guideline_search"]


def _count_tool_calls_in_history(history_lst: list) -> dict:
    """Count total tool opening-tag occurrences across all questions and samples.

    Args:
        history_lst: list of shape (n_questions,) where each entry is either:
          - list[list[str]]: (n_samples, n_steps) structure (multi-turn)
          - list[str]: flat list of step strings (single-step per sample)

    Returns:
        dict mapping tag name -> total count across all episodes.
    """
    counts = {tag: 0 for tag in TOOL_TAGS}
    for question_entry in history_lst:
        if not isinstance(question_entry, (list, np.ndarray)):
            continue
        for sample_entry in question_entry:
            # sample_entry may be list/ndarray of str (multi-step) or str (single step)
            if isinstance(sample_entry, str):
                steps = [sample_entry]
            elif isinstance(sample_entry, (list, np.ndarray)):
                steps = list(sample_entry)
            else:
                continue
            for step_str in steps:
                if not isinstance(step_str, str):
                    continue
                for tag in TOOL_TAGS:
                    # Count ONLY opening tags: <med_search> NOT </med_search>
                    counts[tag] += len(re.findall(rf"<{tag}>", step_str))
    return counts


def run_tool_usage_stats(parquet_path: str, output_path: str, checkpoint: str = "unknown") -> dict:
    """Compute tool call statistics from a main_generation.py output parquet.

    Args:
        parquet_path: Path to parquet with 'history' column (required).
                      Optional 'rewards' column for computing n_samples.
        output_path: Path to write the tool stats JSON.
        checkpoint: Name of this checkpoint (string label for the output).

    Returns:
        Result dict matching the locked tool_usage_stats format from 04-CONTEXT.md.
    """
    df = pd.read_parquet(parquet_path)

    if "history" not in df.columns:
        raise ValueError(f"Parquet at {parquet_path} has no 'history' column.")

    history_lst = df["history"].tolist()
    n_questions = len(history_lst)

    # total_episodes: n_questions * n_samples
    # n_samples is inferred from the rewards column if present, else default to 1
    # (treat each question as 1 episode when rewards column is absent)
    if "rewards" in df.columns and n_questions > 0:
        rewards_lst = df["rewards"].tolist()
        n_samples = len(rewards_lst[0]) if isinstance(rewards_lst[0], list) else 1
    else:
        n_samples = 1
    total_episodes = n_questions * n_samples

    tool_call_counts = _count_tool_calls_in_history(history_lst)
    total_calls = sum(tool_call_counts.values())

    avg_calls_per_episode = round(total_calls / total_episodes, 4) if total_episodes > 0 else 0.0
    avg_per_tool = {
        tag: round(tool_call_counts[tag] / total_episodes, 4) if total_episodes > 0 else 0.0
        for tag in TOOL_TAGS
    }

    result = {
        "checkpoint": checkpoint,
        "total_episodes": int(total_episodes),
        "tool_call_counts": {tag: int(v) for tag, v in tool_call_counts.items()},
        "avg_calls_per_episode": float(avg_calls_per_episode),
        "avg_per_tool": {tag: float(v) for tag, v in avg_per_tool.items()},
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(
        f"Tool stats written to {output_path}: checkpoint={checkpoint}, "
        f"total_calls={total_calls}, avg/episode={avg_calls_per_episode:.2f}"
    )
    return result


def print_delta_table(stats_list: list) -> None:
    """Print a Markdown delta table comparing tool usage across checkpoints.

    For N checkpoints, prints columns: Tool | ck1 | ck2 | Δck1→ck2 | ck3 | Δck2→ck3 ...

    Args:
        stats_list: list of result dicts from run_tool_usage_stats(), in order.
                    Each dict must have "checkpoint" and "tool_call_counts" keys.
    """
    if len(stats_list) < 2:
        logger.warning("print_delta_table requires at least 2 checkpoints.")
        return

    checkpoint_names = [s["checkpoint"] for s in stats_list]

    # Build headers: Tool, ck1, ck2, Δck1→ck2, ck3, Δck2→ck3, ...
    headers = ["Tool"]
    for i, ckname in enumerate(checkpoint_names):
        headers.append(ckname)
        if i > 0:
            prev = checkpoint_names[i - 1]
            headers.append(f"Δ{prev}→{ckname}")

    rows = []
    for tag in TOOL_TAGS:
        row = [tag]
        for i, stats in enumerate(stats_list):
            count = stats["tool_call_counts"].get(tag, 0)
            row.append(count)
            if i > 0:
                prev_count = stats_list[i - 1]["tool_call_counts"].get(tag, 0)
                delta = count - prev_count
                row.append(f"+{delta}" if delta >= 0 else str(delta))
        rows.append(row)

    print_markdown_table(headers, rows)


def main():
    parser = argparse.ArgumentParser(
        description="Tool usage statistics from main_generation.py output parquet."
    )
    subparsers = parser.add_subparsers(dest="mode")

    # Single-checkpoint mode
    single = subparsers.add_parser("single", help="Compute stats for one checkpoint")
    single.add_argument("--input", required=True, help="Path to output parquet")
    single.add_argument("--output", required=True, help="Path to write JSON")
    single.add_argument("--checkpoint", default="checkpoint",
                        help="Checkpoint name label")

    # Multi-checkpoint delta table mode
    multi = subparsers.add_parser("compare", help="Compare multiple checkpoint JSONs")
    multi.add_argument("--inputs", nargs="+", required=True,
                       help="Paths to tool_stats JSON files (in order)")

    # Default: single-checkpoint if --input provided directly
    parser.add_argument("--input", help="Path to output parquet (single-checkpoint shorthand)")
    parser.add_argument("--output", help="Path to write JSON (single-checkpoint shorthand)")
    parser.add_argument("--checkpoint", default="checkpoint", help="Checkpoint name")

    args = parser.parse_args()

    if args.mode == "compare":
        stats_list = []
        for path in args.inputs:
            with open(path) as f:
                stats_list.append(json.load(f))
        print_delta_table(stats_list)
    elif args.input and args.output:
        result = run_tool_usage_stats(args.input, args.output, checkpoint=args.checkpoint)
        print(f"checkpoint:          {result['checkpoint']}")
        print(f"total_episodes:      {result['total_episodes']}")
        print(f"tool_call_counts:    {result['tool_call_counts']}")
        print(f"avg_calls/episode:   {result['avg_calls_per_episode']:.4f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
