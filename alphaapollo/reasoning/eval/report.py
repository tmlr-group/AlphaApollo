# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Paired aggregation report for the two-condition VanillaWorkflow experiment.

Turns the flat ``RunRecord`` list from the batch runner into the report #154
requires: pass@1 (sample accuracy), pass@k, per-problem correct counts, paired
per-problem and aggregate deltas between ``python_code`` and ``no_tool``, an exact
McNemar test over seed-paired trials, per-role tool metrics, token/time totals,
and provenance.

Honesty rule (#154 §4.2): the report preserves the measured result. If Python does
not help, the numbers say so -- this module never drops problems or reselects
seeds. Unscoreable samples (``correct is None``) are reported separately, never
silently counted as wrong.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from alphaapollo.reasoning.eval.batch import RunRecord

__all__ = ["build_report", "format_report_markdown", "mcnemar_exact_p"]


def build_report(
    records: Sequence[RunRecord],
    *,
    model: str,
    config_digest: str,
    seed_base: int,
    k: int,
    code_sha: str | None = None,
) -> dict[str, Any]:
    conditions = sorted({r.condition for r in records})
    per_condition = {
        c: _condition_summary([r for r in records if r.condition == c]) for c in conditions
    }

    report: dict[str, Any] = {
        "provenance": {
            "model": model,
            "config_digest": config_digest,
            "seed_base": seed_base,
            "k": k,
            "code_sha": code_sha,
            "n_records": len(records),
        },
        "conditions": per_condition,
    }

    if "python_code" in per_condition and "no_tool" in per_condition:
        report["paired"] = _paired(records)
    return report


def _condition_summary(records: Sequence[RunRecord]) -> dict[str, Any]:
    by_problem: dict[str, list[RunRecord]] = defaultdict(list)
    for record in records:
        by_problem[record.problem_id].append(record)

    n_correct = sum(1 for r in records if r.correct is True)
    n_unscoreable = sum(1 for r in records if r.correct is None)

    per_problem = {}
    n_pass_at_k = 0
    for pid, runs in sorted(by_problem.items()):
        correct = sum(1 for r in runs if r.correct is True)
        solved = correct > 0
        n_pass_at_k += 1 if solved else 0
        per_problem[pid] = {
            "n": len(runs),
            "n_correct": correct,
            "pass_at_1": correct / len(runs) if runs else 0.0,
            "solved_any": solved,
        }

    solver_calls = sum(r.solver_tool_calls for r in records)
    verifier_calls = sum(r.verifier_tool_calls for r in records)
    solver_fail = sum(r.solver_tool_failures for r in records)
    verifier_fail = sum(r.verifier_tool_failures for r in records)

    return {
        "n_runs": len(records),
        # pass@1 is plain sample accuracy: correct over ALL runs (unscoreable runs
        # count against it, never dropped). Same denominator as per-problem pass@1.
        "pass_at_1": _rate(n_correct, len(records)),
        "pass_at_k": n_pass_at_k / len(by_problem) if by_problem else 0.0,
        "n_problems": len(by_problem),
        "n_correct": n_correct,
        "n_unscoreable": n_unscoreable,
        "tool": {
            "solver_calls": solver_calls,
            "verifier_calls": verifier_calls,
            "solver_failures": solver_fail,
            "verifier_failures": verifier_fail,
            "solver_success_rate": _rate(solver_calls - solver_fail, solver_calls),
            "verifier_success_rate": _rate(verifier_calls - verifier_fail, verifier_calls),
        },
        "tokens": {
            "prompt": sum(r.prompt_tokens for r in records),
            "completion": sum(r.completion_tokens for r in records),
        },
        "wall_seconds": sum(r.wall_seconds for r in records),
        "per_problem": per_problem,
    }


def _paired(records: Sequence[RunRecord]) -> dict[str, Any]:
    # Pair by (problem, seed): the same fixed seed schedule runs in both conditions.
    keyed: dict[tuple[str, int], dict[str, RunRecord]] = defaultdict(dict)
    for record in records:
        if record.condition in {"python_code", "no_tool"}:
            keyed[(record.problem_id, record.seed)][record.condition] = record

    both = 0
    b = 0  # python_code correct, no_tool wrong
    c = 0  # no_tool correct, python_code wrong
    concordant = 0
    dropped_unscoreable = 0  # complete pairs where a side was unscoreable
    for pair in keyed.values():
        if "python_code" not in pair or "no_tool" not in pair:
            continue
        py = pair["python_code"].correct
        no = pair["no_tool"].correct
        if py is None or no is None:
            # McNemar is defined over scoreable discordant pairs; report how many
            # complete pairs were dropped so the exclusion is never silent.
            dropped_unscoreable += 1
            continue
        both += 1
        if py and not no:
            b += 1
        elif no and not py:
            c += 1
        else:
            concordant += 1

    per_problem_delta = {}
    problems = sorted({pid for (pid, _seed) in keyed})
    for pid in problems:
        py_runs = [
            r for (p, _s), v in keyed.items() if p == pid for r in [v.get("python_code")] if r
        ]
        no_runs = [r for (p, _s), v in keyed.items() if p == pid for r in [v.get("no_tool")] if r]
        py_rate = _rate(sum(1 for r in py_runs if r.correct is True), len(py_runs))
        no_rate = _rate(sum(1 for r in no_runs if r.correct is True), len(no_runs))
        per_problem_delta[pid] = {
            "python_code_pass_at_1": py_rate,
            "no_tool_pass_at_1": no_rate,
            "delta": py_rate - no_rate,
        }

    agg_delta = _mean(d["delta"] for d in per_problem_delta.values())
    return {
        "n_paired_trials": both,
        "mcnemar": {
            "b_python_only_correct": b,
            "c_no_tool_only_correct": c,
            "concordant": concordant,
            "dropped_unscoreable_pairs": dropped_unscoreable,
            "p_value_two_sided": mcnemar_exact_p(b, c),
        },
        "aggregate_pass_at_1_delta": agg_delta,
        "per_problem_delta": per_problem_delta,
        "hypothesis": "python_code improves accuracy over no_tool",
    }


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from discordant counts ``b`` and ``c``.

    Under H0 each discordant pair is a fair coin. p = 2 * P(X <= min(b, c)) with
    X ~ Binomial(n=b+c, 0.5), clamped to 1. Returns 1.0 when there are no
    discordant pairs (no evidence of a difference).
    """

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def format_report_markdown(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    lines = [
        "# VanillaWorkflow AIME paired report",
        "",
        f"- model: `{prov['model']}`  | config: `{prov['config_digest']}`  "
        f"| code: `{prov.get('code_sha') or 'n/a'}`",
        f"- seeds: {prov['seed_base']}..{prov['seed_base'] + prov['k'] - 1} (k={prov['k']})  "
        f"| runs: {prov['n_records']}",
        "",
        "## Per condition",
        "",
        "| condition | pass@1 | pass@k | problems | correct | unscoreable"
        " | tokens (c) | wall (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, summary in report["conditions"].items():
        lines.append(
            f"| {name} | {summary['pass_at_1']:.3f} | {summary['pass_at_k']:.3f} | "
            f"{summary['n_problems']} | {summary['n_correct']} | {summary['n_unscoreable']} | "
            f"{summary['tokens']['completion']} | {summary['wall_seconds']:.1f} |"
        )

    if "paired" in report:
        paired = report["paired"]
        mc = paired["mcnemar"]
        lines += [
            "",
            "## Paired: python_code vs no_tool",
            "",
            f"- aggregate pass@1 delta: **{paired['aggregate_pass_at_1_delta']:+.3f}**",
            f"- paired trials: {paired['n_paired_trials']}  |"
            f" discordant b(py only)={mc['b_python_only_correct']},"
            f" c(no_tool only)={mc['c_no_tool_only_correct']}",
            f"- McNemar exact two-sided p = {mc['p_value_two_sided']:.4g}",
            f"- hypothesis: {paired['hypothesis']}",
        ]
    return "\n".join(lines) + "\n"


def _rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def _mean(values) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
