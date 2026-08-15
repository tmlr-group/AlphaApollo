# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Render a finished report for a human reader.

Presentation only: every number here is already decided by ``aggregate``. Keeping
the two apart means a change to how results are *displayed* can never quietly
change what was *measured*.

Rates are computed from the counts rather than stored, and an undefined rate
(zero denominator) renders as absent rather than as zero, so an unmeasured
condition is never mistaken for a failing one.
"""

from __future__ import annotations

from typing import Any

from alphaapollo.common.trajectory.metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
)
from alphaapollo.workflows.evaluation.report.aggregate import (
    _MAX_VOTE_ROWS,
)

__all__ = ["format_report_markdown"]


def format_report_markdown(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    lines = [
        "# AlphaApollo Workflow AIME paired report",
        "",
        f"- model: `{prov['model']}`  | config: `{prov['config_digest']}`  "
        f"| code: `{prov.get('code_sha') or 'n/a'}`",
        f"- seeds: {prov['seed_base']}..{prov['seed_base'] + prov['k'] - 1} (k={prov['k']})  "
        f"| runs: {prov['n_records']}",
        f"- decoding: `{prov.get('decoding') or 'n/a'}`",
        f"- trajectories: {prov.get('trajectory_note', 'per-record traj.jsonl')}",
        "",
        "## Per condition",
        "",
        "| condition | pass@1 | pass@32 | problems | correct | unscoreable | typed-fail (err) |"
        " max-turns | revised | tokens (c) | token evidence | wall (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, summary in report["conditions"].items():
        token_evidence = summary["tokens"]
        evidence_counts = token_evidence.get(
            "evidence_counts",
            {
                METRICS_EVIDENCE_COMPLETE: summary.get("n_runs", 0),
                METRICS_EVIDENCE_PARTIAL: 0,
                METRICS_EVIDENCE_UNAVAILABLE: 0,
            },
        )
        evidence_label = token_evidence.get("evidence_status", METRICS_EVIDENCE_COMPLETE)
        if token_evidence.get("counts_are_lower_bounds", False):
            evidence_label += (
                " (lower bound; "
                f"complete={evidence_counts[METRICS_EVIDENCE_COMPLETE]}, "
                f"partial={evidence_counts[METRICS_EVIDENCE_PARTIAL]}, "
                f"unavailable={evidence_counts[METRICS_EVIDENCE_UNAVAILABLE]})"
            )
        lines.append(
            f"| {name} | {summary['pass_at_1']:.3f} | {summary['pass_at_k']:.3f} | "
            f"{summary['n_problems']} | {summary['n_correct']} | {summary['n_unscoreable']} | "
            f"{summary['n_error_runs']} | {summary['n_max_turns_runs']} | "
            f"{summary['n_revised_runs']} | "
            f"{summary['tokens']['completion']} | {evidence_label} | "
            f"{summary['wall_seconds']:.1f} |"
        )

    lines += [
        "",
        "## Verifier verdicts and revisions (per condition)",
        "",
        "| condition | verdict counts | total verifier rounds | revised runs |",
        "|---|---|---|---|",
    ]
    for name, summary in report["conditions"].items():
        v = summary["verifier"]
        vc = ", ".join(f"{k}={n}" for k, n in sorted(v["verdict_counts"].items()))
        lines.append(
            f"| {name} | {vc or 'n/a'} | {v['total_verifier_rounds']} | "
            f"{summary['n_revised_runs']} |"
        )

    lines += [
        "",
        "## Tool use (per role, per condition)",
        "",
        "| condition | solver calls/run | solver runs-with-call | solver success |"
        " verifier calls/run | verifier runs-with-call | verifier success |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, summary in report["conditions"].items():
        t = summary["tool"]
        lines.append(
            f"| {name} | {t['solver_calls_per_run']:.3f} | {t['solver_runs_with_call_frac']:.3f} |"
            f" {t['solver_success_rate']:.3f} | {t['verifier_calls_per_run']:.3f} |"
            f" {t['verifier_runs_with_call_frac']:.3f} | {t['verifier_success_rate']:.3f} |"
        )

    lines += _plan_mode_markdown(report.get("plan_mode"))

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
            f" c(no_tool only)={mc['c_no_tool_only_correct']}"
            f"  | dropped unscoreable pairs: {mc['dropped_unscoreable_pairs']}",
            f"- McNemar exact two-sided p = {mc['p_value_two_sided']:.4g}",
            f"- hypothesis: {paired['hypothesis']}",
            "",
            "### Per-problem correct counts and delta",
            "",
            "| problem | no_tool correct | python_code correct | pass@1 delta |",
            "|---|---|---|---|",
        ]
        no_pp = report["conditions"]["no_tool"]["per_problem"]
        py_pp = report["conditions"]["python_code"]["per_problem"]
        deltas = paired["per_problem_delta"]
        for pid in sorted(deltas, key=lambda p: no_pp.get(p, {}).get("n_correct", 0)):
            no_c = no_pp.get(pid, {}).get("n_correct", 0)
            py_c = py_pp.get(pid, {}).get("n_correct", 0)
            lines.append(f"| {pid} | {no_c} | {py_c} | {deltas[pid]['delta']:+.3f} |")
    return "\n".join(lines) + "\n"


def _plan_mode_markdown(plan_mode: dict[str, Any] | None) -> list[str]:
    """Render the plan-mode section; empty for a vanilla report (key absent)."""

    if not plan_mode:
        return []
    modes = ", ".join(f"{name}={n}" for name, n in plan_mode["modes"].items())
    branches = ", ".join(str(b) for b in plan_mode["branches_per_run"]) or "n/a"
    lines = [
        "",
        "## Plan mode",
        "",
        f"- runs by mode: {modes}  | vanilla runs: {plan_mode['n_vanilla_runs']}",
        f"- branches per run: {branches}  | total branch runs: {plan_mode['total_branches']}",
    ]
    exhausted = plan_mode.get("retries_exhausted")
    if exhausted:
        # Stated in the summary, not buried in the JSON: a reader scanning the report
        # has to see that some answers came out of a verifier that never passed.
        lines.append(
            f"- **retries exhausted: {exhausted['n_runs']} run(s)** answered without ever "
            f"passing their verifier ({exhausted['n_correct']} still correct) — these are "
            "not clean solves"
        )
    consensus = plan_mode.get("consensus")
    if not consensus:
        return lines
    lines += [
        f"- votes: {consensus['n_votes']}  | unanimous: {consensus['n_unanimous']}"
        f"  | split: {consensus['n_split']}  | no winner: {consensus['n_no_winner']}"
        f"  | with abstentions: {consensus['n_with_abstentions']}",
        "",
        "### Consensus votes (per run)",
        "",
        "| condition | problem | seed | winner | groups (answer x votes) | abstained |",
        "|---|---|---|---|---|---|",
    ]
    for row in consensus["runs"][:_MAX_VOTE_ROWS]:
        groups = (
            ", ".join(f"{group['answer']} x{group['count']}" for group in row["groups"]) or "none"
        )
        abstained = ",".join(str(i) for i in row["abstained"]) or "-"
        lines.append(
            f"| {row['condition']} | {row['problem_id']} | {row['seed']} | "
            f"{row['winner'] if row['winner'] is not None else 'none'} | {groups} | {abstained} |"
        )
    if len(consensus["runs"]) > _MAX_VOTE_ROWS:
        lines.append(f"\n_{len(consensus['runs']) - _MAX_VOTE_ROWS} further votes in report.json_")
    return lines
