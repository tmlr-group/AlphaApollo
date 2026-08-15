"""Build the authoritative Gate-2 report from ALL result.json cells on disk.

Unlike each runner's partial report.json (which only sees its own shard), this
aggregates every completed cell in the workdir into one unified k=32 report.

    python -m alphaapollo.workflows.evaluation.final_report <workdir> [--out <workdir>]

Writes <out>/report.json and <out>/report.md, prints the markdown and a coverage
line (how many of the expected 1920 cells are present, and any digest split).
"""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from alphaapollo.workflows.evaluation.report import build_report, format_report_markdown
from alphaapollo.workflows.evaluation.run.runner import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
    RESULT_SCHEMA_VERSION,
    RunRecord,
)
from alphaapollo.workflows.evaluation.trajectory_metrics import (
    TrajectoryEvidenceError,
    refresh_trajectory_metrics,
)

root = Path(sys.argv[1])
out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else root

# Decoding settings for this run (the Gate-2 config; #158 report field 10). These
# are not embedded per-trajectory, so they are supplied here from the run config.
DECODING = {
    "temperature": 0.6,
    "solver_max_tokens": 24576,
    "verifier_max_tokens": 16384,
    "max_rounds": 2,
    "solver_max_turns": 6,
    "verifier_max_turns": 6,
}

# Trajectory-scan pass: aggregate typed tool-failure codes (#158 field: sandbox,
# timeout, and cancellation failures). ToolFailed events carry a typed `code` and
# `stage`; we bucket by (actor, stage, code) so parse-stage model errors are
# distinguished from real sandbox/timeout/cancellation execution failures.
fail_codes: Counter = Counter()
fail_by_actor: dict[str, Counter] = defaultdict(Counter)


def _scan_traj(traj_path: Path) -> None:
    try:
        lines = traj_path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        if not line.strip() or '"ToolFailed"' not in line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") != "ToolFailed":
            continue
        p = e.get("payload", {})
        # Two ToolFailed payload shapes exist: (a) top-level stage/code/actor, and
        # (b) a rejected_tool_call shape with role + nested request.{stage,code}.
        req = p.get("request") or {}
        code = p.get("code") or req.get("code") or "unknown"
        stage = p.get("stage") or req.get("stage") or "unknown"
        actor = p.get("actor") or p.get("role") or "unknown"
        fail_codes[f"{stage}:{code}"] += 1
        fail_by_actor[actor][f"{stage}:{code}"] += 1


records = []
digests = Counter()
model = "?"
seed_min, seed_max = None, None
schema_mismatches: list[Path] = []
trajectory_mismatches: list[tuple[Path, str]] = []
metrics_evidence_statuses: Counter = Counter()
for rp in sorted(root.glob("*/p*/sample-*/result.json")):
    try:
        d = json.loads(rp.read_text())
    except (OSError, ValueError):
        continue
    # Keep the report's disk boundary identical to batch resume. A pre-#170 row
    # has no Python-specific counters, so accepting it would either fail with a
    # KeyError or, worse, turn missing values into zero and bias repair metrics.
    if d.get("result_schema_version") != RESULT_SCHEMA_VERSION:
        schema_mismatches.append(rp)
        continue
    traj_path = rp.parent / "traj.jsonl"
    # Validate and re-reduce BEFORE reading the status: the refresh is what decides
    # whether a `complete` claim survives contact with the ledger, and a row too old to
    # carry a status is rejected here by its missing trajectory_schema_version rather
    # than having a status guessed for it.
    try:
        d, refreshed = refresh_trajectory_metrics(d, traj_path)
    except TrajectoryEvidenceError as exc:
        trajectory_mismatches.append((rp, str(exc)))
        continue
    evidence_status = d.get("metrics_evidence_status")
    if evidence_status == METRICS_EVIDENCE_UNAVAILABLE:
        trajectory_mismatches.append((rp, "metrics evidence is unavailable"))
        continue
    if evidence_status not in {METRICS_EVIDENCE_COMPLETE, METRICS_EVIDENCE_PARTIAL}:
        trajectory_mismatches.append((rp, f"unknown metrics evidence status {evidence_status!r}"))
        continue
    if refreshed:
        tmp = rp.with_name(f"{rp.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
        os.replace(tmp, rp)
    metrics_evidence_statuses[evidence_status] += 1
    _scan_traj(traj_path)
    digests[d.get("config_digest", "?")] += 1
    seed = d["seed"]
    seed_min = seed if seed_min is None else min(seed_min, seed)
    seed_max = seed if seed_max is None else max(seed_max, seed)
    records.append(
        RunRecord(
            problem_id=d["problem_id"],
            problem_index=d["problem_index"],
            condition=d["condition"],
            seed=seed,
            final_answer=d["final_answer"],
            correct=d["correct"],
            verdict=d["verdict"],
            rounds=d["rounds"],
            termination_reason=d["termination_reason"],
            solver_tool_calls=d["solver_tool_calls"],
            verifier_tool_calls=d["verifier_tool_calls"],
            solver_tool_failures=d["solver_tool_failures"],
            verifier_tool_failures=d["verifier_tool_failures"],
            solver_python_tool_failures=d["solver_python_tool_failures"],
            verifier_python_tool_failures=d["verifier_python_tool_failures"],
            solver_python_tool_repairs=d["solver_python_tool_repairs"],
            verifier_python_tool_repairs=d["verifier_python_tool_repairs"],
            prompt_tokens=d["prompt_tokens"],
            completion_tokens=d["completion_tokens"],
            wall_seconds=d["wall_seconds"],
            trajectory_location=d["trajectory_location"],
            resumed=True,
            plan_mode=d.get("plan_mode"),
            n_branches=d.get("n_branches"),
            vote=d.get("vote"),
            retries_exhausted=(
                tuple(d["retries_exhausted"]) if d.get("retries_exhausted") else None
            ),
            metrics_evidence_status=evidence_status,
            metrics_evidence_gaps=tuple(d.get("metrics_evidence_gaps", ())),
        )
    )

if schema_mismatches or trajectory_mismatches:
    print(
        "refusing to mix incompatible result.json/trajectory evidence; "
        f"expected result_schema_version={RESULT_SCHEMA_VERSION}",
        file=sys.stderr,
    )
    for path in schema_mismatches[:10]:
        print(f"- {path}", file=sys.stderr)
    if len(schema_mismatches) > 10:
        print(f"- ... and {len(schema_mismatches) - 10} more", file=sys.stderr)
    for path, reason in trajectory_mismatches[:10]:
        print(f"- {path}: {reason}", file=sys.stderr)
    if len(trajectory_mismatches) > 10:
        print(f"- ... and {len(trajectory_mismatches) - 10} more", file=sys.stderr)
    print(
        "rerun cells whose trajectory evidence is missing/old; reducer-only "
        "versions are refreshed automatically",
        file=sys.stderr,
    )
    sys.exit(2)

if not records:
    print("no completed cells yet")
    sys.exit(0)

# Coverage: every (problem, condition, seed) cell should be unique and present.
keys = {(r.problem_index, r.condition, r.seed) for r in records}
k = (seed_max - seed_min + 1) if seed_min is not None else 0
n_problems = len({r.problem_index for r in records})
n_conditions = len({r.condition for r in records})
expected = n_problems * n_conditions * k
digest = digests.most_common(1)[0][0]

report = build_report(
    records,
    model=model,
    config_digest=digest,
    seed_base=seed_min or 0,
    k=k,
    code_sha=None,
    decoding=DECODING,
)
# Attach the typed tool-failure breakdown scanned from trajectories.
report["tool_failure_breakdown"] = {
    "by_stage_code": dict(fail_codes),
    "by_actor": {a: dict(c) for a, c in fail_by_actor.items()},
}
report["metrics_evidence"] = {
    "statuses": dict(metrics_evidence_statuses),
    "cost_metrics_are_lower_bounds": bool(metrics_evidence_statuses[METRICS_EVIDENCE_PARTIAL]),
}

out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
md = format_report_markdown(report)
# Append the trajectory-scanned failure breakdown to the markdown (sandbox/timeout/
# cancellation vs parse-stage model errors) -- #158 required report field.
fb_lines = ["", "## Tool failure breakdown (typed, from trajectories)", ""]
if fail_codes:
    fb_lines += ["| stage:code | count |", "|---|---|"]
    for key, n in fail_codes.most_common():
        fb_lines.append(f"| {key} | {n} |")
    # Precise buckets (#158 asks specifically for sandbox/timeout/cancellation).
    stc = {
        k2: v
        for k2, v in fail_codes.items()
        if any(t in k2 for t in ("timeout", "cancel", "sandbox"))
    }
    nonzero = {k2: v for k2, v in fail_codes.items() if "nonzero_exit" in k2}
    parse = {k2: v for k2, v in fail_codes.items() if k2.startswith("parse")}
    other = {
        k2: v
        for k2, v in fail_codes.items()
        if k2 not in stc and k2 not in nonzero and k2 not in parse
    }
    fb_lines += [
        "",
        f"- sandbox / timeout / cancellation failures: {sum(stc.values())} ({stc or 'none'})",
        f"- execution nonzero-exit (model code ran, exited nonzero): {sum(nonzero.values())}",
        f"- parse / model-side rejected calls: {sum(parse.values())}",
        f"- other: {sum(other.values())} ({other or 'none'})",
    ]
else:
    fb_lines.append("- no tool failures recorded")

# The evidence status belongs in the markdown too, not only in report.json: the
# markdown is what gets read, and a table that silently pools lower-bound rows with
# fully-evidenced ones reads as an exact cost measurement.
n_partial = metrics_evidence_statuses[METRICS_EVIDENCE_PARTIAL]
fb_lines += ["", "## Metrics evidence", ""]
fb_lines += ["| status | cells |", "|---|---|"]
for status, count in sorted(metrics_evidence_statuses.items()):
    fb_lines.append(f"| {status} | {count} |")
if n_partial:
    fb_lines += [
        "",
        f"- **{n_partial} cell(s) carry PARTIAL evidence.** Their run ended before the "
        "trajectory was complete (a typed error, or an Environment that could not "
        "persist an event), so every cost-shaped column above -- tool calls, tool "
        "failures, Python repairs, prompt/completion tokens -- is a LOWER BOUND for "
        "this workdir, not an exact total.",
        "- Repair rates are affected the most: a partial cell can contribute a Python "
        "failure whose follow-up attempt never happened, so `repair_success_rate` is "
        "biased downward wherever partial cells cluster. Rerun those cells before "
        "quoting the feedback ablation.",
    ]
else:
    fb_lines.append("")
    fb_lines.append("- every cell has complete evidence; cost columns are exact")
md = md + "\n".join(fb_lines) + "\n"
(out / "report.md").write_text(md, encoding="utf-8")
print(md)
print(
    f"\n[coverage] cells={len(records)} unique={len(keys)} "
    f"problems={n_problems} conditions={n_conditions} k={k} expected={expected}"
)
print(f"[digests] {dict(digests)}")
