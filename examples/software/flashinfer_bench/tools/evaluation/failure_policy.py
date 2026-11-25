"""Search-loop rewards; never rewrite the official FlashInfer evidence."""

INFRASTRUCTURE_MARKERS = (
    "cuda out of memory",
    "cuda error: out of memory",
    "no space left on device",
    "no cuda gpus are available",
    "cuda driver version is insufficient",
    "failed to initialize nvml",
    "connection refused",
    "modulenotfounderror",
    "reference execution failed",
    "reference failed",
    "baseline failed",
    # Triton discovers libcuda through this host tool before candidate execution.
    # A missing sandbox mount must not become model-facing repair feedback.
    "no such file or directory: '/sbin/ldconfig'",
)
EXECUTION_FAILURES = {"COMPILE_ERROR", "RUNTIME_ERROR", "TIMEOUT"}
NORMAL_STATUSES = {"PASSED", "INCORRECT_NUMERICAL", "INCORRECT_SHAPE", "INCORRECT_DTYPE"}


def failure_feedback(report, traces):
    """Accept complete failed evaluations as zero search reward, not valid scores.

    Missing/foreign evidence and identifiable infrastructure errors still block.
    An unclassified execution failure remains unclassified in the official report.
    """
    if report.get("scorable") is True:
        return None
    if report.get("category") == "candidate_format_error":
        return {
            "search_reward": 0.0,
            "failure_kind": "candidate_format_error",
            "error_summaries": [str(report.get("candidate_error", ""))[:1500]],
        }
    rows = report.get("workloads", [])
    expected = report.get("expected_workloads")
    if not expected or len(rows) != expected or report.get("observed_traces") != expected:
        raise RuntimeError("Incomplete official coverage; cannot consume an evolution round")
    if report.get("trace_errors") or len(traces) != expected:
        raise RuntimeError("Invalid official trace identity or count")
    if report.get("counts", {}).get("infrastructure_or_adapter", 0):
        raise RuntimeError("Official report identifies infrastructure/adapter failure")
    statuses = {row.get("status") for row in rows}
    if not statuses <= EXECUTION_FAILURES | NORMAL_STATUSES or not statuses & EXECUTION_FAILURES:
        raise RuntimeError("Unsupported incomplete evaluation")
    summaries = []
    for trace in traces:
        evaluation = trace.get("evaluation") or {}
        log = str(evaluation.get("log", ""))
        if any(marker in log.lower() for marker in INFRASTRUCTURE_MARKERS):
            raise RuntimeError("Infrastructure failure retained; inspect official trace")
        # Only exception descriptions, not inputs, workload UUIDs or full stacks.
        lines = [
            line.strip()
            for line in log.splitlines()
            if "Error:" in line or "Exception:" in line or "AssertionError" in line
        ]
        if lines:
            summary = lines[-1][:1500]
            tail = log.strip().splitlines()[-1].strip()
            if tail and tail != lines[-1] and not tail.startswith("File "):
                summary += " " + tail[:1000]
            if summary not in summaries:
                summaries.append(summary)
    return {
        "search_reward": 0.0,
        "failure_kind": "official_execution_failure",
        "error_summaries": summaries[:6],
    }
