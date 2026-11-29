"""Search-loop rewards; never rewrite the official FlashInfer evidence."""

import re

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


def compiler_locations(traces, source):
    """Project only caret-marked expressions verified against the frozen candidate.

    Triton's `at N:M` is relative to a JIT function, not the submitted file. Do
    not relabel it as a file line or expose surrounding evaluator stack/inputs.
    """
    source_lines = source.splitlines()
    locations = []
    for trace in traces:
        evaluation = trace.get("evaluation") or {}
        if evaluation.get("status") not in {"COMPILE_ERROR", "RUNTIME_ERROR"}:
            continue
        log = str(evaluation.get("log", ""))
        marker = "triton.compiler.errors.CompilationError:"
        if marker not in log:
            continue
        lines = log.rsplit(marker, 1)[1].splitlines()
        for index, line in enumerate(lines):
            if index == 0 or not re.fullmatch(r"\s*\^+\s*", line):
                continue
            expression = lines[index - 1].strip()
            if not expression or len(expression) > 500:
                continue
            matched = [n for n, text in enumerate(source_lines, 1) if text.strip() == expression]
            if matched:
                location = {"source_lines": matched[:6], "expression": expression}
                if location not in locations:
                    locations.append(location)
                    if len(locations) == 6:
                        return locations
    return locations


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
        # This Triton exception has no "Error:" suffix. Keep the resource
        # requirement without copying evaluator paths, inputs or trailing logs.
        resource = re.search(
            r"^\s*triton\.runtime\.errors\.OutOfResources: out of resource: shared memory, "
            r"Required: ([0-9]{1,20}), Hardware limit: ([0-9]{1,20})\.",
            log,
            re.MULTILINE,
        )
        if resource and evaluation.get("status") in EXECUTION_FAILURES:
            summary = (
                f"Triton OutOfResources: shared memory requires {resource[1]} bytes; "
                f"hardware limit is {resource[2]} bytes. Reduce block sizes or num_stages."
            )
            if summary not in summaries:
                summaries.append(summary)
            continue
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
