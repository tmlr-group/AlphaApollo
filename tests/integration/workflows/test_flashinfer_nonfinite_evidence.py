"""Non-finite diagnostics must survive export without becoming valid scores."""

import json
import math
import runpy
from pathlib import Path

import pytest
from alphadiana.benchmarks.flashinfer_bench.scorer import FlashInferScorer, summarize_traces
from alphadiana.harness.base import AgentResponse

HELPER = runpy.run_path(
    str(
        Path(__file__).resolve().parents[3]
        / "examples/software/flashinfer_bench/tools/evaluation/runtime/nonfinite_evidence.py"
    )
)


@pytest.mark.parametrize(
    "value,label", [(math.nan, "NaN"), (math.inf, "Infinity"), (-math.inf, "-Infinity")]
)
def test_real_scorer_export_preserves_nonfinite_failure(value, label):
    workloads = [{"workload": {"uuid": "w"}}]
    traces = [
        {
            "definition": "gemm",
            "solution": "candidate",
            "workload": workloads[0]["workload"],
            "evaluation": {
                "status": "INCORRECT_NUMERICAL",
                "correctness": {"max_absolute_error": value},
            },
        }
    ]
    response = AgentResponse(answer="unused")
    with pytest.raises(ValueError):
        FlashInferScorer._save(response, "traces.json", traces)
    adapted = HELPER["scorer_type"](FlashInferScorer, HELPER["ENCODING"])
    adapted._save(response, "traces.json", traces)
    encoded = json.loads(response.workspace_file_contents["flashinfer/traces.json"])
    sidecar = json.loads(response.workspace_file_contents["flashinfer/traces.json.nonfinite.json"])
    assert encoded[0]["evaluation"]["correctness"]["max_absolute_error"] == label
    assert sidecar == {
        "encoding": HELPER["ENCODING"],
        "values": [{"path": "$[0].evaluation.correctness.max_absolute_error", "value": label}],
    }
    assert not math.isfinite(traces[0]["evaluation"]["correctness"]["max_absolute_error"])
    original = summarize_traces("gemm", workloads, "candidate", traces)
    assert summarize_traces("gemm", workloads, "candidate", encoded) == original
    assert original["counts"]["candidate_incorrect"] == 1
    assert original["definition_passed"] is False
    # The opt-in adapter does not monkey-patch Diana's shared serializer.
    with pytest.raises(ValueError):
        FlashInferScorer._save(response, "original.json", traces)


def test_nonfinite_pass_metrics_are_not_promoted_by_encoding():
    workloads = [{"workload": {"uuid": "w"}}]
    traces = [
        {
            "definition": "gemm",
            "solution": "candidate",
            "workload": workloads[0]["workload"],
            "evaluation": {
                "status": "PASSED",
                "correctness": {},
                "performance": {
                    "latency_ms": 1.0,
                    "reference_latency_ms": 2.0,
                    "speedup_factor": math.nan,
                },
            },
        }
    ]
    for value in (traces, HELPER["encode"](traces)):
        report = summarize_traces("gemm", workloads, "candidate", value)
        assert report["scorable"] is False
        assert report["definition_passed"] is False
        assert report["workloads"][0]["status"] == "INVALID_PASS_METRICS"
