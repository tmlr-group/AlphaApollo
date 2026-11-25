"""Frozen Diana/official scorer entrypoint. GPU resource retries are outside it."""

import json
from pathlib import Path


def load_task():
    import memory_lifecycle
    import torch

    memory_lifecycle.install()
    from alphadiana.benchmarks.flashinfer_bench import FlashInferBenchmark

    job = json.loads(Path("/output/job.json").read_text())
    # Actual seeded kernel witness, once per isolated process and outside timing.
    torch.manual_seed(0)
    x = torch.randn(16, 16, device="cuda")
    y = x @ x
    assert torch.allclose(y.cpu(), x.cpu() @ x.cpu(), rtol=1e-4, atol=1e-4)
    Path("/output/kernel-witness.json").write_text(
        json.dumps(
            {
                "seed": 0,
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "passed": True,
            }
        )
    )
    del x, y
    torch.cuda.empty_cache()
    tasks = FlashInferBenchmark().load_tasks(
        {
            "dataset_root": "/dataset",
            "manifest_path": "/dataset/inventory-kda5.json",
            "stage": "full",
            "language": "triton",
        }
    )
    task = next(t for t in tasks if t.task_id == job["task_id"])
    binding = job["metadata"]["flashinfer"]
    expected = task.metadata["flashinfer"]
    for key in expected:
        if key not in ("prompt_version", "prompt_sha256"):
            assert binding[key] == expected[key], ("frozen task mismatch", key)
    task.metadata = job["metadata"]
    return task, job


def main():
    import reference_cache
    from alphadiana.benchmarks.flashinfer_bench import FlashInferScorer
    from alphadiana.harness.base import AgentResponse

    task, job = load_task()
    reference_cache.install(reference_cache.environment())
    response = AgentResponse(
        answer=job["answer"], raw_output=job["answer"], wall_time_sec=job["wall_time_sec"]
    )
    from nonfinite_evidence import scorer_type

    scorer = scorer_type(FlashInferScorer, job.get("evidence_encoding"))()
    scorer.setup({"allow_execution": True})
    try:
        scorer.validate_task(task)
        from evaluation_policy import apply_policy

        policy = apply_policy(scorer._runtime, job)
        Path("/output/evaluation-policy.json").write_text(json.dumps(policy, indent=2))
        result = scorer.score(task, response)
        result.metadata["experiment_evaluation_policy"] = policy
        result.metadata["reference_timing_policy"] = {
            "kind": "cached_reference_latency_fresh_correctness_and_candidate_timing",
            "events": [
                json.loads(line)
                for line in Path("/output/reference-cache-events.jsonl").read_text().splitlines()
            ]
            if Path("/output/reference-cache-events.jsonl").exists()
            else [],
        }
        out = {
            "correct": result.correct,
            "score": result.score,
            "metadata": result.metadata,
            "workspace_file_contents": response.workspace_file_contents,
        }
        temp = Path("/output/result.tmp")
        temp.write_text(json.dumps(out))
        temp.replace("/output/result.json")
    finally:
        scorer.teardown()


if __name__ == "__main__":
    main()
