"""Reference-only phase: never compile, import or execute candidate code."""

import json
from pathlib import Path

from score_one import load_task


def main():
    import reference_cache
    from alphadiana.benchmarks.flashinfer_bench import FlashInferScorer
    from evaluation_policy import apply_policy
    from flashinfer_bench.bench.runner.isolated_runner import SubprocessWorker
    from flashinfer_bench.data import Workload

    task, job = load_task()
    scorer = FlashInferScorer()
    scorer.setup({"allow_execution": True})
    try:
        scorer.validate_task(task)
        runtime = scorer._runtime
        apply_policy(runtime, job)
        env = reference_cache.environment()
        reference_cache.install(env, prepare=True)
        binding = task.metadata["flashinfer"]
        definition = runtime.Definition.model_validate(binding["definition"])
        worker = SubprocessWorker("cuda:0")
        entries = []
        for trace in binding["workloads"]:
            workload = Workload.model_validate(trace["workload"])
            key = reference_cache.identity(env, definition, workload, runtime.config)
            # A prepared entry needs no new reference execution until candidate scoring.
            entry = reference_cache.read_entry("/reference-cache", key)
            if entry is None:
                handle = worker.run_ref(definition, workload, runtime.config, Path("/dataset"))
                worker.release(handle)
            entries.append(reference_cache.digest(key))
        Path("/output/preparation.json").write_text(
            json.dumps({"environment": env, "keys": entries})
        )
    finally:
        scorer.teardown()


if __name__ == "__main__":
    main()
