"""Measure the real STATE artifact/receipt path with serial and concurrent callers.

This engineering benchmark uses released model inputs and never invokes an LLM
or protected TEST grader. It does not certify formal checkpoint eligibility.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.bio import load_state_model_binding
from alphaapollo.common.execution.bio.state_model import validate_digest_pinned_image_reference
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE
from alphaapollo.common.execution.tools.bio.state_runtime import (
    ResidentStateRuntime,
    StateExecutionSettings,
)
from alphaapollo.common.execution.tools.bio.vc import SandboxedVCPredictor


def fingerprint(store, prediction):
    import anndata as ad
    import numpy as np

    matrix = ad.read_h5ad(store.root / prediction.predicted_cells.location)
    digest = hashlib.sha256(np.ascontiguousarray(matrix.X).tobytes()).hexdigest()
    metadata = {
        "shape": list(matrix.shape),
        "obs_names": matrix.obs_names.tolist(),
        "var_names": matrix.var_names.tolist(),
        "obs": {name: matrix.obs[name].astype(str).tolist() for name in matrix.obs},
        "effects": prediction.data["effects"],
    }
    return {"matrix_sha256": digest, "metadata": metadata}


def benchmark_gpu(args, gpu, binding, candidates):
    root = args.out / gpu.replace("/", "_")
    root.mkdir(parents=True)
    references, rows = {}, []
    runtimes = []

    def record(row):
        rows.append(row)
        (root / "progress.json").write_text(
            json.dumps(
                {
                    "status": "running",
                    "runtimes": runtimes,
                    "measurements": rows,
                },
                indent=2,
                allow_nan=False,
            )
        )

    for mode in ("native", "resident", "resident_graph"):
        image = binding.image_reference if mode == "native" else args.optimized_image
        profile = VC_SANDBOX_PROFILE.with_overrides(image=image, gpus=(gpu,))
        runtime = None
        started = time.perf_counter()
        if mode != "native":
            runtime = ResidentStateRuntime(
                profile=profile,
                checkpoint_sha256=binding.checkpoint_sha256,
                model_spec_digest=binding.model_spec_digest,
                settings=StateExecutionSettings(mode=mode),
            ).start()
            profile = runtime.profile
        startup = time.perf_counter() - started
        print(f"{gpu}: {mode} ready ({startup:.2f}s)", flush=True)
        runtimes.append(
            {
                "mode": mode,
                "startup_seconds": startup,
                "manifest": runtime.manifest if runtime else None,
            }
        )
        try:

            def call(names, seed, label, *, mode=mode, profile=profile, runtime=runtime):
                # Purchases within an agent episode share its content-addressed
                # store, just as the formal workflow does. Every call still runs.
                session = (
                    label.rsplit("-", 1)[0] if label.startswith(("serial-", "agent-")) else label
                )
                store = ArtifactStore(root / mode / session)
                started = time.perf_counter()
                predictor = SandboxedVCPredictor(
                    artifact_store=store,
                    basal_path=args.basal,
                    candidate_tsv=args.candidates,
                    pert_col="gene",
                    control_perturbation="non-targeting",
                    gpus=(gpu,),
                    expected_checkpoint_sha256=binding.checkpoint_sha256,
                    expected_model_spec_digest=binding.model_spec_digest,
                    tool_contract_version=binding.runtime_binding.tool_contract_version,
                    gpu_count=1,
                    seed=seed,
                    profile=profile,
                    state_runtime=runtime,
                )
                prediction = predictor(
                    basal_artifact=predictor.basal_artifact,
                    candidate_ids=tuple(names),
                    request=ToolRequest(tool_id="state_predict", call_id=label, arguments={}),
                    context=ExecutionContext(session_id=session),
                )
                elapsed = time.perf_counter() - started
                actual = fingerprint(store, prediction)
                key = (tuple(names), seed)
                if key in references:
                    if actual != references[key]:
                        raise RuntimeError(f"native/eager/graph parity failed for {label}")
                elif mode != "resident_graph":
                    references[key] = actual
                else:
                    raise RuntimeError("graph result has no paired eager reference")
                return elapsed, prediction.data["effects"]

            # Real cold native oracle: bulk scout + two selected appends + singleton.
            oracle_jobs = [
                (candidates, 42, "oracle-scout"),
                (candidates[:5], 43, "oracle-append"),
                (list(reversed(candidates[:5])), 44, "oracle-reordered"),
                ([candidates[0]], 42, "oracle-singleton"),
            ]
            for names, seed, label in oracle_jobs:
                seconds, _ = call(names, seed, label)
                record({"mode": mode, "pattern": label, "seconds": seconds})
                print(f"{gpu}: {mode} {label} {seconds:.2f}s", flush=True)
            if mode == "native":
                continue  # Four native oracle calls; residency handles the sustained workload.
            for repeat in range(args.repeats):
                started = time.perf_counter()
                for index, candidate in enumerate(candidates):
                    call([candidate], 42 + index, f"serial-{repeat}-{index}")
                print(f"{gpu}: {mode} serial-100 repeat {repeat} finished", flush=True)
                record(
                    {
                        "mode": mode,
                        "pattern": "serial-100",
                        "repeat": repeat,
                        "seconds": time.perf_counter() - started,
                        "calls": 100,
                    }
                )
                started = time.perf_counter()
                seconds, _ = call(candidates, 42, f"bulk-{repeat}")
                record(
                    {
                        "mode": mode,
                        "pattern": "bulk-100",
                        "repeat": repeat,
                        "seconds": seconds,
                        "calls": 1,
                    }
                )

                def agent(index, *, repeat=repeat, call=call):
                    latency = []
                    names = candidates
                    for turn in range(3):
                        seconds, effects = call(
                            names, 1000 + index * 3 + turn, f"agent-{repeat}-{index}-{turn}"
                        )
                        latency.append(seconds)
                        names = sorted(effects, key=lambda name: (-effects[name], name))[:5]
                    return latency

                started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=args.agents) as pool:
                    latencies = [
                        value for values in pool.map(agent, range(args.agents)) for value in values
                    ]
                elapsed = time.perf_counter() - started
                record(
                    {
                        "mode": mode,
                        "pattern": "concurrent-agents",
                        "repeat": repeat,
                        "seconds": elapsed,
                        "calls": args.agents * 3,
                        "target_cells_per_second": args.agents * (100 + 5 + 5) * 8 / elapsed,
                        "median_call_seconds": statistics.median(latencies),
                        "p95_call_seconds": sorted(latencies)[
                            min(len(latencies) - 1, int(len(latencies) * 0.95))
                        ],
                    }
                )
        finally:
            if runtime is not None:
                runtime.close()
    return {
        "gpu": gpu,
        "status": "passed",
        "paired_matrix_metadata_effects": True,
        "runtimes": runtimes,
        "measurements": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--optimized-image", required=True)
    parser.add_argument("--basal", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.agents <= 128 or args.repeats < 1 or len(set(args.gpus)) != len(args.gpus):
        parser.error("agents must be 1..128, repeats positive and GPUs unique")
    binding = load_state_model_binding(args.binding)
    validate_digest_pinned_image_reference(args.optimized_image)
    if binding.gpu_count != 1:
        parser.error("benchmark requires a binding with one GPU per worker")
    if any(not path.is_file() or path.is_symlink() for path in (args.basal, args.candidates)):
        parser.error("benchmark inputs must be regular files, not symlinks")
    import anndata as ad

    basal = ad.read_h5ad(args.basal, backed="r")
    try:
        if (
            basal.n_obs != 64
            or "gene" not in basal.obs
            or set(basal.obs["gene"].astype(str)) != {"non-targeting"}
        ):
            parser.error("benchmark requires exactly 64 control cells")
        axis = json.dumps(basal.var_names.tolist(), separators=(",", ":"), ensure_ascii=False)
        if hashlib.sha256(axis.encode()).hexdigest() != binding.model_spec.gene_axis_digest:
            parser.error("benchmark basal gene axis differs from the binding")
    finally:
        basal.file.close()
    with args.candidates.open(newline="") as handle:
        manifest = list(csv.DictReader(handle, delimiter="\t"))
    candidates = [row["perturbation"] for row in manifest[:100]]
    if (
        len(candidates) != 100
        or len(set(candidates)) != 100
        or any(row["num_cells"] != "8" for row in manifest[:100])
    ):
        parser.error("benchmark requires 100 candidates with 8 target cells each")
    args.out.mkdir(parents=True, exist_ok=False)
    status = {
        "status": "running",
        "settings": {"agents": args.agents, "repeats": args.repeats},
        "native_image": binding.image_reference,
        "optimized_image": args.optimized_image,
        "basal_sha256": hashlib.sha256(args.basal.read_bytes()).hexdigest(),
        "candidates_sha256": hashlib.sha256(args.candidates.read_bytes()).hexdigest(),
    }
    path = args.out / "summary.json"
    try:
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            status["gpus"] = list(
                pool.map(lambda gpu: benchmark_gpu(args, gpu, binding, candidates), args.gpus)
            )
        status["status"] = "passed"
    except Exception as exc:
        status.update(status="failed", error=str(exc))
        raise
    finally:
        path.write_text(json.dumps(status, indent=2, allow_nan=False))
    print(json.dumps({"status": "passed", "summary": str(path)}))


if __name__ == "__main__":
    main()
