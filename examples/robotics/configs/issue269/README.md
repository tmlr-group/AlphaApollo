# Issue 269 matched LIBERO-Pro comparison

The two launchers in `examples/robotics/` run the predeclared cases in strict
`C1`, `C2`, `C3`, `C4` order:

- `run_issue269_direct.sh` sends the original full instruction to frozen Pi0.5
  in a five-action receding-chunk loop and never creates an agent runtime.
- `run_issue269_codex_pi05_only.sh` uses `codex_via_pi` with model `gpt-5.5`,
  `thinking: low`, and exactly one Environment-owned tool: `vla_act`.

Both conditions use the same checked-in experiment contract, prepared row,
LIBERO-Pro package version, initial state, Pi0.5 identity, camera settings,
action chunk, and backend-owned success predicate. `finish`, perception,
analytic motion, native shell, Python, and filesystem tools are not granted.

## Prerequisites

Install AlphaApollo's development and MCP dependencies, the pinned LIBERO-Pro
runtime, and `pi` with working OpenAI Codex credentials. Start the frozen Pi0.5
MCP service separately with process and Torch seed `20260811`; the endpoint must
serve checkpoint revision `6222623f635769bfc73c9472e29fab9b7fd8e027` with the
five-action contract recorded in `libero_direct_pi05.yaml`.

Build the immutable bundle once on a machine with `rpent-liberopro==0.1.1`:

```bash
python -m examples.robotics.issue269.build_dataset \
  --output /path/to/issue269_libero_demo/v1
```

Copy that directory byte-for-byte to each experiment machine and verify it:

```bash
python -m examples.robotics.issue269.build_dataset \
  --output /path/to/issue269_libero_demo/v1 \
  --verify-only
```

The launchers only verify; they never build or modify prepared data.

## Run all four cases

Use a new `ISSUE269_RUN_ROOT` for each formal attempt. Completed case artifacts
are never overwritten.

```bash
export ISSUE269_DATASET_ROOT=/path/to/issue269_libero_demo/v1
export ISSUE269_RUN_ROOT=/path/to/runs/issue269-<run-id>
export ISSUE269_VLA_ENDPOINT=http://127.0.0.1:8002/mcp

./examples/robotics/run_issue269_direct.sh
./examples/robotics/run_issue269_codex_pi05_only.sh
```

For a controlled single-case launch (for example, when restarting the Pi0.5
service before every case), repeat `--case` only in declared order:

```bash
./examples/robotics/run_issue269_direct.sh --case C1
./examples/robotics/run_issue269_codex_pi05_only.sh --case C1
```

The same commands apply to C2-C4. A launcher records a runtime failure and then
continues to the next requested case, returning non-zero after all attempts so
negative and inconclusive results are retained instead of disappearing.

## Runtime outputs

Each condition writes under `$ISSUE269_RUN_ROOT/<condition>/`:

- `summary.json`;
- `workflow_results.jsonl` and `trajectories.jsonl`;
- Direct-only `vla_calls.jsonl`, including every instruction sent to Pi0.5;
- `artifacts/<case>/episode.json`, `trace.jsonl`, and `episode.mp4`;
- shared `case_manifest.json` at `$ISSUE269_RUN_ROOT`.

Machine-local paths, credentials, GPU assignments, and service endpoints remain
runtime environment variables and are not committed in either YAML file.
