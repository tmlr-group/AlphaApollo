# Math Evaluation Settings

Math evaluations use each benchmark's official judge. This page defines the
settings shared across Math runs. Task sets, feedback rounds and final scoring
are defined in the benchmark notes.

## Shared settings

Use the [shared agent and model profile](../shared_setting.md) as the reference
for newly aligned Math runs. It specifies Pi Coding Agent 0.85.1 where Pi is the
harness, Qwen3.8 27B FP8 with medium thinking, temperature 1, top_p 0.95 and
generation seed 0.

| Setting | Math evaluation |
| --- | --- |
| Inference | Shared Qwen gateway, with the same resolved model and sampling settings for comparable methods |
| Context | 131,072 tokens at the client. Allocate output from the remaining context |
| Pi compaction | Enabled with `reserveTokens=16384` and `keepRecentTokens=20000`. Record compaction calls and token usage |
| Task setup | Use the same pinned dataset, task IDs and number of independent repetitions for every method in a comparison. Start each task and independent repetition with a fresh workspace |
| Budgets | Record the number of proposals and the limits for model calls, tool calls and elapsed time at their respective scopes |
| Execution | Set task concurrency and judge concurrency independently. Record both, together with the evaluator version and execution environment |

For Pi, set the model's `contextWindow` and `session.context_limit` to 131072
and verify the gateway's token counts. Use the same generation seed across
matched methods and record benchmark seeds separately.
See the [shared gateway settings](../shared_setting.md#qwen-server) and
[Pi context and compaction guide](../../guides/reasoning/external-agent-tool-bridge.md#pi-context-compaction-and-accounting).

## Benchmark protocols

| Benchmark | Protocol |
| --- | --- |
| ALE-Bench | [Task coverage, Direct and iterative methods, validation and final scoring](ale_bench.md) |
| AIME 2026 | [Answer evaluation and tool variants](../../guides/reasoning/runtime-and-workflows.md#running-the-aime-2026-examples) |
| HorizonMath | [Official evaluator and Math Workflow recipes](../../../examples/math/horizon_math/README.md) |
| AlgoTune | [Correctness and runtime evaluation](../../../examples/math/algotune/README.md) |

Use a single task to check the full submission and scoring path. For iteration
on a subset, save the exact task IDs before comparing methods. Use the official
catalog for full coverage. The [native evaluation guide](../../../examples/math/EVALUATION.md)
describes task selection, preparation and execution.

For each run, retain the resolved configuration, code and model revisions,
the task manifest, candidate artifacts, and judge records. Report coverage,
official metrics, runtime and token usage, with submission failures and
infrastructure errors counted separately. Treat a change to the model, harness,
context policy or evaluation budget as a new run configuration.
