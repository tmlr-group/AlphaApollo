# Math Evaluation Settings

| Setting | Value |
| --- | --- |
| Agent | Pi Coding Agent `1.5.0` |
| Model and reasoning | `model=qwen3.8-27b-fp8`, `reasoning_effort=medium` |
| Sampling | `temperature=1`, `top_p=0.95`, `top_k=20`, `seed=0` |
| Context and output | `contextWindow=131072`, `session.context_limit=131072`, output capped by the remaining context |
| Pi compaction | `enabled=true`, `reserveTokens=16384`, `keepRecentTokens=20000` |

Send `model`, `reasoning_effort`, `temperature`, `top_p`, `top_k`, `seed`, and the
computed output token limit explicitly in each generation request.

## Benchmarks

- [ALE-Bench](ale_bench.md)
- [AIME 2026](../../guides/reasoning/runtime-and-workflows.md#running-the-aime-2026-examples)
- [HorizonMath](../../../examples/math/horizon_math/README.md)
- [AlgoTune](../../../examples/math/algotune/README.md)
