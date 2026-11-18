# Math Evaluation Settings

| Setting | Value |
| --- | --- |
| Agent | Pi Coding Agent `0.85.1` |
| Model | `qwen3.8-27b-fp8` |
| Base URL | `http://127.0.0.1:19400/v1` |
| Reasoning effort | `medium` |
| Temperature | `1` |
| Top-p | `0.95` |
| Generation seed | `0` |
| Client context | `131072` tokens (`contextWindow` and `session.context_limit`) |
| Max output | Remaining context |
| Pi compaction | Enabled |
| `reserveTokens` | `16384` |
| `keepRecentTokens` | `20000` |

## Benchmarks

- [ALE-Bench](ale_bench.md)
- [AIME 2026](../../guides/reasoning/runtime-and-workflows.md#running-the-aime-2026-examples)
- [HorizonMath](../../../examples/math/horizon_math/README.md)
- [AlgoTune](../../../examples/math/algotune/README.md)
