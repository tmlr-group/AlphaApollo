# ALE-Bench Evaluation Settings

## Benchmark

| Setting | Value |
| --- | --- |
| Task set | 40 tasks in official order, including 12 interactive tasks |
| Objective | 10 minimize, 30 maximize |
| Public cases | 50 per task, 2,000 total |
| Private cases | 45,600 total, with counts defined per task |
| Judge | ALE-Bench 1.6.1, revision `f7d927906dc1dcd860ee086e4560d576438b1354` |
| Submission | C++20, judge version `202301`, max 512 KiB of UTF-8 source |
| Compile timeout | 60 seconds |
| Judge container | 1 CPU quota (100 ms per 100 ms), 2 GiB memory, networking disabled |
| Judge workers | `num_workers=8`, `reuse_containers=true`. Up to 8 cases in parallel per evaluation |

[Official inputs and judge setup](../../../examples/math/ale_bench/README.md)

### Program limits per test case

All 40 tasks have a memory limit of 1,024 MiB.

| Time limit | Tasks |
| --- | --- |
| 2 s | All other 24 tasks |
| 3 s | `ahc004`, `ahc005`, `future-contest-2022-qual`, `ahc008`, `ahc011`, `ahc012`, `ahc030`, `ahc031`, `ahc033`, `ahc038`, `ahc040` |
| 5 s | `ahc001`, `ahc014`, `ahc016` |
| 6 s | `ahc017`, `ahc019` |

AtCoder publishes the limits on each task page, such as
[AHC002](https://atcoder.jp/contests/ahc002/tasks/ahc002_a). The
[official ALE-Bench task archives](https://huggingface.co/datasets/SakanaAI/ALE-Bench/tree/main)
store the values used by the judge in `<task_id>.zip` → `data.json` →
`constraints.time_limit` (seconds) and `constraints.memory_limit` (bytes).

The judge compares the larger of elapsed wall time and total CPU time to the
case time limit. The 1,024 MiB program limit is checked against peak resident
memory. [Container settings](https://github.com/SakanaAI/ALE-Bench/blob/f7d927906dc1dcd860ee086e4560d576438b1354/src/ale_bench/tool_wrappers/reusable_container_pool.py#L150-L166) ·
[Timing and memory checks](https://github.com/SakanaAI/ALE-Bench/blob/f7d927906dc1dcd860ee086e4560d576438b1354/src/ale_bench/tool_wrappers/case_runner.py#L1134-L1173).

## Model requests

| Setting | Value |
| --- | --- |
| Model and reasoning | `model=qwen3.8-27b-fp8`, `reasoning_effort=medium` |
| Sampling | `temperature=1`, `top_p=0.95`, `top_k=20`, `seed=0` |
| Context | 131,072 tokens per request, including input and output |
| Output limit | 131,072 minus the token count of the complete input |

Send the model, reasoning effort, sampling parameters and computed output token
limit explicitly in each generation request.

## Direct

| Setting | Value |
| --- | --- |
| Generation | 1 model call per task, 0 tool calls |
| Public evaluation | All 50 public cases on the generated submission |
| Private evaluation | All private cases on the same submission, once |

## Pi

| Setting | Value |
| --- | --- |
| Agent | Pi Coding Agent `1.5.0` |
| Rounds per task | 5 (1 initial proposal + 4 revisions) |
| Turns per round | At most 128 |
| Tools | Pi file and shell tools, no separate tool-call cap |
| Tool limits | Bash timeout 600 seconds per call, Pi tool output defaults |
| Context | Pi `models.json` sets `contextWindow=131072`. The Apollo Pi runtime sets `session.context_limit=131072` and computes the output budget |
| Compaction | `enabled=true`, `reserveTokens=16384`, `keepRecentTokens=20000` |
| Round state | Fresh conversation in the same task workspace, with the latest source and previous round's public feedback |
| Public evaluation | All 50 official public cases (seeds 0–49) per round, up to 250 case evaluations per task |
| Private evaluation | All private cases once, using the candidate with the best eligible 50-case public score |

## Apollo

| Setting | Value |
| --- | --- |
| Agent | Pi Coding Agent `1.5.0` through Apollo (`type: external`, `agent: pi`) |
| Rounds per task | 5 (1 initial proposal + 4 revisions) |
| Round budget | At most 128 agent turns through the experiment's Pi turn limiter |
| Round timeout | `session.timeout_s=null` |
| Pi model context | `models.json` sets `contextWindow=131072` for Pi's estimated token budget and compaction |
| Per-request context | Apollo run YAML sets `runtimes.<role>.options.session.context_limit=131072` and uses the provider's `/tokenize` count to set the output limit |
| Compaction | `enabled=true`, `reserveTokens=16384`, `keepRecentTokens=20000` |
| Round state | Fresh conversation in the same task workspace, with the latest source and full public feedback history |
| Public evaluation | All 50 official public cases (seeds 0–49) per round, up to 250 case evaluations per task |
| Private evaluation | All private cases once, using the candidate with the best eligible 50-case public score |

The stock external Pi runtime has no `max_turns` YAML field. The experiment
runner needs a Pi turn limiter.

## Scoring

Freeze the candidate source and its SHA-256 before judging. Pi and Apollo
submit the saved `solution.cpp`. Select by the task's public score direction
and keep the earlier eligible candidate on a tie. Keep private inputs and
feedback outside the model's conversation and workspace. For compilation
checks, use the official judge image, compiler flags and libraries.

Report private Performance, rank, verdict and case counts per task. Aggregate
Performance across matching task IDs, with the denominator and treatment of
missing submissions stated. Record judge and storage failures separately from
submission outcomes. Retry failed judging with the same frozen source and
retain the original failure record.

## Archive

[Previous FP8 256K settings](archive/ale-fp8-256k/settings.md) ·
[Results](archive/ale-fp8-256k/results.md)
