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

[Official inputs and judge setup](../../../examples/math/ale_bench/README.md#repository-local-official-inputs)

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
| Target context window | 131,072 tokens (input + output) |

Send the model, reasoning effort and sampling parameters explicitly in each
generation request.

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
| Turns per round | At most 128 agent turns |
| Tools | Pi file and shell tools, no separate tool-call cap |
| Tool limits | Bash timeout 600 seconds per call, Pi tool output defaults |
| Pi context window | `contextWindow=131072` in Pi's `models.json` |
| Compaction | `enabled=true`, `reserveTokens=16384`, `keepRecentTokens=20000` |
| Round state | Fresh conversation in the same task workspace, with the latest source and previous round's public feedback |
| Public evaluation | All 50 official public cases (seeds 0–49) per round, up to 250 case evaluations per task |
| Private evaluation | All private cases once, using the candidate with the best eligible 50-case public score |

## Apollo

| Setting | Value |
| --- | --- |
| Agent | Pi Coding Agent `1.5.0` through Apollo (`type: external`, `agent: pi`) |
| Rounds per task | 5 (1 initial proposal + 4 revisions) |
| Turns per round | `session.max_turns: 128`, reset for each round |
| Tools | 12 Apollo tools exposed to Pi through MCP, with 8,192 bytes of output per stream |
| Round timeout | `session.timeout_s=null` |
| Pi model context | `models.json` sets `contextWindow=131072` for Pi's estimated token budget and compaction |
| Compaction | `enabled=true`, `reserveTokens=16384`, `keepRecentTokens=20000` |
| Round state | Reuse one Pi conversation and workspace per task. Add the new public feedback to that conversation before each revision. |
| Public evaluation | All 50 official public cases (seeds 0–49) per round, up to 250 case evaluations per task |
| Private evaluation | All private cases once, using the candidate with the best eligible 50-case public score |

[Apollo + Pi ALE configuration](../../../examples/math/ale_bench/config_apollo_pi.yaml)

These are the current experiment settings, not the settings of the historical
256K results in [results.md](results.md). See that page for the reproduction
boundary and the full-task preparation/run commands.

### Apollo tools in Pi

Apollo exposes the 12 tools below to Pi through MCP. `tool_mode: no_builtin`
keeps the Apollo grants as the tool set for this method.

```yaml
environment:
  type: none

runtimes:
  solver:
    type: external
    options:
      agent: pi
      model: qwen3.8-27b-fp8
      candidate_file: solution.cpp
      # Required with tool_mode no_builtin; read from ALE_WORKSPACE_TOOL_IMAGE.
      workspace_tool_image: sha256:<local image ID with Python and a C++20 compiler>
      reuse_workspace: true
      reuse_session: true
      max_observation_stream_bytes: 8192
      tools:
        - read
        - write
        - edit
        - bash
        - grep
        - find
        - ls
        - python_execute
        - cgal_surface_remesh
        - sage_execute
        - regina_inspect
        - regina_propose_or_apply
      session:
        tool_mode: no_builtin
        max_turns: 128
        timeout_s: null
```

The file/shell tools run in rootless Podman from `workspace_tool_image`, with
only the task workspace mounted at `/workspace`, so `solution.cpp` reaches the
candidate snapshot. Export `ALE_WORKSPACE_TOOL_IMAGE` before `prepare_math`;
without it the run stops at startup.
The MCP bridge uses a 600-second timeout per tool call for this grant.
[Math tool configuration](../../../examples/math/TOOLS.md#external-agent-configuration)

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
