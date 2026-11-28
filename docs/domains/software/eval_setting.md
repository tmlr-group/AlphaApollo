# Software Evaluation Settings

Compare Direct, Pi, and Apollo on three FlashInfer-Bench GPU kernel tasks.
Each task-seed chain generates a candidate, receives correctness and timing
feedback, and revises its implementation over ten rounds.

## Shared settings

The model and context settings align with the
[ALE-Bench evaluation settings](../math/ale.md#model-requests). Software uses
native **Pi 1.5.0**; this does not change other domains or relabel older
experiment artifacts.

| Setting | FlashInfer-Bench |
|---|---|
| Agent | Direct; **Pi Coding Agent 1.5.0** through Diana; Apollo through its external-agent runtime |
| LLM | **Qwen3.8 27B FP8**; thinking **`medium`**; temperature **1**; top_p **0.95**; top_k **20**; `reasoning_effort=medium`; request seeds **0, 1, 2** |
| Context | **131,072 tokens**; ordinary generation receives the remaining context budget |
| Compaction | Enabled; `reserveTokens=16384`, `keepRecentTokens=20000` |
| Memory | Fresh Pi conversation each round; inherit workspace, candidate code and scoring feedback history |
| Inner budget | Pi/Apollo use at most **128 native assistant turns per round**, stopping earlier on native completion; Direct uses one generation |
| Outer budget | **10 rounds per definition**: one initial candidate and nine revisions |
| Samples | **3 seeds per definition**, one trajectory per seed |
| Generation concurrency | **9 task-seed chains per method**, up to **27** across three methods; chains advance independently |
| GPU evaluation | **One candidate at a time per evaluation GPU**, on an uncontended **NVIDIA A100-PCIE-40GB** |
| Evaluation timeout | **60 seconds per candidate workload**, including candidate startup/compile/correctness/timing; reference preparation is outside this cap |
| Timing | **3 warmups, 100 iterations, 5 trials** |
| Agent wall-clock limit | No additional workflow deadline; native tokenizer and evaluator limits remain explicit |

### Budgets and request rules

- For Pi/Apollo, ten rounds permit at most **1,280 assistant turns per
  task-seed chain**, or **11,520 per method** across three tasks and three
  seeds. Direct uses one generation per round.
- Compaction requests and usage are reported separately from generation.
- Send model, `reasoning_effort`, temperature, top_p, top_k, seed and the
  computed output limit explicitly in every generation request.
- The client seed is distinct from the server startup seed.
- Pi's `medium` level also selects enabled thinking for this chat-template
  provider; it does not establish a server-enforced numerical thinking-token
  budget.
- In Pi 1.5.0, compaction summaries use the model output limit, not
  `reserveTokens`, as an output cap. Preserve that native request, constrain it
  to the remaining context, and record the emitted summary budget.
- Record model revision, serving version, package lock, provider profile and
  actual request payloads.

### Pi runtime setup

1. Install the exact package with the
   [runtime lockfile](../../../alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime/package-lock.json).
2. Use its
   [model profile](../../../alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime/models.example.json)
   and [settings](../../../alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime/settings.json).
   Set the model profile's native `samplingParams` to
   `{top_k: 20, reasoning_effort: medium}`; these fields need no Apollo
   sampling override.
3. Set `session.context_limit: 131072`, remove `sampling.max_tokens`, and use
   the matching model's `/tokenize` endpoint.
4. Keep `max_turns: 128` (set in
   [`common.yaml`](../../../alphaapollo/configs/domains/software/flashinfer_bench/common.yaml)
   and used by
   [`pi.yaml`](../../../alphaapollo/configs/domains/software/flashinfer_bench/pi.yaml)),
   fresh conversations, and `reuse_workspace: true` and `revision_budget: 9` in the
   [recipe](../../../alphaapollo/configs/domains/software/flashinfer_bench/iterative.yaml).

The
[context contract](../../guides/reasoning/external-agent-tool-bridge.md#pi-context-compaction-and-accounting)
requires accounting for generation and native compaction separately.

## Tasks

Dataset: [FlashInfer Trace](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace).

| Task | Definition | Workloads |
|---|---|---:|
| Fused Add RMSNorm H2048 | `fused_add_rmsnorm_h2048` | 7 |
| GEMM N128 K2048 | `gemm_n128_k2048` | 25 |
| GQA Paged Decoding | `gqa_paged_decode_h32_kv8_d128_ps1` | 48 |
| Total | 3 tasks | 80 |

Every candidate is evaluated on all workloads of its task.

## Methods

| Method | Generation |
|---|---|
| Direct | One model response produces the candidate source. |
| Pi | Diana runs Pi with file and shell tools in a CPU-only sandbox. |
| Apollo | Apollo runs Pi with coding tools, KernelWiki, the NCU report skill, and NCU profiling tools. |

## Feedback and Selection

1. The first round receives the public operator definition, reference code, and
   target GPU information.
2. The method generates the complete candidate source. Pi and Apollo write
   `main.py`; its frozen contents are submitted for evaluation.
3. Diana evaluates correctness and measures candidate latency. The next round
   receives the preceding code and evaluation feedback.
4. Report the best accepted model-generated speedup through each displayed round.

Only candidates passing every workload contribute a measured speedup. The
per-task speedup is the geometric mean of workload-level baseline/candidate
latency ratios. RMSNorm and GQA use FlashInfer baselines; GEMM uses the PyTorch
reference with `atol=0.0625`, `rtol=0.01`, and all outputs required to match.

For each task, summarize the three seeds' final bests as mean ± sample standard
deviation and maximum. The cross-task table equally averages the three task
means and maxima. See [results](results.md) for the tables and curves, including
the recorded corrective attempts.
