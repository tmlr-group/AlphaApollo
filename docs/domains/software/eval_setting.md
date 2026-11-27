> Execution update (2026-11-18): the active launcher is the
> [Diana Pi pipeline](../../../examples/software/flashinfer_bench/README.md),
> following ALE's experiment-runner pattern. Diana owns the native turn cap and
> context policy; the qpool worker retains official scoring. No Apollo PiSession
> budget extension is required. This is a new protocol, separate from earlier runs.
> Compaction/retries are reported separately from native assistant turns.

# Software Evaluation Settings

FlashInfer-Bench tests GPU kernel generation and feedback-based optimization.
The current experiment asks whether Pi improves candidates over ten rounds
on the five KDA / MLSys contest definitions.

The prior trace-subset inventory and protocol remain available in
[the historical settings](trace_eval_setting.md).

## Shared settings

The model/context settings follow the current
[Math evaluation settings](https://github.com/tmlr-group/AlphaApollo/blob/18e6a8fafeed6eef33c7dc41f31d3fefcb249695/docs/domains/math/eval_setting.md). Software uses native **Pi 1.5.0**;
this does not change other domains or relabel older experiment artifacts.

| Setting | FlashInfer-Bench |
|---|---|
| Agent | **Pi Coding Agent 1.5.0**, through AlphaApollo's external-agent runtime |
| LLM | **Qwen3.8 27B FP8**; thinking **`medium`**; temperature **1**; top_p **0.95**; top_k **20**; `reasoning_effort=medium`; request seed **0** |
| Context | **131,072 tokens**; ordinary generation receives the remaining context budget |
| Compaction | Enabled; `reserveTokens=16384`, `keepRecentTokens=20000` |
| Memory | Fresh Pi conversation each round; inherit workspace, previous candidate code and latest scoring feedback |
| Inner budget | At most **128 native assistant turns per round**, stopping earlier on native completion |
| Outer budget | **10 rounds per definition**: one initial candidate and nine revisions |
| Samples | **1 trajectory per definition**; no best-of-seed resampling |
| Generation concurrency | **5 independent definitions**, with no barrier between rounds of different definitions |
| GPU evaluation | **One candidate at a time**, on an uncontended **NVIDIA A100-PCIE-40GB** |
| GPU acquisition | Request one card through **qpool** when a candidate is queued and no owned valid hold/request exists |
| Idle queue | **Do not proactively release** the GPU; reuse the hold and let qpool expire idle allocations |
| Evaluation timeout | **60 seconds per candidate workload**, including candidate startup/compile/correctness/timing; reference preparation is outside this cap |
| Agent wall-clock limit | No additional workflow deadline; native tokenizer and evaluator limits remain explicit |

Ten rounds permit at most **1,280 assistant turns per definition**, **6,400**
across five definitions. Compaction requests and usage are reported separately.
The client seed is distinct from the server startup seed. Record model revision,
serving version, package lock, provider profile and actual request payloads.
Send model, reasoning_effort, temperature, top_p, top_k, seed and the computed
output limit explicitly in every generation request. Pi's `medium` level also
selects enabled thinking for this chat-template provider;
it does not establish a server-enforced numerical thinking-token budget.
In Pi1.5.0, compaction summaries use the model output limit, not `reserveTokens`
as an output cap. Preserve that native request, constrain it to remaining context,
and record the emitted summary budget.

Install the exact package with the [runtime lockfile](../../../alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime/package-lock.json).
Use its [model profile](../../../alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime/models.example.json)
and [settings](../../../alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime/settings.json).
Set the model profile's native `samplingParams` to `{top_k: 20, reasoning_effort: medium}`.
These fields do not need an Apollo sampling override. Set `session.context_limit: 131072`, remove `sampling.max_tokens`, and use the
matching model's `/tokenize` endpoint. Keep `pi.max_turns: 128`, fresh conversations,
`reuse_workspace: true`, and `revision_budget: 9` in the
[recipe](../../../alphaapollo/configs/domains/software/flashinfer_bench/iterative.yaml).
The [context contract](../../guides/reasoning/external-agent-tool-bridge.md#pi-context-compaction-and-accounting)
requires accounting for generation and native compaction separately.

### Evaluation stages

| Setting | Single Sample | KDA Five-definition Set |
|---|---|---|
| Purpose | Verify tools and official scoring | Inspect improvement from repeated feedback |
| Definitions | One explicitly selected contest definition | All five definitions below |
| Rounds per definition | **1** | **10** |
| Candidate evaluations | **1** | **50** |
| Workloads per candidate | All official workloads for that definition | All official workloads for that definition |
| Generation concurrency | **1** | **5** |

## FlashInfer-Bench

### Fixed contest task set

Dataset: [`flashinfer-ai/mlsys26-contest`](https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest/tree/5e832ce88dd1013032b22a0e942979d7d2769cc3),
revision **`5e832ce88dd1013032b22a0e942979d7d2769cc3`**.
Evaluator: **`15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee`**.
Diana integration: **`76ebef988e303a236bd5683de5343cd65d4cc47c`**.

| Family | Definition ID | Workloads |
|---|---|---:|
| FP8 Fused MoE | `moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048` | 19 |
| DSA Top-k Indexer | `dsa_topk_indexer_fp8_h64_d128_topk2048_ps64` | 128 |
| DSA Sparse Attention | `dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64` | 23 |
| GDN Decode | `gdn_decode_qk4_v8_d128_k_last` | 54 |
| GDN Prefill | `gdn_prefill_qk4_v8_d128_k_last` | 100 |
| **Total** | **5 definitions** | **324** |

This means **50 candidate evaluations / 3,240 candidate-workload evaluations**
for a complete ten-round run. Do not substitute same-named operators from the
larger trace dataset. Preserve all contest inputs, reference code, tolerances
and timing settings except the explicitly recorded workload timeout above.
The contest targets B200; this experiment uses A10040GB. Report that hardware
change and reference/candidate compatibility failures. Static eligibility and
a CUDA smoke witness do not prove that every workload executes successfully,
and A100 results are not B200 leaderboard numbers.

### Evolving loop and tools

1. Start a fresh CPU-only Pi conversation. Round1 receives the public definition
   and its public reference; no optimized candidate is seeded into `main.py`.
2. Native read/write/edit/bash tools inspect and modify the task workspace.
   Freeze `main.py` and its SHA256 at completion or the Diana-attested128-turn limit.
   The final chat reply is not the kernel submission.
3. Queue the candidate immediately. Other definitions keep generating or
   advancing their own rounds; GPU scoring is globally serial.
4. Start the next fresh conversation after that candidate's feedback arrives.
   Inherit the previous code and latest feedback, not earlier chat history or
   an automatic rollback to the best candidate.
5. After ten rounds, select the best eligible saved candidate and its existing
   score. Retain earlier candidates on ties; do not regenerate or repeat timing
   to obtain a better final number.

Keep optimized solutions, workload inputs, evaluator files, provider credentials
and CUDA devices outside the Pi sandbox. Feedback contains status categories,
aggregate performance and sanitized candidate errors, not hidden input values.

### Scoring and qpool

The optional [queue adapters](../../../examples/software/flashinfer_bench/tools/evaluation/README.md)
make the experiment's policy explicit. They do not change the default verifier:

- Keep **official correctness**, **search reward**, and **evaluation completeness**
  separate. All-correct candidates use geometric mean workload speedup as reward;
  numerical failures receive zero reward.
- Candidate format failures and complete accepted execution-failure reports
  receive zero search reward and advance to the next revision. Preserve official
  invalid/null values; do not convert them into valid benchmark zeros.
- GPU contention or lost ownership requeues the **same frozen candidate**.
  Missing traces, reference failures and engineering errors remain visible and
  cannot justify a model resample or an invented score.
- Reuse the experiment's qpool hold. While a request is pending, do not submit
  duplicate requests. Never take another user's reserved or held card.
- An empty queue can mean generation is still running: **do not release** its
  hold early. Let qpool reclaim expired idle resources; request again only when
  candidates await scoring and no valid hold or pending request remains.
- Clear workload-owned allocations outside measured kernel calls. The60s limit
  includes candidate compilation; there is no separate cold-compilation allowance.
  Native worker startup handshake remains30s; record resolved evaluator config.

### Required end-to-end results

Retain each round's source hash, session, call/token/compaction accounting,
raw provider I/O, official traces, pass counts, latencies, speedups and failures.
Report round1, every subsequent round, best-so-far and selected-final performance.
Best-so-far is monotonic by selection and alone does not prove improving revisions.
Report improved/unchanged/regressed definitions, the selected round, workload
coverage, candidate versus infrastructure failures, and generation/queue/scoring
time separately. Missing results stay visible. All rounds use the same workloads:
selected performance is a search-set result, not held-out generalization.

### Historical runs

Earlier development used Pi0.85.1 with a different ten-definition trace subset
(371 workloads), including a GEMM/GQA/Fused Add RMSNorm priority phase. Some runs
used thinking off, seed42, context262144 and fixed65536 output. The initial KDA
launch also used Pi0.85.1 before the requested upgrade. Preserve these identities
and results separately; do not mix them into a clean Pi1.5.0 contest comparison.
