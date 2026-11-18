# Software Evaluation Settings

FlashInfer-Bench is the main benchmark for GPU kernel generation and feedback-based optimization.

## Shared settings

| Setting | All datasets |
|---|---|
| Agent | **Pi Coding Agent 0.85.1**, through AlphaApollo |
| LLM | **Qwen3.8 27B FP8**; `medium`; temperature **1**; top_p **0.95**; generation seed **0** |
| Context | **131,072 tokens**; output budget comes from the remaining context |
| Compaction | Enabled; default: `reserveTokens=16384`, `keepRecentTokens=20000` |
| Memory | Fresh Pi conversation per round; retain the task workspace, previous code and latest evaluation feedback |
| Turn | At most **51 model-generation calls per round**; stop earlier on native completion |
| Execution | Up to **10 concurrent task trajectories**; GPU scoring is **serial** |

These are the settings for the next aligned run. They follow the **Shared settings** table in the [November 18 Robotics revision](https://github.com/tmlr-group/AlphaApollo/blob/fe9a3e3e6c4616dd1847a7262f284bcaac3cdbc0/docs/domains/robotics/eval_setting.md). Its later server paragraph retains older client settings; the table above is the source for this software protocol.

Compare methods under the same settings and record their code, model and configuration versions. Counts below are **per method, per tier**; overlapping cases are not added together. The existing software continuation used thinking off, seed 42, context 262,144 and a fixed output cap of 65,536. Preserve those results under their original settings; inherited rounds with different call budgets remain a mixed-budget continuation.

### Qwen server

Use an existing authorized endpoint with model ID `qwen3.8-27b-fp8`. Record the model revision, serving version and actual request settings. Inference may use the shared Qwen pool; GPU kernel timing requires a separate uncontended **NVIDIA A100-PCIE-40GB**. A100 and A800 timings are not combined in this comparison.

Clients request `medium` thinking, temperature **1**, top_p **0.95** and seed **0**. Enable thinking in the Qwen provider compatibility settings; do not retain `enable_thinking: false` from the earlier experiment. The client seed is separate from the vLLM process's startup seed.

Set the Pi model's `contextWindow` and `session.context_limit` to **131072**, with a matching `/tokenize` endpoint. Remove a fixed `session.sampling.max_tokens` override: it conflicts with remaining-context allocation. Enable compaction with the settings above and preserve summary requests and usage. See the [context and compaction contract](../../guides/reasoning/external-agent-tool-bridge.md#pi-context-compaction-and-accounting). A YAML setting alone does not establish that the provider honored it; retain request evidence.

### When to use each setting

| Setting | Purpose |
|---|---|
| **Single Sample (debug, validation)** | Check source generation, tools, submission and official scoring on one definition |
| **Fast Subset (fast iteration)** | Inspect evolving behavior on GEMM, GQA Paged Decoding and Fused Add RMSNorm |
| **Formal Subset** | Evaluate the fixed ten-definition, operator-diverse development subset |
| **Full Set** | Measure the full declared coverage after the inventory gate passes |

The Formal Subset includes the three Fast definitions. Both are development sets; they are not held-out generalization evaluations. Existing subset results can be reused only when the settings and candidate/evaluation identities match the larger run.

## FlashInfer-Bench

| Setting | Single Sample | Fast Subset | Formal Subset | Full Set |
|---|---|---|---|---|
| Definitions | Fused Add RMSNorm H2048 | Three priority definitions below | All ten definitions below | All definitions admitted by the reviewed inventory and full-stage gate |
| Rounds per definition | **1** | **10** | **10** | **10**, planned |
| Candidate evaluations | **1** | **30** | **100** | **10 × admitted definition count**, planned |
| Workloads per candidate | All **7** | All workloads for that definition | All workloads for that definition | All workloads for that definition |
| Generation concurrency | **1** | Up to **3** | Up to **10** | Up to **10**, planned |
| GPU scoring concurrency | **1** | **1** | **1** | **1**, planned |

**Generation budget: 51 calls per round. Evolving budget: one initial candidate plus nine revisions.** This permits at most **510 generation calls per definition**, or **5,100** for ten definitions. Compaction calls and usage are recorded separately. Single Sample uses zero revisions. There is no additional workflow wall-clock deadline; official evaluator limits remain in effect. Record generation time, GPU-queue wait and scoring time separately.

| Family | Definition ID | Fast Subset |
|---|---|---|
| GEMM | `gemm_n128_k2048` | Yes |
| GQA Paged Decoding | `gqa_paged_decode_h16_kv2_d128_ps1` | Yes |
| Fused Add RMSNorm | `fused_add_rmsnorm_h2048` | Yes |
| DSA Sparse Attention | `dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64` | |
| GDN Decode | `gdn_decode_qk4_v8_d128_k_last` | |
| GQA Ragged Prefill | `gqa_ragged_prefill_causal_h16_kv2_d128` | |
| MLA Paged Decoding | `mla_paged_decode_h16_ckv512_kpe64_ps1` | |
| MLA Ragged Prefill | `mla_ragged_prefill_causal_h16_qk192_vo128` | |
| MoE FP8 | `moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048` | |
| Top-k Sampling | `top_k_sampling_from_probs_v128256` | |

A **definition** specifies an operator interface; a **workload** supplies a concrete test case. GEMM has **25** workloads, GQA Paged Decoding **20**, and Fused Add RMSNorm **7**. The ten-definition subset contains **371 workloads**. Every candidate is evaluated against all workloads for its definition. Fused Add RMSNorm is not plain RMSNorm.

### Dataset and full-set coverage

The reviewed inventory pins evaluator revision `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee` and `flashinfer-ai/flashinfer-trace` dataset revision `da915083d4c7c5e61aa3005e3d17ae488e0fc71c`.

| Inventory category | Definitions |
|---|---:|
| A100-eligible | **87** |
| Hardware exclusions | **23** |
| Dataset gaps | **80** |
| Total | **190** |

The gaps comprise 79 definitions without workloads and one additional definition without reference source. Eligibility is a static review, not successful runtime coverage. The full-stage gate remains blocked by these gaps. An 87-definition supported-hardware evaluation must disclose its denominator and exclusions; it is not the complete benchmark. Do not silently drop gaps or failing workloads. See the [pinned Diana inventory handoff](https://github.com/tmlr-group/AlphaDiana/blob/76ebef988e303a236bd5683de5343cd65d4cc47c/docs/benchmarks/flashinfer-bench-a100-20261113.md).

### Tools and evolving loop

| Tool group | Use |
|---|---|
| File inspection | Read the current source and inspect the task workspace |
| File modification | Write or edit the complete `main.py` submission |
| Shell | CPU-only source inspection and checks in the isolated workspace |
| Official evaluator | External workflow stage; return feedback between rounds |

Round 1 receives the public definition, including its public reference where provided; no previous solution is seeded into `main.py`. Pi writes the kernel using its native tools. The submitted artifact is the frozen file and its SHA256, not the final chat reply. On the attested 51-call budget stop, preserve the truncation record and evaluate the available source.

Each later round starts a fresh Pi conversation with the same task workspace, the **previous candidate** and **latest evaluation feedback**. It does not inherit the full earlier chat or automatically restore the best-scoring source. This is sequential feedback revision per definition, not population evolution.

Each candidate enters the serial scoring queue as soon as generation finishes. A definition starts its next round when its own feedback arrives; other definitions may be on different rounds. In the deployed priority schedule, the three Fast definitions finish ten rounds before the remaining seven start. There is no same-round batch barrier within either phase.

Keep workload inputs, optimized solutions, evaluator files, credentials and GPU access outside the agent sandbox. Feedback exposes status categories, aggregate performance and sanitized candidate errors, not hidden workload inputs.

### Scoring and failures

Keep **official correctness**, **search reward** and **evaluation completeness** separate. An all-correct candidate receives the geometric mean of per-workload speedups as its search reward. A numerically incorrect candidate receives zero. Official correctness remains a separate 0/1 outcome.

The deployed failure-feedback policy assigns zero **search reward** to candidate format failures and complete, accepted execution-failure reports, then continues to the next revision. Preserve official validity and score exactly: an invalid or null official score is not converted into a valid benchmark zero. Missing or mismatched traces, reference failures, GPU contention and identified infrastructure failures remain separate; recover scoring of the same frozen candidate where appropriate.

After ten rounds, select the best saved eligible candidate using its existing evaluation; ties retain the earlier candidate. Do not regenerate or repeat timing to obtain a better final number. Record all failed candidates. If no candidate has valid official performance, report that limitation even if the search loop completed.

Score on one uncontended A100 40 GB GPU at a time. The fleet scheduler inventories all 24 cards and waits or requeues when none is eligible. Release workload-owned allocations at workload/process boundaries, outside timed kernel calls. Preserve reference code, tolerances, inputs and official timing, and record GPU assignment and contention checks.

### Results to report

Retain each round's source hash, Pi session, calls, token usage, compaction events, official traces, workload pass counts, latencies, speedups and failure categories. Report:

- Round-1, each later round and best-so-far correctness and speedup. Show the actual candidate curve as well as best-so-far; selection alone makes best-so-far monotonic.
- Initial versus selected-final performance, how many definitions improved or stayed unchanged, and which round produced the selected candidate. Include regressions in individual revisions.
- Evaluated versus expected workloads, candidate failures and infrastructure failures, without dropping missing results.
- Generation time, queue wait, scoring time and total calls/tokens.

All rounds use the same official workloads. Selected performance is a search-set result, not a held-out final evaluation. Completing ten rounds establishes execution coverage; improvement requires the measured comparison.

### Implementation status

The [FlashInfer workflow example](https://github.com/tmlr-group/AlphaApollo/blob/01277ef96786220ccc05ffeca112e993864e2b80/examples/software/flashinfer_bench/README.md) is on the experiment branch, not this main revision. That snapshot predates the current ten-round/51-call deployment. The running campaign also uses deployment-local budget, failure-feedback and fleet-queue adapters. Record their source and resolved configuration when reproducing a run; this settings document does not imply those adapters have landed on main or that the aligned configuration has completed evaluation.
