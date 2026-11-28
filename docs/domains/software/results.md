# Software Results (FlashInfer-Bench)

GPU kernel generation and optimization results for AlphaApollo on **FlashInfer-Bench**. Full 5-kernel contest sweeps are still in progress; this page reports an archived three-task comparison, our verified two-seed GPU pilot on `gemm_n128_k2048` and reference-precision checks. See [eval_setting.md](eval_setting.md) and [examples/software/flashinfer_bench/README.md](../../../examples/software/flashinfer_bench/README.md) for setup.

## Archived Three-Task Comparison

Qwen3.8-27B-FP8 on A100 40 GB, three tasks, three seeds per task, with results
shown through round 10. Direct generates one candidate per round. Pi uses its
coding tools; Apollo adds KernelWiki, the NCU report skill, and NCU profiling.

Each cell reports the mean ± sample standard deviation / maximum across the
three seeds' best accepted model-generated speedups.

| Method | Fused Add RMSNorm H2048 | GEMM N128 K2048 | GQA Paged Decoding |
|---|---:|---:|---:|
| Direct | 1.194 ± 0.016 / 1.210 | 0.683 ± 0.065 / 0.726 | 1.150 ± 0.066 / 1.198 |
| Pi | 1.222 ± 0.003 / 1.226 | 0.822 ± 0.044 / 0.855 | 1.122 ± 0.071 / 1.195 |
| Apollo | 1.241 ± 0.026 / 1.264 | 1.070 ± 0.056 / 1.129 | 1.291 ± 0.013 / 1.303 |

### Average Across Tasks

Avg / Best are the equal-weight averages of the three task means / maxima.

| Direct | Pi | Apollo |
|---:|---:|---:|
| 1.009 / 1.045 | 1.056 / 1.092 | 1.201 / 1.232 |

RMSNorm and GQA speedups use FlashInfer baselines; GEMM uses the PyTorch
reference with `atol=0.0625` and `rtol=0.01`. These archived runs used different
inference budgets and hosts, and Apollo GEMM includes corrective attempts.

### Evolution Curves

[Individual seed trajectories, 3 × 3 (PDF)](figure/seed_trajectories_3x3.pdf)

[Mean trajectories, 1 × 3 (PDF)](figure/mean_trajectories_1x3.pdf)

The seed figure has rows Direct, Pi, Apollo and columns RMSNorm, GEMM, GQA.
Each line shows one seed's best-so-far speedup. The mean figure shows mean ±
sample standard deviation across three seeds. Before a correct candidate is
available, a seed contributes zero to the mean curve.

## Contest Target (5 Kernels, 324 Workloads)

The active protocol evaluates 10 rounds per kernel (Pi `1.5.0`, `qwen3.8-27b-fp8`, `131K` context with compaction, serial GPU scoring on A100-40GB, comparing Direct, Pi, and AlphaApollo + adaptive revision control):

| Operator | Definition | Workloads |
|---|---|---:|
| FP8 Fused MoE | `moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048` | 19 |
| DSA Top-k Indexer | `dsa_topk_indexer_fp8_h64_d128_topk2048_ps64` | 128 |
| DSA Sparse Attention | `dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64` | 23 |
| GDN Decode | `gdn_decode_qk4_v8_d128_k_last` | 54 |
| GDN Prefill | `gdn_prefill_qk4_v8_d128_k_last` | 100 |
| **Total** | **5 kernels** | **324** |

In the broader `flashinfer-trace` catalog (190 kernels), 87 are statically A100-eligible, 23 require newer hardware, and 80 have incomplete upstream workloads or references.

## Verified Pilot: `gemm_n128_k2048` (25 Workloads, A100-80GB)

Two independent 3-round runs using Pi `1.5.0` + adaptive revision control with `qwen3.8-27b-fp8` (`thinking: off`, `16K` context, ≤8 turns/round, timing-only feedback without NCU counters, FP32 reference accumulation on an idle A100-80GB):

| Seed / Round | Passed Workloads | Speedup vs. Reference | Selected |
|---|---|---:|---|
| Seed 0 / Round 1 | 25/25 | `0.5177×` | |
| **Seed 0 / Round 2** | **25/25** | **`0.6348×`** | **Yes** |
| Seed 0 / Round 3 | 25/25 *(hit 8-turn limit)* | `0.5242×` | |
| Seed 1 / Round 1 | 25/25 | `0.5932×` | |
| **Seed 1 / Round 2** | **25/25** | **`0.6067×`** | **Yes** |
| Seed 1 / Round 3 | 10/25 *(15 shared-memory OOMs)* | invalid | Rejected |

**What this shows (and doesn't):** 5 of 6 candidates passed all 25 workloads, and when Seed 1 Round 3 exceeded the GPU's shared-memory limit, the evaluator marked it invalid and kept Round 2. All passing candidates remained slower than the reference (`0.52×–0.63×`), so this pilot verifies the end-to-end build, scoring, and rollback loop rather than beating the reference kernel.

## Reference Precision Check (`gemm_n128_k2048`)

Scoring the exact same frozen candidate twice on the same A100-80GB (`atol=0.01`, `rtol=0.01`) showed that PyTorch's default FP16 reduced-precision reduction introduces numerical drift on larger shapes:

| Reference Setting | Passed | Numerical Failures |
|---|---:|---:|
| PyTorch default (FP16 reduction) | 22/25 | 3 |
| Explicit FP32 reduction | 25/25 | 0 |

An independent FP64 check confirmed the candidate matched FP64 on all tested shapes while the default FP16 reference had up to 2,810 element violations. Always report GPU model and reference precision with FlashInfer scores, and do not pool runs across different precision flags or GPU models (B200 vs. A100).

Offline contract and controller tests also pass on CPU (52 focused revision-controller/FlashInfer tests in AlphaApollo and 231 FlashInfer/Pi runtime tests in AlphaDiana).

## Reproducing

```bash
# Install the pinned Pi 1.5.0 runtime
npm ci --prefix alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime

# Run a kernel optimization chain (direct, pi, or apollo)
python examples/software/flashinfer_bench/run.py \
  alphaapollo/configs/domains/software/flashinfer_bench/apollo.yaml \
  --deployment /path/to/settings.json \
  --task /path/to/task.json \
  --output runs/flashinfer-001

# Run with adaptive revision control
python examples/software/flashinfer_bench/workflow/jev.py /path/to/kda.json \
  --adaptive --execute --protocol openai --model qwen3.8-27b-fp8 \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --output runs/jev-001
```
