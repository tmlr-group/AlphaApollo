# Software Evaluation Results

This page summarizes verified Software (GPU kernel generation and optimization)
evaluation and validation results checked into AlphaApollo.

> **Transparency note**: No completed multi-model leaderboard sweep across the
> five-definition KDA contest set or the broader FlashInfer trace catalog is
> checked into this repository yet. Verified GPU measurements currently
> consist of a bounded two-seed engineering pilot on `gemm_n128_k2048` (25
> official workloads), a same-card official-path reference-precision
> diagnostic, and CPU/protocol regression suites.

## 1. Evaluation Scope & Benchmarks

Software evaluation centers on **FlashInfer-Bench** GPU kernel generation and
feedback-driven iterative optimization
([Software evaluation settings](eval_setting.md),
[FlashInfer-Bench recipes](../../../examples/software/flashinfer_bench/README.md),
[Jev selection & workflow guide](../../../examples/software/flashinfer_bench/workflow/README.md)).

### Active Contest Protocol — KDA Five-Definition Set

- **Dataset**: [`flashinfer-ai/mlsys26-contest`](https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest/tree/5e832ce88dd1013032b22a0e942979d7d2769cc3) (`5e832ce88dd1013032b22a0e942979d7d2769cc3`).
- **Official evaluator**: FlashInfer-Bench revision `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee`.
- **Agent & model**: Pi Coding Agent `1.5.0`, `qwen3.8-27b-fp8`, `reasoning_effort=medium`, `temperature=1`, `top_p=0.95`, `top_k=20`, `seed=0`, 131,072-token context with compaction (`reserveTokens=16384`, `keepRecentTokens=20000`), up to 128 native turns/round, 10 rounds/definition (1 initial + 9 revisions), 5 concurrent definitions, serial GPU scoring on an uncontended NVIDIA A100-PCIE-40GB with a 60 s per-workload timeout.
- **Configurations**: `direct.yaml` (AlphaDiana native Direct), `pi.yaml` (AlphaDiana native Pi), `apollo.yaml` (AlphaApollo Pi runtime with pinned skills and optional NCU profiling), plus opt-in Jev finite-menu adaptive revision control (`jev.py --adaptive`).
- **Metrics**: Official per-workload correctness (kept strictly separate from search reward and evaluation completeness) and geometric mean workload speedup over the official reference for all-correct candidates.

| Operator Family | Definition ID | Official Workloads |
| --- | --- | ---: |
| FP8 Fused MoE | `moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048` | 19 |
| DSA Top-k Indexer | `dsa_topk_indexer_fp8_h64_d128_topk2048_ps64` | 128 |
| DSA Sparse Attention | `dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64` | 23 |
| GDN Decode | `gdn_decode_qk4_v8_d128_k_last` | 54 |
| GDN Prefill | `gdn_prefill_qk4_v8_d128_k_last` | 100 |
| **Total (full 10-round campaign)** | **5 definitions (50 candidate evaluations / 3,240 candidate-workloads)** | **324** |

### FlashInfer Trace-Subset Inventory (A100 Audit)

For the broader `flashinfer-ai/flashinfer-trace` snapshot
(`da915083d4c7c5e61aa3005e3d17ae488e0fc71c`) under the same pinned evaluator:

| Inventory Category | Definitions | Notes |
| --- | ---: | --- |
| A100-eligible | 87 | Static eligibility review; not runtime coverage. |
| Hardware exclusions | 23 | Hardware-incompatible with A100. |
| Dataset gaps | 80 | 79 definitions missing workloads; 1 missing reference source. |
| **Total catalog** | **190** | Development subset: 10 definitions (371 workloads), including `gemm_n128_k2048` (25 workloads). |

## 2. Verified Results

### 2.1 Bounded GPU Engineering Pilot — `gemm_n128_k2048` (25 Official Workloads)

**Scope**: Two independent three-round chains on the public trace definition
`gemm_n128_k2048` (all 25 official workloads, dataset
`da915083d4c7c5e61aa3005e3d17ae488e0fc71c`, evaluator
`15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee`). This is a bounded stability and
end-to-end execution pilot, **not** a full FlashInfer benchmark sweep, a
held-out generalization test, or a comparison against the A100-PCIE-40GB KDA
contest baseline.

**Frozen pilot configuration**:

- **Solver & controller**: Native Pi `1.5.0` + finite-menu Jev adaptive
  revision controller, both served by `qwen3.8-27b-fp8`.
- **Solver settings**: `thinking: off` (`enable_thinking=false`),
  `temperature=1.0`, `top_p=0.95`, `top_k=20`, independent seeds `0` and `1`,
  16,384-token context, compaction (`reserveTokens=2048`,
  `keepRecentTokens=4096`), ≤3 rounds, ≤8 native turns/invocation,
  `ncu_config: null` (performance counters unavailable; timing-only feedback).
- **Controller settings**: `temperature=0`, 1,024-token output cap, thinking
  disabled, strict JSON menu admission.
- **GPU evaluation**: Uncontended NVIDIA A100-SXM4-80GB, official tolerances
  (`atol=0.01`, `rtol=0.01`), 3 warmups / 100 iterations / 5 trials, 60 s
  per-workload timeout, with explicit FP32 reference accumulation
  (`torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False`).

| Seed / Round | Official Workload Outcomes | Native Invocation Status | Geometric-Mean Speedup vs. Reference |
| --- | --- | --- | ---: |
| Seed 0 / Round 1 | 25/25 passed | `final` | `0.5177×` |
| **Seed 0 / Round 2 (selected)** | **25/25 passed** | `final`, retained | **`0.6348×`** |
| Seed 0 / Round 3 | 25/25 passed | 8-turn limit (`truncated`), retained | `0.5242×` |
| Seed 1 / Round 1 | 25/25 passed | `final` | `0.5932×` |
| **Seed 1 / Round 2 (selected)** | **25/25 passed** | `final`, retained | **`0.6067×`** |
| Seed 1 / Round 3 | 10/25 passed; 15 shared-memory (`OutOfResources`) runtime failures | `final`, retained | `invalid / null` |

Observed pilot behavior and accounting:

- **Completeness & selection**: 5 of 6 evaluated candidates passed all 25/25
  official workloads. Both seeds selected Round 2 (`0.6348×` and `0.6067×`).
  When Seed 1 Round 3 exceeded the 166,912-byte shared-memory limit on 15
  workloads, the official score remained `invalid / null` (zero search reward)
  and selection preserved the earlier valid Round 2 candidate.
- **Wire & token accounting**: All 30 solver and compaction HTTP responses
  completed with status `200`, `21,143` completion tokens, `0` reasoning
  characters, and verified sampling/context fields. Each chain recorded 7
  admitted controller responses separately from solver turns.
- **Performance caveat**: Every passing candidate remained slower than the
  reference (`0.5177×–0.6348×`). This pilot confirms bounded multi-round
  execution, candidate freezing, official scoring, and regression protection,
  not speedup over the reference kernel.

### 2.2 Same-Card Official-Path Reference Accumulation Diagnostic (`gemm_n128_k2048`)

Before running the two-seed pilot above, the exact same frozen candidate source
was rescored twice on the same A100-SXM4-80GB across all 25 official workloads
with unchanged tolerances (`atol=0.01`, `rtol=0.01`), varying only PyTorch's
FP16 reduced-precision reduction flag:

| Reference Accumulation Setting | Passed | Numerical Failures | Infrastructure Failures |
| --- | ---: | ---: | ---: |
| Torch default (`allow_fp16_reduced_precision_reduction=True`) | 22/25 | 3 | 0 |
| Explicit FP32 reduction (`allow_fp16_reduced_precision_reduction=False`) | 25/25 | 0 | 0 |

An independent 8-case FP64 reference probe confirmed zero violations for both
the candidate kernel and the FP32-reduced reference across all 8 cases, versus
296–2,810 element violations in the default FP16 Torch reference on the 6
larger-shape cases. Because changing this flag alters reference evaluation
behavior, runs with explicit FP32 reference reduction carry a distinct
environment identity and must never be pooled with default-precision scores.

### 2.3 Protocol, Transport & Regression Verification (CPU Suites)

Offline and wire-level checks verify the Software pipeline contracts without
making GPU performance claims:

- **Jev adaptive controller, NCU capability & diagnostics**: 52 focused Linux
  tests passed covering finite-menu admission, parent restoration, retained vs.
  fresh sessions, `ncu_config: null` tool/MCP omission, thinking-budget wire
  serialization, non-finite diagnostic serialization, and Triton
  `OutOfResources` shared-memory feedback extraction.
- **Pi 1.5.0 & FlashInfer integration**: AlphaDiana's companion FlashInfer and
  Pi runtime suite passed `231 passed, 13 skipped`, and live Pi protocol
  witness checks verified native session continuation, file-tool edits, and
  explicit chat-template sampling fields on the wire.

## 3. Notes, Scope Boundaries & How to Reproduce

- **Search-set vs. held-out**: All FlashInfer-Bench rounds evaluate against the
  same official workloads. Selected final performance is a search-set result,
  not held-out generalization.
- **Hardware comparability**: The MLSys 2026 contest targets B200; the active
  AlphaApollo protocol targets an uncontended A100-PCIE-40GB, and the bounded
  GEMM pilot above used an A100-SXM4-80GB. Report GPU model and reference
  precision alongside every score, and never compare A100 timings as B200
  leaderboard numbers.
- **Profiling permissions**: Hardware performance counters may return
  `ERR_NVGPUCTRPERM` in containerized or multi-tenant environments. Run NCU
  preflight separately and set `ncu_config: null` explicitly when counters are
  unavailable so the solver receives timing-only guidance.
- **Install the pinned Pi 1.5.0 runtime**:

```bash
npm ci --prefix alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime
```

- **Run the unified pipeline (`direct`, `pi`, or `apollo`)** with an operator-supplied deployment JSON, frozen task JSON, and external GPU evaluation queue ([FlashInfer-Bench README](../../../examples/software/flashinfer_bench/README.md)):

```bash
python examples/software/flashinfer_bench/run.py \
  alphaapollo/configs/domains/software/flashinfer_bench/apollo.yaml \
  --deployment /path/to/settings.json \
  --task /path/to/task.json \
  --output /path/to/new-chain
```

- **Run Jev adaptive revision control** ([workflow/README.md](../../../examples/software/flashinfer_bench/workflow/README.md#openai-compatible-decision-service)):

```bash
python examples/software/flashinfer_bench/workflow/jev.py /path/to/kda.json \
  --adaptive --execute --protocol openai --model qwen3.8-27b-fp8 \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --output runs/jev-adaptive-001
```

- **Run the CPU controller & FlashInfer regression tests** (Linux with Node.js):

```bash
python -m pytest -q \
  tests/integration/workflows/test_flashinfer_revision_decisions.py \
  tests/unit/domains/software/test_flashinfer.py \
  tests/unit/workflows/test_decisions.py \
  tests/unit/workflows/test_decision_pi.py \
  tests/unit/workflows/test_decision_task_binding.py \
  tests/unit/workflows/test_decision_transport.py
```
