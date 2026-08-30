# AlphaApollo — Pretrain Extension (Megatron-LM) · Design

> **Status**: Implemented & validated (2026-07-13). Two-env split with Transformer Engine + megatron-bridge.
> **Scope**: Add from-scratch / continued pretraining to AlphaApollo via **Megatron-LM**, with **zero impact on the RL/SFT stack**. Targets standard-family + custom architectures; pretrained checkpoints flow into AA's RL loop.
> **Companion to**: `HLD.md`, `PHASES.md`.
>
> **Update (2026-08-25) — 单环境已实测可行**: `alphaapollo-unify`(torch 2.11 + verl 0.9.dev +
> vLLM 0.25.1 + TE 2.17 + mcore 0.18 + bridge 5.8.1 系 transformers)一个环境即可跑通全链路(预训练
> 3 iters → 转换 → SFT/GRPO 均在本机验证)。下文的两-env 论证是 2026-07-13 设计时的历史记录——当时
> verl pin torch 2.9.1/vLLM≤0.12 与 CUDA-13 栈冲突;后来的 verl 0.9.dev0 + torch 2.11 + vLLM 0.25
> 组合解除了该约束。`alphaapollo-pretrain`(torch 2.12)保留为可选快轨。文中的
> `alphaapollo-v3` 为设计时 RL 环境名,即今 `alphaapollo-unify`。
> Orthogonal to the v3 "verified reasoning harness" phases — adds a *training* capability to the foundation layer.
> **Hard constraint**: `third_party/verl/` stays read-only; the existing RL/SFT path (FSDP) is never modified.

---

## 0. TL;DR

- **Env split(设计时;今单环境可行,见顶部 Update)**: Pretrain 设计运行于 **`alphaapollo-pretrain`** (torch 2.12.1+cu13 + TE 2.17 + megatron-core 0.18.0 clone + megatron-bridge 0.5.0 + transformers 5.8.1); RL/SFT 在 verl env(今 `alphaapollo-unify`)。
- The **only interface** between them is a **HuggingFace-format checkpoint on disk**.
- New code is an additive, **verl-free leaf package** `alphaapollo/learning/off_policy/pretrain/`. Zero edits to `third_party/verl/`; zero edits to existing `alphaapollo/trainer/` files.
- **Validated end-to-end (2026-07-13):** TE pretrain (Qwen2.5-0.5B arch, 3 iters loss 12.12→11.78) → `checkpoint_bridge` (mcore→HF Qwen2, 553M params) → verl `main_sft` in alphaapollo-v3 (2 steps loss 12.35→7.99). RL env never modified.

---

## 1. Goal & North Star

**Goal**: Pretrain language models from scratch / continue-pretrain existing checkpoints with Megatron-LM (3D parallelism, distributed optimizer, packed-token pipelines, Transformer Engine fused kernels), and let those checkpoints flow into AA's verl-based RL/SFT loop with no disruption.

**Non-goals**: re-implementing RL/SFT on Megatron; multi-cluster pretrain orchestration; auto-synthesizing vLLM models from custom architectures.

---

## 2. Why two envs (the one-env "Path B" was investigated and rejected)

A single shared env was attempted (install TE + megatron-bridge into `alphaapollo-v3` alongside verl). It is **infeasible** — verl is read-only and its pins collide with the CUDA-13 stack in three places:

| Blocker | Evidence |
|---|---|
| verl pins `torch==2.9.1` (sglang extra) + `vllm>=0.8.5,<=0.12.0` | `third_party/verl/setup.py` |
| **No vLLM release supports torch 2.12** — vLLM 0.25.0 (latest) pins `torch==2.11.0`; 0.18–0.25 each pin an exact torch | PyPI |
| megatron-bridge 0.5.0 hard-pins `transformers>=5.8.1`; verl validates on 4.57.6 — transformers 5.x breaks verl's internals (`monkey_patch.py` reaches `_flash_attention_forward`/`ALL_ATTENTION_FUNCTIONS`; `rollout_loop.py` imports `qwen2_vl.get_rope_index`) | bridge METADATA + verl source |

→ A separate pretrain env (CUDA-13 / torch-2.12 stack) is the minimal-impact choice: pretrain gets TE+bridge, RL keeps its validated matrix. The HF checkpoint is the crossing.

---

## 3. Architecture: two envs, Megatron-LM TE pretrain → HF checkpoint → verl

```
┌─ alphaapollo-pretrain  (conda, Python 3.12, CUDA-13 stack) ────────────┐
│  torch 2.12.1+cu130 · Transformer Engine 2.17 · megatron-core 0.18.0   │
│    (clone @ d0b3b7754, $MEGATRON_LM_BRIDGE(clone))           │
│  + megatron-bridge 0.5.0 · transformers 5.8.1                          │
│                                                                        │
│  alphaapollo/learning/off_policy/pretrain/   ← verl-FREE leaf package                      │
│    main_pretrain.py (entry) · adapters.py (args→builders)               │
│    archs/ forward/ datasets/ tokenizers/ (registry components)          │
│    converters/ (mcore→HF) · checkpoint_bridge.py (export facade)        │
│  produces →  HuggingFace-format checkpoint dir on disk        ──────┐   │
└──────────────────────────────────────────────────────────────────── │ ─ ┘
                                                                      ▼
┌─ alphaapollo-unify  (conda — the verl/RL env, UNTOUCHED) ───────────────┐
│  torch 2.9 + verl 0.9 + vLLM 0.12 + FSDP   (RL/SFT run exactly as today)│
│  model.path = <that HF checkpoint>  → SFT / RL continues from it       │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Where "verl is read-only" bites — corrected decision rule

For **pretrain**, verl is not on the path at all (pretrain runs in a verl-free env). The read-only constraint only potentially bites *RL/SFT on the Megatron engine* for a bridge-unknown architecture — and that is avoidable by keeping RL/SFT training on **FSDP** (free for any HF arch via `trust_remote_code`).

| Training path | What it takes | Edits to verl? |
|---|---|---|
| Custom arch, RL/SFT on **FSDP** (AA default) | HF `trust_remote_code` model | none |
| Custom arch, RL/SFT on **Megatron** engine | a model provider in megatron-bridge | none (work is in megatron-bridge) |
| Custom arch, **pretrain only** | an arch module in `alphaapollo/learning/off_policy/pretrain/archs/` | none |

The often-cited blocker — *"a novel Megatron architecture must enter verl's `SupportedModel` registry; needs an upstream PR"* — is **outdated for verl 0.9**: the enum + its 5 registries sit under the in-tree `# below is the deprecated code` marker, off the engine's model-build path (which uses `AutoBridge`).

---

## 5. Rollout (vLLM/SGLang) — the real constraint for custom architectures

AA's RL loop serves the policy with vLLM. verl passes `trust_remote_code` to every rollout backend, so:
- **Standard arch** (Qwen/Llama/…) already in the vLLM registry → best perf, zero work.
- **Custom arch** → Tier1 `trust_remote_code` (slow bring-up) → Tier2 native vLLM model impl + registration (performant; real work in the rollout engine, not verl).

**Two-env note**: the RL/rollout side is entirely in the verl env (`alphaapollo-unify`;torch 2.9). The pretrain env has **no rollout** (no vLLM needed) — this is why torch 2.12 having no vLLM is not a problem.

---

## 6. End-to-end matrix (validated 2026-07-13)

| Stage | Env / Engine | Status |
|---|---|---|
| **Pretrain** | `alphaapollo-pretrain`: Megatron-LM 0.18 + **Transformer Engine** (`--transformer-impl transformer_engine --attention-backend flash`) | ✅ 3 iters, loss 12.12→11.78, torch_dist ckpt saved |
| **mcore → HF** | `checkpoint_bridge.py` (mcore 0.18 TE ckpt → Qwen2ForCausalLM, 553M params) | ✅ transformers load OK |
| **RL training** | `alphaapollo-v3`: verl `main_sft` on the HF ckpt | ✅ 2 steps, loss 12.35→7.99 |
| **actor↔rollout** | `alphaapollo-v3` (unchanged vLLM/FSDP weight-sync) | unchanged (HF format both sides) |

---

## 7. Package design — `alphaapollo/learning/off_policy/pretrain/`

A verl-free leaf package, runnable in the `alphaapollo-pretrain` env (Python 3.12, CUDA-13 stack).

```
alphaapollo/learning/off_policy/pretrain/
  __init__.py            # leaf: NO verl / verl-coupled imports
  main_pretrain.py       # entry: 0.18 pretrain() wired from the registries below
  adapters.py            # parsed Megatron args → registry lookups (arch/dataset/tokenizer/forward)
  base/                  # ABCs + Registry (model/dataset/tokenizer/forward/converter)
  archs/                 # model builders: gpt (Qwen-arch TE/local), bert, causal_mlp, examples
  forward/               # forward+loss steps: causal_lm, masked_diffusion
  datasets/              # corpus providers: gpt_mmap, mock
  tokenizers/            # HuggingFaceTokenizer, NullTokenizer
  converters/            # mcore→HF export: qwen2 (default), decoder, bridge, mapping, causal_mlp
  checkpoint_bridge.py   # export facade used by the runbook
examples/pretrain/run_pretrain_qwen_smoke.sh   # alphaapollo-pretrain env + TE + --attention-backend flash
```

**`alphaapollo/__init__.py`** is import-safe (PEP 562 lazy re-export) so `import alphaapollo.learning.off_policy.pretrain` does not pull verl.

---

## 8. The `alphaapollo-pretrain` env — build facts & gotchas

Composition (Python 3.12.13): `torch 2.12.1+cu130` · `transformer_engine 2.17.0` (core_cu13 prebuilt wheel + pytorch binding **source-compiled** with `NVTE_PYTORCH_FORCE_BUILD=TRUE`) · `megatron-core 0.18.0` (editable clone @ `d0b3b7754`, `$MEGATRON_LM_BRIDGE(clone)`) · `megatron-bridge 0.5.0` · `transformers 5.8.1`. Activate: `source $(conda info --base)/etc/profile.d/conda.sh && conda activate alphaapollo-pretrain`.

**Hard-won gotchas (all required):**
1. **TE binding has no prebuilt wheel** (PyPI sdist-only; the GitHub release has 0 assets). Source-compile with `NVTE_PYTORCH_FORCE_BUILD=TRUE` — without it, TE's build "guesses a wheel URL" on GitHub and fails fatally on this box's flaky/github-unreachable net. Build needs `CPATH=$SP/nvidia/{nccl,cudnn}/include:$CUDA_HOME/include` (nccl.h/cudnn.h live in pip nvidia pkgs).
2. **Runtime `LD_LIBRARY_PATH`** (`libnccl.so.2`/`libcudnn.so` are in pip nvidia pkgs) → persisted via `activate.d/zz_nvidia_libs.sh`.
3. **bridge install churn**: `pip install megatron-bridge==0.5.0` pulls PyPI `megatron-core 0.12.3` (core-only, missing `megatron.core.distributed.fsdp`) and upgrades torch. FIX: `pip install --force-reinstall --no-deps -e <clone>` overlays the full 0.18.0 clone.
4. **Two nvrx patches** (clone `megatron/core/dist_checkpointing/strategies/nvrx.py`): PyPI `nvidia-resiliency-ext` tops at 0.4.1 but mcore 0.18 asserts ≥0.6.0 (0.6.0 not on PyPI). (a) `nvrx.__version__` → `getattr(..., "0.0.0")`; (b) the `assert is_nvrx_min_version()` → `if not ...: return False` (graceful fallback to sync checkpointing).
5. **PYTHONPATH hook** (`activate.d/zz_megatron_clone.sh` → `PYTHONPATH=$MEGATRON_LM_BRIDGE(clone):$PYTHONPATH`): the editable finder exposes only `megatron.core.*`; the clone root makes the full namespace (incl. `megatron.post_training`, needed by `get_model` when nvidia-modelopt is present) importable.
6. **TE attention = flash-attn 2.7.4.post1** (source-built, MAX_JOBS=4, `FLASH_ATTENTION_FORCE_BUILD=TRUE`). TE's cuDNN *fused* path hits `CUDNN_STATUS_BAD_PARAM` on the Qwen2.5-0.5B config (GQA; not a cudnn-version issue — 9.20 vs 9.19 didn't matter), so flash is used — TE auto-engages it once flash-attn imports (`--attention-backend flash` to be explicit; default also works). **Use 2.7.4.post1, NOT 2.8.x**: 2.8.x's FA4/cute path needs `cutlass.cute.core.ThrMma` but modelopt's `nvidia-cutlass-dsl` (a bridge dep) shadows `cutlass` with an incomplete namespace, and modelopt is a hard bridge import (can't uninstall); 2.7.4.post1 (pre-FA4) has no `flash_attn.cute` → no conflict (A100 uses FA2).

Reproducible build: `/tmp/build_pretrain_env.sh` (idempotent, resume-on-interrupt) — ephemeral; the env is already built.

---

## 9. Open items / to-verify (non-blocking)

1. ~~TE fused-attention perf~~ **DONE**: flash-attn 2.7.4.post1 installed (§8.6); TE uses flash attention (cuDNN fused fails on Qwen, flash works).
2. **Real Qwen2.5-0.5B continued-pretrain**: load HF weights via `AutoBridge.from_hf_pretrained` (or HF→mcore converter) and feed through `gpt_builder(config=...)`; verify gate|up order + tied-lm_head round-trip against real weights. Disable mcore qkv-bias to match Qwen2 no-bias cleanly.
3. **checkpoint_bridge writes config+weights only** — tokenizer files must be copied into the HF dir before RL use (automate this).
4. **AutoBridge as alternative converter** for standard families (currently the hand `checkpoint_bridge` is the validated primary).

---

## 10. Out of scope

- RL/SFT on the Megatron engine (only if a custom model needs TP/PP beyond FSDP).
- Multi-cluster pretrain orchestration.
- Automatic vLLM-model generation from a custom architecture.

---

## 11. Decision log

| # | Decision | Rationale |
|---|---|---|
| D1 | Pretrain on standalone Megatron-LM + Transformer Engine | verl has no pretrain driver / raw-corpus pipeline; Megatron-LM ships the production one + TE fused kernels |
| D2 | **Two conda envs** (alphaapollo-pretrain + alphaapollo-v3) | One-env is infeasible: verl read-only pins torch 2.9.1+vllm≤0.12; no vLLM for torch 2.12; bridge's transformers≥5.8 breaks verl. Two-env keeps RL validated. |
| D3 | **HF-format checkpoint** = only cross-env interface | Both FSDP actor and vLLM rollout speak HF; friction-free for all architectures |
| D4 | RL **training stays FSDP**; Megatron used only for pretrain | FSDP supports any HF arch via `trust_remote_code` for free; avoids megatron-bridge RL work |
| D5 | megatron-core 0.18.0 clone pinned to `d0b3b7754` | bridge 0.5.0's pinned submodule; our 0.19 clone (211 commits ahead) is bridge-incompatible |
| D6 | TE fused-attention → `--attention-backend unfused` workaround | cuDNN BAD_PARAM on Qwen config; functional now, flash-attn restores perf later |
| D7 | verl `SupportedModel` registry "needs upstream PR" is **outdated** for 0.9 | deprecated in-tree, off the engine's AutoBridge model-build path |

---

## 12. Engineering standard (pretrain-scoped supplement to `docs/contribution/engineering-conventions.md`)

1. **Additive only.** New code under `alphaapollo/learning/off_policy/pretrain/` + new entry/config/example files. Zero edits to `third_party/verl/` and existing `alphaapollo/trainer/`. The one documented exception is `alphaapollo/__init__.py` being import-safe (lazy).
2. **Two envs.** Pretrain = `alphaapollo-pretrain`; RL = `alphaapollo-v3`. Never install TE/bridge/mcore-0.18 into `alphaapollo-v3`. HF checkpoint is the only contract.
3. **HF checkpoint = the only cross-stage contract.** No in-memory coupling between a Megatron pretrain process and a verl training process.
4. **Clone patches are documented.** The two nvrx patches + the PYTHONPATH hook are recorded (§8) and reversible; they live in the pinned bridge clone, not in verl or AA core.
5. **Config discipline (V-gate).** New knobs under `alphaapollo.learning.off_policy.pretrain.*` or `env.*`; never inside a verl dataclass namespace.

---

*Derived from source verification of `third_party/verl` (0.9.0.dev), `$MEGATRON_LM_BRIDGE(clone)` (mcore 0.18.0 @ d0b3b7754), the bridge 0.5.0 wheel, and live env runs on 2026-07-13.*
