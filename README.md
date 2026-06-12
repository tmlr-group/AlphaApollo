<h1 align="center">
<b>AlphaApollo: A System for Deep Agentic Reasoning</b>
</h1>

<p align="center">
  <a href="https://alphaapollo.org/"><img src="https://img.shields.io/badge/Project%20Website-AlphaApollo"></a>
  <a href="https://arxiv.org/abs/2510.06261"><img src="https://img.shields.io/badge/arXiv-2510.06261-b31b1b"></a>
</p>

AlphaApollo is a multi-turn, environment-driven agentic reasoning and RL framework
(informal-math / cli-sandbox / terminalbench / pinchbench agents). It supports
tool-integrated reasoning, agentic post-training (multi-turn SFT and RL), and agentic
self-evolution.

> **This repository is the `verl`-submodule build (v1.0).** AlphaApollo was previously a
> deeply-embedded fork of verl 0.3. As of **v1.0**, [verl](https://github.com/verl-project/verl)
> is a **pinned, read-only git submodule** (`third_party/verl`, verl 0.9.0.dev @ `74cebc5`) and
> every AlphaApollo customization — trainer, multi-turn rollout, reward system, config overlay,
> and the CoDaPO algorithm — lives in a **downstream extension layer** (`alphaapollo/`) that
> plugs into verl only through public seams (subclass / override / inject / register).
> **Zero edits are made to the verl submodule**, so upgrading verl is
> `git submodule update` + the regression gate, not a 200-file merge.

---

## Repository layout

```
alphaapollo/            # The AlphaApollo extension layer (all custom code)
  ├─ trainer/           # AlphaApolloRayPPOTrainer, main_ppo/main_sft/main_generation, codapo.py, configs/
  ├─ core/              # environments, multi_turn_rollout, evolving, tools, data flow
  ├─ reward_model/      # ScalarRewardModel (verl-independent)
  ├─ tools/             # rm_judge_hook, scalar_rm_worker (re-export shim)
  ├─ data_preprocess/   # dataset preparation modules
  └─ workflows/         # thin CLI wrappers (rl / sft / test / evo) over api.py
examples/               # runnable configs + launch scripts (rl / sft / test / evo / scripts / demo)
tests/                  # all tests
  ├─ poc-scaffold/      # GPU-free verl-0.9 regression gate (the post-`submodule update` check)
  ├─ trainer/           # trainer + CoDaPO parity unit tests
  └─ research/          # environment / sandbox tests
docs/                   # project documentation (ReadTheDocs)
third_party/verl/       # pinned, read-only verl 0.9 submodule (DO NOT EDIT)
installation.sh         # convenience installer  ·  INSTALL.md / VERSIONS.md / requirements-verl.txt
```

---

## Installation

verl is **not** a PyPI dependency — it is the pinned submodule at `third_party/verl`, and it
**must be installed editable before AlphaApollo** so that `import verl` resolves to the
submodule (never the unrelated public `verl` package on PyPI). See `INSTALL.md` for the rationale.

```bash
# 1. Clone with the pinned verl submodule
git clone --recurse-submodules <this-repo-url>
cd apollo-v3-dev
#    (already cloned without submodules? run:)
git submodule update --init --recursive

# 2. (GPU box) create an env, then run the convenience installer
conda create -n alphaapollo python=3.11 -y && conda activate alphaapollo
bash installation.sh
```

`installation.sh` runs the load-bearing steps in the correct order:
`git submodule update` → GPU stack (torch / flash-attn) → `pip install -e third_party/verl --no-deps`
→ `pip install -e .` → runtime extras (vllm / peft / ray / …).

**Or do it explicitly:**

```bash
pip install -e third_party/verl --no-deps   # pinned verl 0.9, no transitive deps
pip install -e .                            # AlphaApollo  (extras: ".[vllm]", ".[research]")
```

**Validated runtime matrix** (source-of-truth GPU env; see `requirements-verl.txt` + `VERSIONS.md`):
`tensordict 0.10` · `vllm 0.8.5–0.12` (validated at 0.12) · `transformers` pinned by vllm (4.57.6) ·
`torch 2.9+cu128` · `flash-attn 2.8.3` · `ray 2.55` · CUDA 12.x GPU (validated on 8× A800-80GB).
The pins in `installation.sh` are a convenience baseline — for exact reproduction use the matrix above.

> **H100 (sm_90a) users:** ensure `which ptxas` resolves to the CUDA 12.x toolchain — see [Troubleshooting](#h100--sm_90a-vllm-or-triton-crash-at-launch).

### Verify the install

```bash
# verl resolves to the pinned submodule (path printed should be under third_party/verl)
python -c "import verl; print(verl.__file__)"

# GPU-free regression gate — 37 tests, the mandatory post-`submodule update` check
pytest tests/poc-scaffold/
```

---

## Configuration

Two complementary config surfaces:

1. **Hydra trainer configs** — `alphaapollo/trainer/configs/` (`ppo_trainer_informal_math`,
   `ppo_trainer_informal_math_codapo`, `sft_trainer_informal_math`, `ppo_trainer_smoke`).
   Selected with `--config-name <name>`; any field is overridable on the command line
   (`key=value`, dotted paths). AlphaApollo's custom fields live under the `alphaapollo.*`
   and `env.*` namespaces (never inside verl dataclass namespaces).
2. **Workflow YAML configs** — `examples/configs/*.yaml`, consumed by the `alphaapollo.workflows.*`
   wrappers; each declares `preprocess` steps + a `runner` (module + overrides).

**Environment-specific values you must edit** before running the example scripts (they are pinned
to the author's box): `CUDA_VISIBLE_DEVICES`, `model_path` / `actor_rollout_ref.model.path`,
`data.train_files` / `data.val_files`, `trainer.default_local_dir`, and `trainer.n_gpus_per_node`.
vLLM 0.12 dropped xFormers, so the scripts export `VLLM_ATTENTION_BACKEND=FLASH_ATTN`.

---

## Running

All RL/eval training entry points run through the migrated trainer
`python -m alphaapollo.trainer.main_ppo` / `…main_generation` (Hydra `@main` entries). The example
scripts wrap them with a known-good set of overrides — start there and edit the paths/devices above.

### Reinforcement learning (multi-turn, "每步一行")

```bash
# no-tool informal-math GRPO (edit CUDA_VISIBLE_DEVICES / model_path / data paths inside the script)
bash examples/rl/run_rl_informal_math_no_tool.sh

# tool-integrated variant
bash examples/rl/run_rl_informal_math_tool.sh
```

Equivalent direct invocation:

```bash
python -m alphaapollo.trainer.main_ppo \
  --config-name ppo_trainer_informal_math \
  algorithm.adv_estimator=grpo \
  actor_rollout_ref.model.path=Qwen/Qwen2.5-3B-Instruct \
  data.train_files=$HOME/data/.../train.parquet \
  data.val_files=$HOME/data/.../test.parquet \
  env.env_name=informal_math_training env.rollout.n=8 \
  trainer.n_gpus_per_node=2 trainer.total_epochs=1
```

### CoDaPO RL

CoDaPO (Confidence-and-Difficulty-adaptive Policy Optimization) is selected purely through verl's
public registry — `algorithm.adv_estimator=codapo` plus the `alphaapollo.codapo.*` knobs:

```bash
bash examples/scripts/run_codapo_informal_math_no_tool.sh
# i.e. python -m alphaapollo.trainer.main_ppo \
#        --config-name ppo_trainer_informal_math_codapo \
#        algorithm.adv_estimator=codapo \
#        alphaapollo.codapo.percentile=0.75 \
#        alphaapollo.codapo.repeat_count=4 \
#        alphaapollo.codapo.weight_offset=0.1 ...
```

### Supervised fine-tuning (SFT)

SFT uses verl 0.9's native trainer via `torchrun`:

```bash
bash examples/sft/run_sft_informal_math_no_tool.sh
# i.e. python -m alphaapollo.trainer.main_sft --config-name sft_trainer_informal_math
# (torchrun launcher used for distributed: see the script or INSTALL.md)
```

### Evaluation / multi-turn generation

```bash
bash examples/test/run_test_informal_math_no_tool.sh
# i.e. python -m alphaapollo.trainer.main_generation ...   (n-samples env-driven eval)
```

### Agentic self-evolution

Serve the policy/verifier model(s) first, then run the evolution loop:

```bash
python alphaapollo/utils/ray_serve_llm.py \
  --model_path Qwen/Qwen3-4B-Instruct-2507 --gpus "0,1" --port 8000 --model_id "qwen3_4b_inst"

bash examples/evo/run_evo_informal_math.sh
# i.e. python -m alphaapollo.core.generation.evolving.evolving_main --config examples/configs/vllm_informal_math.yaml
```

### Config-driven wrappers (optional)

The thin `alphaapollo.workflows.*` CLIs run preprocess + trainer from a single YAML:

```bash
python -m alphaapollo.workflows.rl   --config examples/configs/rl_informal_math_no_tool.yaml
python -m alphaapollo.workflows.sft  --config examples/configs/sft_informal_math_no_tool.yaml
python -m alphaapollo.workflows.test --config examples/configs/test_informal_math_no_tool.yaml
python -m alphaapollo.workflows.evo  --config examples/configs/vllm_informal_math.yaml
# extra hydra-style overrides may be appended, e.g.  trainer.total_epochs=2
```

### Merge a trained checkpoint

FSDP shards are merged with verl's native merger (the fork's `model_merger.py` was removed):

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir <ckpt_dir>/actor --target_dir <hf_output_dir>
```

---

## Testing & the regression gate

The GPU-free `tests/poc-scaffold/` suite is the **contract for upgrading verl**: it pins the verl-0.9
public seams AlphaApollo depends on (advantage equivalence, DataProto format, rollout assembly, API
surface, input dataflow, reward migration, weight-sync order, entrypoint import smoke).

```bash
pytest tests/poc-scaffold/   # 37 tests — run after every `git submodule update`
pytest tests/trainer/        # 47 tests — trainer + CoDaPO numeric-parity units
pytest tests/research/       # environment / sandbox tests
```

> Run tests in the environment where the verl submodule is installed editable (`import verl` must
> resolve under `third_party/verl`). GPU RL runs additionally require the validated CUDA/vLLM stack.

---

## Upgrading verl

```bash
cd third_party/verl && git fetch && git checkout <new-sha> && cd -
git add third_party/verl
pytest tests/poc-scaffold/        # gate must stay green; investigate any failure as a seam change
```

The current pin is recorded in `VERSIONS.md`. **Never edit files under `third_party/verl/`** —
all customization belongs in `alphaapollo/`.

---

## Research: CLI sandbox & benchmarks (optional)

`alphaapollo.core.environments.sandbox` provides a unified environment interface for CLI agents against
SWE-bench / TerminalBench. Requires a running Docker daemon (`docker info`).

```bash
pip install -e ".[research]"          # swebench, terminal-bench, docker, pyyaml

# Docker sandbox smoke (no benchmark packages / vLLM needed)
docker pull python:3.11-slim
python tests/research/run_cli_sandbox_env.py        # -> "✓ CLISandboxEnv test runner PASSED"

# TerminalBench env smoke
python tests/research/run_terminalbench_env.py      # -> "✓ TerminalBenchEnv test runner PASSED"

# Full end-to-end smoke (1 SWE-bench + 1 TerminalBench task + split generation)
python tests/research/smoke_test.py \
  --config examples/configs/research/phase1_smoke_test.yaml
#   flags: --skip-terminalbench | --skip-swebench | --skip-splits
```

**Agent context** — generate per-assistant entry files (`CLAUDE.md`, `AGENTS.md`) from a single
`.agent-context/CONTEXT.md` source:

```bash
alphaapollo-context generate            # or: python -m alphaapollo.core.tools.context generate
```

---

## Documentation

Full docs live in [`docs/`](docs/) (ReadTheDocs): getting started, configuration, core modules,
algorithms (RL / SFT / evolving), and contribution guides. Before using the local RAG tool, see
[RAG Service Setup](docs/core-modules/tools.md#rag-service-setup).

## Troubleshooting

### H100 / sm_90a: vLLM or Triton crash at launch

**Symptom:** vLLM or a Triton kernel crashes at startup with an error referencing `sm_90a` (H100 GPU SM architecture):

```
RuntimeError: CUDA error: no kernel image is available for execution on the device
ptxas: fatal   : Unresolved extern function ...
```

**Root cause:** Your `PATH` resolves `ptxas` (the PTX assembler) to an older CUDA installation (e.g., `/usr/local/cuda-11.5/bin/ptxas`) instead of the CUDA 12.x toolchain that built the installed wheels. `ptxas` cannot compile SM 90a (H100) code from a CUDA 11.x binary.

**Fix:** Verify that `which ptxas` points to the CUDA 12.x bin directory:

```bash
which ptxas
# expected: /usr/local/cuda-12.x/bin/ptxas  (or your env's cuda-12.x path)
# NOT: /usr/local/cuda-11.5/bin/ptxas
```

If `ptxas` resolves to the wrong path, prepend the CUDA 12.x bin to your `PATH`:

```bash
export PATH=/usr/local/cuda-12.x/bin:$PATH   # replace 12.x with your installed version
```

Then relaunch the training script.

## Acknowledgement

AlphaApollo is built upon the open-source projects
[verl](https://github.com/volcengine/verl),
[verl-agent](https://github.com/langfengQ/verl-agent/tree/master),
[vllm](https://github.com/vllm-project/vllm), and
[sglang](https://github.com/sgl-project/sglang). We sincerely thank the contributors of these
projects for their valuable work and support.

## Cite

If you find **AlphaApollo** useful in your research, please consider citing our work:

```bibtex
@article{zhou2025alphaapollo,
  title = {{AlphaApollo}: A System for Deep Agentic Reasoning},
  author = {Zhou, Zhanke and Cao, Chentao and Feng, Xiao and Li, Xuan and Li, Zongze and Lu, Xiangyu and Yao, Jiangchao and Huang, Weikai and Cheng, Tian and Zhang, Jianghangfan and Jiang, Tangyu and Xu, Linrui and Zheng, Yiming and Miranda, Brando and Liu, Tongliang and Koyejo, Sanmi and Sugiyama, Masashi and Han, Bo},
  journal = {arXiv preprint arXiv:2510.06261},
  year = {2025}
}
```
