---
sources:
  - README.md
targets:
  - claude
  - codex
---

<!-- Single source of truth for cross-agent project context. Manually maintained. -->
<!-- Edit this file, then run: alphaapollo-context generate -->

# AlphaApollo — Project Context

## Overview

AlphaApollo is an agentic reasoning framework that orchestrates multiple models and tools to enable iterative, verifiable, and self-evolving reasoning. It supports tool-integrated reasoning, agentic post-training (multi-turn SFT and RL), and agentic self-evolution.

Key entry points:
- **Agentic reasoning**: `python -m alphaapollo.workflows.test`
- **Agentic learning (SFT/RL)**: `python -m alphaapollo.workflows.sft` / `python -m alphaapollo.workflows.rl`
- **Agentic self-evolution**: `python -m alphaapollo.workflows.evo`
- **API-based generation test**: `python -m alphaapollo.core.generation.api_generation --config examples/configs/generation_api.yaml`
- Full usage: see `README.md`

## Code Structure

```
alphaapollo/
├── core/
│   ├── environments/       # Training environments
│   │   ├── informal_math_training/   # Math reasoning RL training
│   │   ├── informal_math_evolving/   # Math self-evolution RL training
│   │   ├── cli_sandbox/              # SWE-bench CLI RL training
│   │   ├── terminalbench/            # TerminalBench CLI RL training
│   │   ├── pinchbench/               # PinchBench CLI RL training
│   │   ├── env_manager.py            # EnvironmentManagers + make_envs() factory
│   │   ├── base.py                   # EnvironmentManagerBase ABC
│   │   ├── memory/                   # Memory modules (Simple, Evolving, etc.)
│   │   └── prompts/                  # Prompt templates per env type
│   ├── generation/verl/    # verl RL/SFT training framework
│   └── tools/              # Python interpreter, RAG
├── research/
│   ├── sandbox/            # CLI sandbox environments (general-purpose Docker sandbox + benchmark integrations)
│   └── context/            # Cross-agent context management (this module)
├── utils/
│   └── ray_serve_llm.py    # Serve a model via Ray + vLLM
└── workflows/              # Top-level entry points (test, sft, rl, evo)
```

## Research: CLI Sandbox (`alphaapollo/research/sandbox/`)

Unified environment interface for running CLI agents against benchmark tasks.

### Key classes

| Class | File | Description |
|-------|------|-------------|
| `BaseEnv` | `base_env.py` | Abstract base: `execute(cmd)`, `reset()`, `get_state()` |
| `CLISandboxEnv` | `cli_sandbox_env.py` | General-purpose Docker bash sandbox (works with any image; used for SWE-bench and custom benchmarks) |
| `TerminalBenchEnv` | `terminalbench_env.py` | TerminalBench task environment |
| `PinchBenchEnv` | `pinchbench_env.py` | PinchBench task environment (Docker-based, 23 tasks) |
| `CLIAgent` | `agent.py` | Multi-turn agent loop with sliding window context |
| `SWEBenchLoader` | `benchmarks/swebench.py` | Loads SWE-bench task instances |
| `TerminalBenchLoader` | `benchmarks/terminalbench.py` | Loads TerminalBench task instances |
| `PinchBenchLoader` | `benchmarks/pinchbench.py` | Loads PinchBench task instances (23 tasks, 8 categories) |

### Data structures

```python
EnvResult(stdout, stderr, exit_code, fs_diff: FsDiff)
FsDiff(created, deleted, modified)
StateSnapshot(cwd, working_dir_contents)
TaskInstance(task_id, task_description, benchmark, metadata)
```

### Running the sandbox

```bash
pip install -e ".[research]"
docker pull python:3.11-slim

# Test Docker sandbox
python alphaapollo/research/sandbox/run_cli_sandbox_env.py

# Test TerminalBench env
pip install terminal-bench
python alphaapollo/research/sandbox/run_terminalbench_env.py

# Test PinchBench env (no extra deps)
python alphaapollo/research/sandbox/run_pinchbench_env.py --check-only

# Full end-to-end smoke test (requires vLLM serving a model)
python alphaapollo/research/sandbox/smoke_test.py \
  --config examples/configs/research/phase1_smoke_test.yaml
```

> **Note:** `CLISandboxEnv` accepts any Docker image and is not limited to SWE-bench.
> Swap `image_name` for `ubuntu:22.04`, `node:20-slim`, or any custom image.
> See the class docstring in `cli_sandbox_env.py` for usage examples.

## Research: Context Management (`alphaapollo/research/context/`)

Generates per-agent entry files from a single `.agent-context/CONTEXT.md` source.

### How it works

- `CLAUDE.md` — written with `@.agent-context/CONTEXT.md` (Claude Code native `@import`)
- `AGENTS.md` — written with full context body inlined (for OpenAI Codex)

Once committed, any AI assistant that opens the project loads the full context automatically — no manual setup needed.

### Usage

```bash
alphaapollo-context generate            # generate for all targets
alphaapollo-context generate --target claude
alphaapollo-context generate --target codex
```

### Key classes

| Class | File | Description |
|-------|------|-------------|
| `ContextGenerator` | `core.py` | Reads CONTEXT.md, dispatches to adapters |
| `ClaudeAdapter` | `adapters/claude.py` | Writes CLAUDE.md with @import |
| `CodexAdapter` | `adapters/codex.py` | Writes AGENTS.md with inlined body |

## RL Training: CLI Benchmark Environments (`alphaapollo/core/environments/`)

The three CLI sandbox environments (CLISandbox, TerminalBench, PinchBench) are integrated into the RL training framework alongside the existing InformalMath environments.

### Architecture

Each CLI benchmark env follows the `informal_math_training/` pattern:

```
alphaapollo/core/environments/{env_name}/
├── __init__.py          # Exports build_{name}_envs + {name}_projection
├── core.py              # Re-exports Env, EnvStepOutput from informal_math_training
├── env.py               # Single-env wrapper (wraps research.sandbox.{Env})
├── envs.py              # Vectorized MultiProcessEnv (thread-pool, batch padding)
└── projection.py        # Action projection: <bash_command>/<answer> extraction
```

### Key classes

| Class | File | Description |
|-------|------|-------------|
| `CLISandboxEnvironmentManager` | `env_manager.py` | RL manager for SWE-bench tasks (Docker) |
| `TerminalBenchEnvironmentManager` | `env_manager.py` | RL manager for TerminalBench tasks |
| `PinchBenchEnvironmentManager` | `env_manager.py` | RL manager for PinchBench tasks (subprocess) |
| `CLISandboxTrainingEnv` | `cli_sandbox/env.py` | Single-env wrapper for CLISandboxEnv |
| `TerminalBenchTrainingEnv` | `terminalbench/env.py` | Single-env wrapper for TerminalBenchEnv |
| `PinchBenchTrainingEnv` | `pinchbench/env.py` | Single-env wrapper for PinchBenchEnv (Docker) |

### Reward signal

Binary: `solved=1.0` / `unsolved=0.0`. Maps `check_solved()` from the research sandbox BaseEnv to `info['won']` in the RL training loop.

### Action format

All three envs share the `<bash_command>...</bash_command>` action format. The agent submits `<answer>done</answer>` when the task is complete.

### Running RL training

```bash
# 1. Serve a model via vLLM
python alphaapollo/utils/ray_serve_llm.py --model_path Qwen/Qwen2.5-7B-Instruct --gpus "0" --port 8000

# 2. Run RL training with CLI sandbox env
python -m alphaapollo.workflows.rl --config examples/configs/rl_cli_sandbox.yaml

# Key config overrides:
#   env.env_name=cli_sandbox          # or terminalbench, pinchbench
#   env.max_steps=8                   # max bash commands per episode
#   env.cli_sandbox.docker_image=python:3.11-slim
```

### Running generation test (pure inference, no training)

```bash
# Test with CLI sandbox environment (inference only, no gradient updates)
python -m alphaapollo.workflows.test \
  --config examples/configs/rl_cli_sandbox.yaml \
  env.env_name=cli_sandbox \
  env.max_steps=8
```

### `make_envs()` dispatch

The `make_envs(config)` factory in `env_manager.py` dispatches on `config.env.env_name`:

| `env_name` | EnvironmentManager | Underlying Sandbox |
|------------|-------------------|--------------------|
| `informal_math_training` | `InformalMathTrainingEnvironmentManager` | Math tools (Python, RAG) |
| `informal_math_evolving` | `InformalMathEvolvingEnvironmentManager` | Math self-evolution |
| `cli_sandbox` | `CLISandboxEnvironmentManager` | Docker (CLISandboxEnv) |
| `terminalbench` | `TerminalBenchEnvironmentManager` | Docker-compose (TerminalBenchEnv) |
| `pinchbench` | `PinchBenchEnvironmentManager` | Docker (PinchBenchEnv) |

### API-based generation test (no GPU required)

For running generation tests against remote APIs (OpenAI, Anthropic, etc.) without local GPU:

```bash
# With OpenAI API
python -m alphaapollo.core.generation.api_generation \
  --config examples/configs/generation_api.yaml \
  --base-url https://api.openai.com/v1 \
  --api-key sk-xxx \
  --model gpt-4.1-mini \
  --env-name cli_sandbox

# With local vLLM endpoint
python -m alphaapollo.core.generation.api_generation \
  --config examples/configs/generation_api.yaml \
  --base-url http://localhost:8000/v1 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --env-name informal_math_training
```

Works with ALL environments registered in `make_envs()`. Outputs pass@1 metrics + JSON results file.

## Environment Setup

```bash
conda create -n alphaapollo python==3.12 -y
conda activate alphaapollo
bash installation.sh
```

- **Docker**: required for sandbox environments (`docker info` to verify)
- **vLLM model serving**: `python alphaapollo/utils/ray_serve_llm.py --model_path <model> --gpus "0" --port 8000`
- **Tests**: `pytest alphaapollo/research/tests/ -q`

## Conventions

- Python 3.12, Apache 2.0 license
- Ruff linting (`line-length = 300`)
- Config: OmegaConf YAML + Hydra (`examples/configs/`)
- New research code goes in `alphaapollo/research/`
- Tests: `alphaapollo/research/tests/test_*.py` (pytest)
