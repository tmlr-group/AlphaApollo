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
- Full usage: see `README.md`

## Code Structure

```
alphaapollo/
├── core/
│   ├── environments/       # Training environments (informal_math_training, informal_math_evolving)
│   ├── generation/verl/    # verl RL/SFT training framework
│   └── tools/              # Python interpreter, RAG
├── research/
│   ├── sandbox/            # CLI sandbox environments for SWE-bench / TerminalBench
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
| `CLISandboxEnv` | `cli_sandbox_env.py` | Docker-based execution environment for SWE-bench |
| `TerminalBenchEnv` | `terminalbench_env.py` | TerminalBench task environment |
| `CLIAgent` | `agent.py` | Multi-turn agent loop with sliding window context |
| `SWEBenchLoader` | `benchmarks/swebench.py` | Loads SWE-bench task instances |
| `TerminalBenchLoader` | `benchmarks/terminalbench.py` | Loads TerminalBench task instances |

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

# Full end-to-end smoke test (requires vLLM serving a model)
python alphaapollo/research/sandbox/smoke_test.py \
  --config examples/configs/research/phase1_smoke_test.yaml
```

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
