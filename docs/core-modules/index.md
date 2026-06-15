---
sidebar_position: 3
---

# Core Modules

This section explains how the AlphaApollo system is built — the internal architecture, key abstractions, and how components interact at runtime.

## Overview

AlphaApollo is organized around four core pillars:

| Module | Description | Key Directory |
|---|---|---|
| [Agent System](./agent-system.md) | The environment-driven, multi-turn agentic reasoning loop | `alphaapollo/core/environments/` |
| [Self-Evolution](./evolution.md) | Iterative policy-verifier self-improvement at inference time | `alphaapollo/core/generation/evolving/` |
| [Dataset Pipeline](./dataset.md) | Data preprocessing scripts for all workflows | `alphaapollo/data_preprocess/` |
| [Tools](./tools.md) | Extensible tool framework for code execution, verification, RAG, KEGG/KGML analysis, lightweight omics workflows, `alphaapollo.core.tools.bio` expanded biology evidence tools, `alphaapollo.core.tools.benchmarks` validation gates with `ALPHAAPOLLO_BENCHMARK_CASES`, `BenchmarkCase`, `BenchmarkCaseResult`, `BenchmarkRunReport`, `run_benchmark_case`, and `run_benchmark_suite`, and `alphaapollo.core.tools.agentic` orchestration with `decompose_biology_question`, `dispatch_specialists`, `synthesize_agentic_response`, `orchestrate_biology_question`, and `AgenticAuditTrail` | `alphaapollo/core/tools/` |

## Architecture at a Glance

```
┌──────────────────────────────────────────────────────┐
│                   AlphaApollo                        │
│                                                      │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │   Tools     │  │   Prompts    │  │   Memory     │ │
│  │ (code, RAG) │  │ (templates,  │  │ (simple,     │ │
│  │             │  │  formatting) │  │  score, ND)  │ │
│  └──────┬──────┘  └──────┬───────┘  └──────┬───────┘ │
│         │                │                 │         │
│         └────────────────┼─────────────────┘         │
│                          ▼                           │
│              ┌───────────────────────┐               │
│              │    Environment Loop   │               │
│              │  (Gym-style step/     │               │
│              │   reset interface)    │               │
│              └───────────┬───────────┘               │
│                          │                           │
│              ┌───────────┴───────────┐               │
│              ▼                       ▼               │
│   ┌──────────────────┐   ┌──────────────────┐        │
│   │   RL Training    │   │   Self-Evolution │        │
│   │  (PPO, GRPO,     │   │  (policy-verifier│        │
│   │   DAPO)          │   │   loops)         │        │
│   └──────────────────┘   └──────────────────┘        │
└──────────────────────────────────────────────────────┘
```

## Related Pages

- [Algorithms](../algorithms/index.md) — Training and inference pipelines
- [Configuration](../configuration/index.md) — YAML config reference
- [Adding a New Tool](../contribution/new-tool.md) — Extend the tool framework
- [Adding a New Environment](../contribution/new-environment.md) — Plug in a new domain
- [Adding a New Algorithm](../contribution/new-algorithm.md) — Create a new workflow
- [KEGG Query Engine](./tools.md#kegg-query-engine) — Phase 1 KEGG benchmark cases, live smoke checks, and package entry points
- [KGML Graph Analysis](./tools.md#kgml-graph-analysis) — Phase 2 hub scoring, stable region/module tracing, and offline smoke coverage
- [Single-Cell and Multi-Omics Pipeline](./tools.md#single-cell-and-multi-omics-pipeline) — Phase 3 `alphaapollo.core.tools.omics` preprocessing, DEG, enrichment, KGML-linked pathway activity, and `integrate_modalities` artifact serialization
- [Agentic Biological Orchestration](./tools.md#agentic-biological-orchestration) — Phase 4 `alphaapollo.core.tools.agentic` planning, `dispatch_specialists`, `synthesize_agentic_response`, `orchestrate_biology_question`, and `AgenticAuditTrail` audit serialization
- [Expanded Biology Tool Integrations](./tools.md#expanded-biology-tool-integrations) — Phase 5 `alphaapollo.core.tools.bio` public evidence APIs including `search_literature`, `lookup_expression_dataset`, `lookup_protein`, `lookup_target_disease_evidence`, `lookup_drug_evidence`, `expanded_biology_specialist_registry`, and `default_expanded_specialist_registry`
- [Benchmarking and Validation](./tools.md#benchmarking-and-validation) — Phase 6 `alphaapollo.core.tools.benchmarks` public benchmark APIs including `ALPHAAPOLLO_BENCHMARK_CASES`, `BenchmarkCase`, `BenchmarkCaseResult`, `BenchmarkRunReport`, `run_benchmark_case`, and `run_benchmark_suite`
