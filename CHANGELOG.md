# Changelog

All notable changes to AlphaApollo are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## AlphaApollo v3 - 2026-11-28

AlphaApollo v3 is a rewrite of the system as one of four packages: AlphaCore
(shared runtime), AlphaApollo (reasoning workflows), AlphaDiana (datasets and
grading), and AlphaHebe (harness search and training).

### Added

- **Configurable reasoning workflows.** `WorkflowConfig` defines roles, agent
  and verifier steps, and conditional routes with bounded cycles; `RunConfig`
  binds them to models, environments, tools, inputs, budgets, and storage.
  Hydra presets cover single-solver, tool-using, and ensemble runs.
- **Agent runtimes.** A native multi-turn runtime that batches active tasks and
  records generation requests, responses, and environment transitions, plus
  external agent runtimes (Codex and Pi) with an MCP bridge to AlphaApollo tools.
- **Verification and selection.** Revision routes, deterministic witness
  checks, ensemble selection such as majority vote, and population-based search
  for math construction tasks.
- **Tool execution.** Per-task tool grants and workspace scope on top of
  AlphaCore's sandboxed execution, including math tools such as CGAL,
  SageMath, Regina, and MATLAB.
- **Entry points.** The `execute_problem()` Python API, the `alpha-workflow`
  command (from `alphacore-cli`), and a task service for persistent tasks in the
  AlphaCore browser Workbench.
- **Run records.** Trajectories, workflow results, and step checkpoints for
  inspection, resume, and browser replay of recorded runs.
- **Domains.** Math (iterative construction and search such as Circle Packing,
  ALE-Bench, HorizonMath, AlgoTune, and scored AIME 2026), Software (workspace
  repair and FlashInfer-Bench kernels), Biology (gene and pathway tools, STATE
  perturbation models, PerturbHD), and Robotics (RoboDojo with planning,
  perception, and OpenPI policy components).
- **Integrations.** AlphaDiana for benchmark datasets and graders; AlphaHebe for
  prompt and workflow search (including GEPA, ComBEE, and AFlow adapters) and for
  exporting trajectories to SFT training.
- An offline Quickstart with a scripted backend, and runnable examples for each
  domain.

### Changed

- Command-line and browser applications moved to AlphaCore's `alphacore-cli`
  and `alphacore-gui` distributions; AlphaApollo's former CLI module paths
  were removed.
- Training (verl) and optimization providers are owned by AlphaHebe and
  installed through the `learning` and `optimization` extras.
