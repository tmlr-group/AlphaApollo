# Runnable examples

Choose a domain or the basic execution recipes. These examples use public Apollo
execution and workflow APIs; formal evaluation (AlphaDiana) and training
(AlphaHebe) are optional providers. Install them as described in
[docs/INSTALL.md](../docs/INSTALL.md).

- [Basic](basic/README.md): local inference, search, research, MCP tools and replay.
- [Math](math/README.md): iterative search workflows, scientific tools and benchmark adapters.
- [Bio](bio/README.md): scientific records, semantic tools, PerturbHD and STATE workflows.
- [Robotics](robotics/README.md): RoboDojo episodes, planning, policies and actions.
- [Software](software/README.md): FlashInfer-Bench kernel generation.
- [Workflows](workflows/README.md): orchestration-only workflow examples.
- [Training export](training_export/README.md) and
  [optional integrations](integrations/README.md): AlphaHebe training recipes.

## Prerequisites

"Offline" means the example runs without a model endpoint, dataset download or
container. Every live example also needs the AlphaApollo extras named in its README.

| Example | Offline | Model or agent | Data and runtimes | Sibling packages |
| --- | --- | --- | --- | --- |
| [basic/local_inference](basic/local_inference/README.md) | Yes, with the scripted backend ([Quickstart](../docs/guides/quickstart.md)) | Local OpenAI-compatible server (llama.cpp) for live runs | - | AlphaCore CLI |
| [basic/replay](basic/replay/README.md) | Yes | - | Checked-in replay bundles | AlphaCore GUI |
| [basic/react_mcp](basic/react_mcp/README.md) | No | OpenAI-compatible endpoint | Web search API key for `web.yaml` | - |
| [basic/deep_search](basic/deep_search/README.md), [basic/deep_research](basic/deep_research/README.md) | No | OpenAI-compatible endpoint | Web search API key; benchmark data for batch runs | AlphaDiana for benchmark preparation |
| [workflows](workflows/README.md) | Yes | - | - | - |
| [math](math/README.md) iterative tasks (steiner, robot routing, non-obtuse mesh, jobshop) | `--validate-only` | Codex CLI | - | - |
| [math/circle_packing](math/circle_packing/README.md) | No | Codex or another configured agent for search | Podman image | - |
| [math/cgal_remeshing](math/cgal_remeshing/README.md) | Smoke test only | Codex CLI | Podman CGAL image; Stanford Armadillo download | - |
| [math/matlab_topology](math/matlab_topology/README.md) | `--validate-only` | Codex CLI | Licensed MATLAB and MATLAB Engine | - |
| [math/sage_spectral](math/sage_spectral/README.md) | `--validate-only` | Codex CLI | SageMath | - |
| [math/knot_simplification](math/knot_simplification/README.md) | `--validate-only` | Codex CLI | Regina (`math-regina` extra) | - |
| [math/aime](math/aime/README.md) | No | OpenAI-compatible endpoint | AIME 2026 dataset download | AlphaDiana |
| [math/ale_bench](math/ale_bench/README.md), [horizon_math](math/horizon_math/README.md), [algotune](math/algotune/README.md) | No | OpenAI-compatible endpoint or agent | Upstream data download; Docker judge images for ALE-Bench; a disposable sandbox for HorizonMath/AlgoTune | AlphaDiana |
| [bio](bio/README.md) | Quick offline validation only | OpenAI-compatible endpoint and Pi agent | Linux x86-64, Podman images, public datasets; GPU and STATE checkpoints for perturbation inference | AlphaDiana |
| [software/flashinfer_bench](software/flashinfer_bench/README.md) | No | OpenAI-compatible endpoint and Pi agent | NVIDIA GPU (A100 in the reported runs), contest dataset | AlphaDiana |
| [training_export](training_export/README.md) | No | Tiny local checkpoint | Apple Silicon Mac with PyTorch MPS | AlphaDiana, AlphaHebe |
| [integrations](integrations/README.md) | No | - | GPUs and training data | AlphaHebe |
| [robotics](robotics/README.md) | No | OpenAI-compatible endpoint | RoboDojo simulator (Isaac Sim) and policy servers on NVIDIA GPUs | AlphaDiana |
| [jev](jev/README.md) | No | Decision-model endpoint (System One protocol); host runtimes use the scripted backend | Node.js 18+ | - |
