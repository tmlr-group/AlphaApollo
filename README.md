<h1 align="center">
  <img src="docs/assets/alphaapollo-logo.png" alt="AlphaApollo logo" width="160"><br>
  AlphaApollo
</h1>

<p align="center"><strong>Deep agentic reasoning for math, software, biology, and robotics.</strong></p>

<p align="center">
  <a href="https://alphaapollo.org/">Website</a> ·
  <a href="https://arxiv.org/abs/2510.06261">Paper</a> ·
  <a href="docs/INSTALL.md">Installation</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

AlphaApollo runs **multi-turn agents inside configurable reasoning workflows**.
A solver agent can run code, inspect a repository, query a biological tool, or
act in a robot environment, and each observation informs its next turn. The
workflow can send a candidate to a verifier, ask for a revision, keep a
population of candidates for search, or select among samples. Every run records
the answer together with the trajectory that produced it, so you can inspect
failures, compare configurations, score runs on benchmarks, and export
trajectories for harness search or model training.

## Install

AlphaApollo needs Python 3.10+ and the AlphaCore runtime. Install AlphaCore and
its command-line package from GitHub, then install AlphaApollo from a checkout:

```bash
git clone https://github.com/tmlr-group/AlphaApollo.git
cd AlphaApollo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install \
  "alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli"
python -m pip install -e ".[cli]"
```

Live model endpoints, scored benchmarks (AlphaDiana), the browser Workbench,
harness or model improvement (AlphaHebe), and development setups need further
extras. The [installation guide](docs/INSTALL.md) lists each profile.

## Quickstart

Run one arithmetic task offline from the checkout. A built-in scripted backend
supplies the model response, so you need no model credentials, dataset download,
or simulator.

```sh
run_dir="$(mktemp -d)/apollo"
alpha-workflow \
  --config examples/basic/local_inference/workflow.yaml \
  --set 'runtimes.solver.options.backend={type: fake, options: {text: "5"}}' \
  --workdir "$run_dir" &&
python -I examples/basic/local_inference/inspect_results.py "$run_dir" \
  --inputs examples/basic/local_inference/single.jsonl
```

The inspector reports `result_count: 1`, `trajectory_count: 1`,
`exact_text_matches: 1`, and an empty `execution_issues` list. The row for
`arithmetic-001` is `completed` with text `5`.

| File in `$run_dir` | What it shows |
| --- | --- |
| `workflow_results.jsonl` | The result for `arithmetic-001` and its trajectory reference. |
| `trajectories.jsonl` | The generation request and response from the scripted backend. |
| `workflow-step-000001.json` | The completed solver step and its persisted output. |

Next, point the same workflow at a real model, run a scored AIME task, or open
the browser Workbench: see the [full Quickstart](docs/guides/quickstart.md) and
the [example catalog](examples/README.md).

## How it fits together

AlphaApollo is one of four packages. Install only what your workload needs.

| Package | Role | Needed for |
| --- | --- | --- |
| [AlphaCore](https://github.com/tmlr-group/AlphaCore) | Model adapters, sandboxed tool execution, and shared runtime contracts. Ships the `alpha-workflow` / `alpha` CLI (`alphacore-cli`) and the browser Workbench (`alphacore-gui`). | Every run. |
| **AlphaApollo** (this repository) | Workflows, native and external agent loops, verifiers, selection, domain tools, and run records. | Every run. |
| [AlphaDiana](https://github.com/tmlr-group/AlphaDiana) | Benchmark datasets and graders. Private reference answers stay on the grading side. | Scored benchmark runs. |
| [AlphaHebe](https://github.com/tmlr-group/AlphaHebe) | Harness search (prompt and workflow optimization) and model training. | Improving a harness or a model. |

A run goes through four stages:

1. **Compose.** `WorkflowConfig` defines roles, agent and verifier steps, and
   routes; `RunConfig` binds them to models, tools, inputs, budgets, and output
   storage. Entry points are `alpha-workflow`, the Python
   [`execute_problem()`](alphaapollo/execution.py) API, and the task service used
   by the Workbench. [Workflow reference](alphaapollo/workflows/README.md)
2. **Execute.** The native runtime runs each role turn by turn and routes tool
   calls through configured tool grants. External agents such as Codex and Pi
   can run the loop instead. [Runtime and workflows](docs/guides/reasoning/runtime-and-workflows.md)
3. **Verify and select.** Feedback can route a candidate to revision, a
   deterministic checker can certify it, and selection policies pick the final
   output. [Reasoning contract](alphaapollo/reasoning/README.md)
4. **Record.** Results, trajectories, and step checkpoints are written to the
   run directory for inspection, resume, replay, and export.
   [Replay a recorded run](examples/basic/replay/README.md)

See [cross-repository interfaces](docs/architecture/interfaces.md) and the
[implementation map](docs/architecture/layout.md) for details.

## Domains

| Domain | What the agent works with | Start here |
| --- | --- | --- |
| **Math** | Problem statements, scientific computation tools (Python, CGAL, SageMath, Regina, MATLAB), and evaluators for construction and search tasks such as Circle Packing. | [Math examples](examples/math/README.md) · [Results](docs/domains/math/results.md) |
| **Software** | A task workspace, file and command tools, and executable repair checks. | [Software examples](examples/software/README.md) · [Results](docs/domains/software/results.md) |
| **Biology** | Public biological evidence, gene and pathway tools, and optional STATE perturbation models. | [Bio examples](examples/bio/README.md) · [Results](docs/domains/bio/results.md) |
| **Robotics** | Typed observations and actions in bounded episodes, with planning, calibrated geometric tools, and VLA policy components. RoboDojo is the primary benchmark. | [Robotics docs](docs/domains/robotics/README.md) · [Results](docs/domains/robotics/results.md) |

## Results

Headline benchmarks across all four domains. Full per-task breakdowns,
ablations, error bars, and evaluation protocols live in each domain's results
page.

![AlphaApollo cross-domain benchmark results across Math (ALE-Bench Lite), Software (FlashInfer-Bench), Biology (PerturbHD Recall@5%), and Robotics (RoboDojo Fast-50).](docs/assets/results-overview.png)

| Domain | Benchmark & Setup | Baseline(s) | **AlphaApollo** | Key Takeaway | Report |
| --- | --- | --- | --- | --- | --- |
| **Math** | ALE-Bench Lite (10 heuristic optimization tasks) | Direct `1,179.8` · Pi `1,674.3` | **`1,906.7`** mean Performance | Highest on **9/10** tasks (up to `+834` over Pi on AHC026) | [Math results](docs/domains/math/results.md) |
| **Software** | FlashInfer-Bench (3 GPU kernels, Qwen3.8-27B-FP8 on A100, 3 seeds) | Direct `1.009×` · Pi `1.056×` | **`1.201×`** mean (`1.232×` best) | Beats Direct & Pi on **3/3** kernels (GEMM `0.822× → 1.070×`) | [Software results](docs/domains/software/results.md) |
| **Biology** | PerturbHD (4 cell lines × 150 TEST tasks, 3 splits, Pi + Qwen3.8-27B-FP8 + STATE) | Virtual Cell (STATE-only) `28.5–34.1%` · Pi + Qwen `7.3–11.7%` | **`35.3–40.7%`** Recall@5% (`7.4–13.2%` @FDR20%) | Exceeds STATE-only on **4/4** cell lines (`+4.0` to `+6.8 pp` Recall@5%) | [Bio results](docs/domains/bio/results.md) |
| **Robotics** | RoboDojo 5-task subset (`l0–9`, 50 eps/method, GPT-6.1 Terra low, RTX 3090) | Direct VLA `28.0%` · Vanilla `24.0%` · Pi `30.0%` | **`58.0%`** (`29/50`; rigid `57.5%`) | **`+28.0 pp`** vs Pi with **`-70%`** turns and **`-76%`** tokens | [Robotics results](docs/domains/robotics/results.md) |

Robotics ablations on 50 held-out layouts (`l10–19`) across 5 GPU classes (RTX
3090, RTX 4090, A100-80G, A800-80G, L40S-48G) and Qwen3.8-27B-FP8 results are
reported in [docs/domains/robotics/results.md](docs/domains/robotics/results.md).

## Repository layout

```text
.
├── alphaapollo/     Python package: workflows, reasoning, tools, domains, records, configs
├── examples/        Runnable recipes: basic, math, software, bio, robotics, integrations
├── docs/            Installation, guides, architecture, and domain settings
├── tests/           Unit, contract, and integration tests
├── scripts/         Developer checks (package, wheel, workbench) and domain helpers
├── install/         Optional virtual-environment setup script
├── third_party/     Pinned upstream submodules (OpenPI, VLA evaluation harness)
├── .agents/         Development skills for coding agents
└── pyproject.toml   Package metadata, dependencies, and extras
```

## Documentation

- [Installation](docs/INSTALL.md) and [Quickstart](docs/guides/quickstart.md)
- [Documentation index](docs/README.md) and [example catalog](examples/README.md)
- [Workbench](docs/guides/environments/alpha-workbench.md) and
  [local model setup](docs/guides/environments/mac-local-development.md)
- [Contributing](CONTRIBUTING.md), [development guide](docs/DEVELOPMENT.md), and
  [test map](tests/README.md)
- [Changelog](CHANGELOG.md) and [security policy](SECURITY.md)

## Citation

If you use AlphaApollo in your research, please cite:

```bibtex
@misc{zhou2026alphaapollodeepagenticreasoning,
  title = {{AlphaApollo}: A System for Deep Agentic Reasoning},
  author = {Zhanke Zhou and Chentao Cao and Xiao Feng and Xuan Li and
            Zongze Li and Xiangyu Lu and Jiangchao Yao and Weikai Huang and
            Tian Cheng and Jianghangfan Zhang and Tangyu Jiang and
            Linrui Xu and Yiming Zheng and Brando Miranda and
            Tongliang Liu and Sanmi Koyejo and Masashi Sugiyama and Bo Han},
  year = {2026},
  eprint = {2510.06261},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2510.06261}
}
```

## License

AlphaApollo is released under the [Apache 2.0 license](LICENSE). Third-party
attributions are in [NOTICE.txt](NOTICE.txt).
