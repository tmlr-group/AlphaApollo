<h1 align="center">
  <img src="docs/assets/alphaapollo-logo.png" alt="AlphaApollo logo" width="160"><br>
  AlphaApollo
</h1>

<p align="center"><strong>Deep agentic reasoning for math, software, biology, and robotics.</strong></p>

<p align="center">
  <a href="https://alphaapollo.org/">Website</a> ·
  <a href="https://arxiv.org/abs/2510.06261">Paper</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/INSTALL.md">Installation</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

**AlphaApollo** is an open system for **deep agentic reasoning** across math,
software, biology, and robotics. Rather than relying on raw prompting or generic
coding shells alone, it equips native and external agents (such as Pi and Codex)
with **domain tools, reusable skills, specialist models, and closed-loop
workflows** — spanning scientific computation, GPU kernel profiling, virtual-cell
perturbation models, and calibrated robot perception with VLA policies. Every
run records structured trajectories, tool artifacts, and execution evidence for
inspection, reproducible benchmarking ([AlphaDiana](https://github.com/tmlr-group/AlphaDiana)),
and automated harness or model optimization ([AlphaHebe](https://github.com/tmlr-group/AlphaHebe)).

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

Full reports: [Math](docs/domains/math/results.md) · [Software](docs/domains/software/results.md) · [Biology](docs/domains/bio/results.md) · [Robotics](docs/domains/robotics/results.md) (including 50 held-out `l10–19` layouts across 5 GPU classes and Qwen3.8-27B-FP8).

## How it fits together

AlphaApollo is one of four packages. Install only what your workload needs.

| Package | Role | Needed for |
| --- | --- | --- |
| **AlphaApollo** (this repository) | Workflows, native and external agent loops, verifiers, selection, domain tools, and run records. | Every run. |
| [AlphaCore](https://github.com/tmlr-group/AlphaCore) | Model adapters, sandboxed tool execution, and shared runtime contracts. Ships the `alpha-workflow` / `alpha` CLI (`alphacore-cli`) and the browser Workbench (`alphacore-gui`). | Every run. |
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
