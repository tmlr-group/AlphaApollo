<h1 align="center">
  <img src="docs/assets/alphaapollo-logo.png" alt="AlphaApollo logo" width="160"><br>
  AlphaApollo v3
</h1>

<p align="center"><strong>Deep agentic reasoning for math, software, biology, and robotics.</strong></p>

<p align="center">
  <a href="#how-it-fits-together">Architecture</a> ·
  <a href="#domain-systems">Domains</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="https://alphaapollo.org/">Website</a> ·
  <a href="https://arxiv.org/abs/2510.06261v2">Paper</a>
</p>

AlphaApollo runs **multi-turn agents inside configurable reasoning workflows**.
A solver can run code, inspect a repository, query a biological tool, or act in
a robot environment. Its observations inform the next model turn. The workflow
can then send the resulting candidate to a verifier, ask for a revision, or
select from several samples. The run records the answer and the execution that
produced it, so you can inspect a failure, compare configurations, or export
eligible evidence for training.

For example, a Circle Packing workflow proposes a candidate construction,
evaluates its geometry, and feeds the evaluation back into further search. An
AIME workflow solves a public problem under configured budgets, then
grades the selected answer against a private reference. The same orchestration
lets experiments vary the solver, tool access, number of samples, and
verification policy independently. [Circle Packing](examples/math/circle_packing/README.md) ·
[AIME](alphaapollo/workflows/README.md#aime-2026-scored-runs)

## How it fits together

| Goal | Repositories | What the run produces |
| --- | --- | --- |
| [Answer one question](#answer-one-question) | AlphaApollo + AlphaCore | A task answer, status, and trajectory. |
| [Run a benchmark](#run-a-benchmark) | AlphaApollo + AlphaCore + AlphaDiana | Per-case grades, trajectories, and an aggregate report. |
| [Improve a harness or model](#improve-a-harness-or-model) | AlphaApollo + AlphaCore + AlphaDiana + AlphaHebe | A measured harness candidate or a new model checkpoint, with run lineage. |

Solid arrows show requests or data handoffs. The dashed arrow points to
AlphaCore, the shared runtime foundation.

### Answer one question

Submit an individual question or workspace task as you would to a coding
assistant. The AlphaCore CLI's `alpha run` invokes AlphaApollo's
`execute_problem()` once. The Workbench uses AlphaApollo's task service for
conversations, progress, and approvals. AlphaApollo checks tool grants and
routes allowed calls to the configured executor.
[Single-task CLI](https://github.com/tmlr-group/AlphaCore/tree/main/apps/cli) ·
[Python API](alphaapollo/execution.py) · [Workbench](docs/guides/environments/alpha-workbench.md) ·
[Tool execution boundary](#tool-execution-boundary)

```mermaid
---
config:
  flowchart:
    rankSpacing: 34
    nodeSpacing: 30
    padding: 12
    wrappingWidth: 210
---
flowchart TB
    accTitle: Individual task with AlphaApollo and AlphaCore
    accDescr: AlphaApollo answers an individual question or workspace task and records a trajectory. AlphaCore supplies model adapters, sandboxing, and shared execution.

    REQUEST["Question or workspace task"]
    APOLLO["<b>AlphaApollo</b><br/>Run the model and tool loop<br/>Return answer and trajectory"]
    CORE["<b>AlphaCore</b><br/>Model adapters, sandbox, and shared execution"]

    REQUEST --> APOLLO
    APOLLO -.-> CORE

    classDef application fill:#edf3fb,stroke:#6882a5,color:#192d49
    classDef foundation fill:#efeef2,stroke:#766e81,color:#292332,stroke-width:2px
    class APOLLO application
    class CORE foundation
```

Start with the [offline CLI Quickstart](#quickstart) to inspect one task and
its files. For a live model or a persistent conversation, use
[small local inference](examples/basic/local_inference/README.md) or
[Workbench setup](docs/guides/environments/alpha-workbench.md).

### Run a benchmark

In scored AIME 2026, AlphaDiana prepares the benchmark split and supplies the
deterministic grader. AlphaApollo runs the solver and any configured verifier
with AlphaCore, then passes selected answers to the grader. Private references
stay on the grading side. AlphaApollo writes per-case evidence and the
aggregate report. [AIME workflow](alphaapollo/workflows/README.md#aime-2026-scored-runs) ·
[Math information flow](docs/guides/reasoning/math-information-flow.md)

```mermaid
---
config:
  flowchart:
    rankSpacing: 34
    nodeSpacing: 30
    padding: 12
    wrappingWidth: 200
---
flowchart TB
    accTitle: Benchmark with AlphaApollo, AlphaDiana, and AlphaCore
    accDescr: AlphaDiana supplies public tasks to AlphaApollo. AlphaApollo returns selected answers for grading and writes the report using the grades. Private reference answers stay on the AlphaDiana grading side. AlphaCore is the shared runtime foundation.

    subgraph WORKLOAD["Benchmark workflow"]
        direction LR
        DIANA["<b>AlphaDiana</b><br/>Prepare cases<br/>Grade with private answers"]
        APOLLO["<b>AlphaApollo</b><br/>Run benchmark cases<br/>Write results and report"]
        DIANA -->|Public cases, grades| APOLLO
        APOLLO -->|Selected answers| DIANA
    end
    CORE["<b>AlphaCore</b><br/>Shared execution and runtime contracts"]

    WORKLOAD -.-> CORE

    classDef application fill:#edf3fb,stroke:#6882a5,color:#192d49
    classDef evaluation fill:#edf5ef,stroke:#658770,color:#1a3524
    classDef foundation fill:#efeef2,stroke:#766e81,color:#292332,stroke-width:2px
    class APOLLO application
    class DIANA evaluation
    class CORE foundation
    style WORKLOAD fill:transparent,stroke:#8893a1,stroke-width:1px
```

Use the [scored AIME installation profile](INSTALL.md#choose-an-installation),
the prepared dataset, and a compatible model endpoint. Run the
[one-case check](docs/guides/quickstart.md#run-one-scored-aime-task) first. For the
full selected split, run the same launcher with a fresh `--workdir` and omit
the one-case `execution.limit=1` override. Check the dataset manifest,
per-case grades and failures, and `report.json` before interpreting aggregate
scores.

### Improve a harness or model

Choose what can change and record the baseline, evaluation inputs, and
budgets. Harness search changes a versioned prompt or supported workflow
artifact. Model training updates a checkpoint using authorized training
data. Measure improvement by comparing the candidate and baseline on the
same held-out cases with AlphaDiana.

```mermaid
---
config:
  flowchart:
    rankSpacing: 34
    nodeSpacing: 30
    padding: 12
    wrappingWidth: 185
---
flowchart TB
    accTitle: Harness and model improvement with all four Alpha systems
    accDescr: AlphaHebe supplies candidates for testing. AlphaApollo runs the trials, sends answers to AlphaDiana for grading, and returns search feedback or an authorized SFT batch to AlphaHebe. AlphaHebe searches harness variants or trains a checkpoint. AlphaCore is the shared runtime foundation.

    subgraph WORKLOAD["Improvement workflow"]
        direction LR
        HEBE["<b>AlphaHebe</b><br/>Search harness variants<br/>or train a checkpoint"]
        APOLLO["<b>AlphaApollo</b><br/>Run trials<br/>Export authorized SFT data"]
        DIANA["<b>AlphaDiana</b><br/>Grade trial outputs"]

        HEBE -->|Candidate| APOLLO
        APOLLO -->|Feedback or SFT batch| HEBE
        APOLLO -->|Answers| DIANA
        DIANA -->|Scores| APOLLO
    end
    CORE["<b>AlphaCore</b><br/>Shared execution and runtime contracts"]

    WORKLOAD -.-> CORE

    classDef application fill:#edf3fb,stroke:#6882a5,color:#192d49
    classDef evaluation fill:#edf5ef,stroke:#658770,color:#1a3524
    classDef improvement fill:#f1ebf8,stroke:#856a9b,color:#362344
    classDef foundation fill:#efeef2,stroke:#766e81,color:#292332,stroke-width:2px
    class APOLLO application
    class DIANA evaluation
    class HEBE improvement
    class CORE foundation
    style WORKLOAD fill:transparent,stroke:#8893a1,stroke-width:1px
```

- **Harness.** AlphaApollo provides prompt and workflow adapters. To score prompt
  candidates with AlphaDiana, supply a AlphaDiana-backed `search_score_result` and a
  separate `promotion_evidence_builder` through the Python API. The checked-in
  Circle Packing prompt recipe uses the environment's terminal score. The
  AFlow workflow adapter is available programmatically. [AlphaApollo–AlphaHebe adapter guide](alphaapollo/integrations/hebe/README.md) ·
  [Evaluator hooks](alphaapollo/integrations/hebe/main.py) ·
  [Circle Packing example](examples/math/circle_packing/configs/optimization_gepa.yaml)
- **Model.** In the SFT walkthrough, AlphaApollo binds selected trajectory IDs,
  exact native token capture, authorization, and checkpoint identity. It
  calls AlphaDiana's exact-match scorer and exports the eligible batch. AlphaHebe
  returns a training receipt and a checkpoint. The published smoke run
  verifies checkpoint reload and generation. Run a separate held-out
  evaluation to measure model quality.
  [AlphaApollo → AlphaDiana → AlphaHebe walkthrough](docs/guides/integrations/hebe/trajectory-to-sft.md) ·
  [SFT validation record](docs/validation/2026-11-14-authorized-sft-export.md)

<a name="inside-an-apollo-run"></a>

## Inside an AlphaApollo run

### 1. Compose the run

- **Entry points.** Python callers use the versioned `execute_problem()` API
  for one public task and a fresh output directory. `alpha-workflow` accepts
  explicit inputs or prepared benchmark data. The task service launches the
  same workflow engine for persistent tasks and exposes task state, progress,
  approvals, and interruption to AlphaCore clients. [Python API](alphaapollo/execution.py) ·
  [Workbench](docs/guides/environments/alpha-workbench.md)
- **Topology and bindings.** `WorkflowConfig` defines roles, agent and verifier
  steps, and conditional routes. `RunConfig` binds the topology to models,
  environments, tools, inputs, budgets, and output storage. Hydra presets cover
  single-solver, tool-using, and ensemble runs. The graph validates branch
  targets and requires bounded cycles before execution. [Workflow reference](alphaapollo/workflows/README.md) ·
  [Presets](alphaapollo/configs/preset/)

### 2. Execute a role turn by turn

- **Native runtime.** `AlphaApolloAgentRuntime` batches the active slots,
  tracks each slot's message history and limits, and passes tool calls to the
  environment. It records generation requests, responses, and the resulting
  environment transitions. Native token and log-probability fields are
  retained when provided by the backend. [Runtime contract](docs/guides/reasoning/runtime-and-workflows.md#runtime-contract)
- **External runtimes.** Configured integrations such as Codex and Pi delegate
  the model loop to another agent. Profiles can use the agent's own tools or
  give it access to AlphaApollo tools through an explicit bridge. The integration
  records external-session evidence with its own provenance. [External runtimes](docs/guides/reasoning/runtime-and-workflows.md#external-agent-runtimes) ·
  [Tool bridge](docs/guides/reasoning/external-agent-tool-bridge.md)

#### Tool execution boundary

For calls routed through AlphaApollo, the configured tool grant determines what
the agent may call. AlphaApollo checks the grant and handles operator decisions in
the task service when a Workbench task requests approval. An allowed call
reaches its registered executor, and AlphaApollo returns the output or error to
the agent. [Tool grants and sessions](alphaapollo/tool_execution/) ·
[Workbench permissions](docs/guides/environments/mac-stop-permissions.md)

| Tool | Who grants access | Who implements the executor | Where the work happens |
| --- | --- | --- | --- |
| `bash` | AlphaApollo's configured workspace tool grant. | AlphaCore's `BashTool` dispatches the command to the sandbox backend bound to the task. | The shell command runs in that sandbox. [AlphaCore Bash executor](https://github.com/tmlr-group/AlphaCore/blob/main/src/alphacore/execution/tools/builtins/_shell/bash.py) |
| CGAL (`cgal_surface_remesh`) | AlphaApollo's configured math tool grant. | AlphaApollo's `CgalSurfaceRemeshTool` launches the configured Podman container and checks the output. | CGAL remeshes the surface inside the container. [CGAL executor](alphaapollo/domains/math/tools/cgal.py) |
| `control_arm` | AlphaApollo's configured robotics tool grant for the active episode. | AlphaApollo's `DirectPoseTool` validates the target pose and calls `episode.execute(RobotAction(...))`. | The selected simulator or robot service applies the action. With AlphaCore's remote backend, AlphaCore sends the `robot.execute` RPC. [Arm executor](alphaapollo/domains/robotics/tools/control_arm.py) · [AlphaCore remote backend](https://github.com/tmlr-group/AlphaCore/blob/main/src/alphacore/environments/robotics/remote.py) |

### 3. Verify, revise, and select

- **Verification inside the run.** Agent feedback can route a candidate to
  revision. A deterministic verifier can certify a claim when a trusted
  checker validates a witness bound to the exact candidate. Selection can
  return one candidate or use an ensemble policy such as majority vote. Math
  search recipes can also retain and evolve a population of candidates.
  [Verification contract](alphaapollo/reasoning/README.md#the-invariant-that-matters) ·
  [Math search recipes](examples/math/README.md#iterative-workflows)
- **Evaluation after the run.** In scored AIME runs, the agent sees the public
  problem and the grader joins the private reference only after execution. A
  verifier verdict, workflow completion, and benchmark score answer different
  questions. The scored-run report keeps them distinct. [Math information flow](docs/guides/reasoning/math-information-flow.md) ·
  [Scored AIME runs](alphaapollo/workflows/README.md#aime-2026-scored-runs)

### 4. Inspect and reuse the evidence

- **Results and trajectories.** A workflow result identifies the selected
  output, execution status, and trajectory. AlphaApollo records runtime events as
  the run proceeds and checkpoints completed workflow steps. The
  Workbench can inspect saved runs. Use workflow resume for a resumable
  workflow and task-service recovery for persistent Workbench tasks.
  [Replay a recorded run](examples/basic/replay/README.md) ·
  [Workbench recovery](docs/guides/environments/mac-recovery-resume.md)

## Domain systems

| Domain | What the agent works with | What you can inspect |
| --- | --- | --- |
| **Math** | Problem text, scientific computation tools, and evaluators for iterative construction and search. | Candidate constructions and their geometric scores, or answers and deterministic grades in scored AIME. [Math recipes](examples/math/README.md) |
| **Software** | A task workspace, approved file and command operations, and executable repair checks. | The repair artifact and the checks run against it. [Native repair example](examples/basic/standalone_domains/README.md) · [Software recipes](examples/software/README.md) |
| **Biology** | Public biological evidence, semantic gene and pathway tools, and optional STATE perturbation inference with a bound checkpoint. | Candidate rankings, response-analysis artifacts, and the STATE call ledger for configured PerturbHD runs. [Bio recipes](examples/bio/README.md) · [Tool catalog](docs/guides/bio/tool-catalog.md) |
| **Robotics** | Typed observations and actions in a bounded episode. Recipes can compose a reasoning agent with controller, planning, perception, and OpenPI policy components. | Episode outcomes, actions, and environment evidence. The LIBERO examples include direct-policy and agent-driven evaluation. [Robotics recipes](examples/robotics/README.md) |

### Experimental robotics prompt layers

Robotics Agent and supported public Workflow recipes can explicitly opt in to
[versioned L0–L5 prompt layers](docs/domains/robotics/layered-prompts.md): a generic
loop, a public robot card, original task requirements and budgets, descriptions
from actual tool schemas, named on-demand skills, and advisory execution feedback.
The default is off; missing facts stay `UNKNOWN`. L4 additionally requires the
explicit `read_robotics_skill` tool grant. All actions and reads share the original
episode budget, including across Workflow stages. RoboDojo's native evaluation
panel still accepts only Direct or single-Agent recipes, not Workflow graphs.
CPU checks cover integration and compatibility, not task-performance gains.

## Repository layout

```text
.
├── alphaapollo/          Python package and installed configuration
├── examples/
│   ├── basic/            Local inference, tools, standalone tasks, and replay
│   ├── math/             Solver, search, and benchmark workflows
│   ├── software/         Workspace tasks and executable repair
│   ├── bio/              Scientific tools, PerturbHD, and STATE workflows
│   ├── robotics/         Planning, policy, and simulator recipes
│   ├── integrations/     Optional provider compositions
│   └── training_export/  Authorized native-token capture and SFT handoff
├── config/               Checkout-side validation profiles
├── install/              Environment and robotics image setup
├── scripts/              Wheel, workbench, model, and domain validation
├── tests/                Unit, contract, and integration tests
├── artifacts/            Wheel manifests and registry settings
├── third_party/          Pinned upstream sources, adaptations, and notices
├── docs/                 Guides, validation records, migrations, and archive
├── .agents/              Shared development workflow bindings
├── .github/              CI and artifact publication
└── pyproject.toml        Build settings, dependencies, and extras
```

### Inside `alphaapollo/`

| Layer | Module | Responsibility |
| --- | --- | --- |
| Public interfaces | [`execution.py`](alphaapollo/execution.py) · [`native_runtime.py`](alphaapollo/native_runtime.py) | Versioned single-problem API and native execution interface for consumers such as AlphaHebe. |
| Task operations | [`task_service/`](alphaapollo/task_service/) | Persistent tasks, conversations, model bindings, progress, approvals, recovery, and artifact checks. |
| Workflow orchestration | [`workflows/`](alphaapollo/workflows/README.md) | Config validation, graph execution, resource lifecycle, data binding, memory policy, selection, scoring, and reporting. |
| Agent and verifier logic | [`reasoning/`](alphaapollo/reasoning/README.md) | Native and external agent loops, population search, verifier contracts, and witness checks. |
| Tool access | [`tool_execution/`](alphaapollo/tool_execution/) | Tool grants, task and workspace scope, and adaptation to AlphaCore's execution mechanisms. |
| Records | [`records/`](alphaapollo/records/) | Schemas and durable writes for trajectories, workflow results, environment records, and step checkpoints. |
| Domain implementations | [`domains/`](alphaapollo/domains/) | Math tools and answer checks, software repair contracts, biological operations, and robot planning and control. |
| Provider integration | [`integrations/`](alphaapollo/integrations/) | Optional AlphaDiana evaluation and AlphaHebe integrations, including the authorized SFT exporter. |
| Configuration | [`configs/`](alphaapollo/configs/) · [`prompts/`](alphaapollo/prompts/) | Installed Hydra groups and role templates. [`configs/workflow.yaml`](alphaapollo/configs/workflow.yaml) is the workflow composition root. |

Use the [implementation ownership map](docs/architecture/layout.md) to trace a
boundary into the source. Use the [4.0 migration guide](docs/migrations/canonical-only-4.0.md)
when updating an older import or command path.

## Install

Choose the [installation profile](INSTALL.md#choose-an-installation) for
Python, the CLI, live inference, a scored workload, or the browser. The base
runtime needs Python 3.10+ and AlphaCore. The offline CLI example uses the approved
AlphaCore, AlphaCore CLI, and AlphaApollo wheels. Follow the [clean environment recipe](INSTALL.md#create-a-clean-quickstart-environment)
to verify that wheel set and activate it.

## Quickstart

Run one public arithmetic task from the checkout with the offline CLI
environment active. AlphaApollo's scripted backend supplies the response, so you
can inspect workflow output without model credentials, a dataset download, or
a simulator.

```sh
run_dir="$(mktemp -d)/apollo"
alpha-workflow \
  --config examples/basic/local_inference/workflow.yaml \
  --set 'runtimes.solver.options.backend={type: fake, options: {text: "5"}}' \
  --workdir "$run_dir" &&
python -I examples/basic/local_inference/inspect_results.py "$run_dir" \
  --inputs examples/basic/local_inference/single.jsonl
```

The inspector should report one result, one trajectory, one exact text match,
and an empty `execution_issues` list. The result row should be `completed`
with final text `5`.

| File in the run directory | What it shows |
| --- | --- |
| `workflow_results.jsonl` | The result for `arithmetic-001` and its trajectory reference. |
| `trajectories.jsonl` | The generation request and response from the scripted backend. |
| `workflow-step-000001.json` | The completed solver step and its persisted output. |

The [full Quickstart](docs/guides/quickstart.md) covers troubleshooting and
the next runs with a real local model, a scored AIME task, or the browser
Workbench. The [example catalog](examples/README.md) links domain recipes and
their prerequisites.

## Develop and validate

Start with the [development policy](DEVELOPMENT.md), [development skills](SKILLS.md),
and [test map](tests/README.md). Use the [validation matrix](docs/development/validation.md)
for the affected interfaces and the [documentation index](docs/README.md) to
find current guides, measured acceptance records, and historical material.

## Citation

Cite [AlphaApollo: A System for Deep Agentic Reasoning](https://arxiv.org/abs/2510.06261v2)
when using AlphaApollo in research.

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
  url = {https://arxiv.org/abs/2510.06261v2}
}
```

[Apache 2.0 license](LICENSE) · [Notices](Notice.txt)
