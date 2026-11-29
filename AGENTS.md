# AlphaApollo

## Responsibilities and entry points

- **AlphaCore:** reusable generation, execution, environment/simulator, memory,
  storage and identity/access mechanisms; CLI/GUI/TUI and inference serving.
- **AlphaApollo:** agent task solving, reasoning/search/online checks, domain
  tools/prompts/workflows, task grants/approvals, execution records and recovery.
- **AlphaDiana:** dataset preparation/splits, benchmark protocols, baseline/harness
  integrations, evaluation scheduling/scoring/validity, evidence and reports.
- **AlphaHebe:** artifact/model optimization, training algorithms and sampling,
  budgeted candidate search/selection/promotion, lineage and durable history.

- Start task solving in Apollo, benchmark evaluation in Diana, and agent
  improvement in Hebe. Hebe may call Diana for evaluation; Diana may invoke Apollo
  as an evaluated subject. Core interfaces delegate to the application owner;
  downstream providers are optional for the selected method.
- Integrate baseline agents (Pi, OpenCode, DeepSeek Harness and domain agents) in
  Diana: registration, configuration, runtime adapters, invocation and evidence.
  Reuse upstream runtimes and Core mechanisms; Diana evaluates Apollo through its
  documented public execution APIs.
- Applications own configuration, prompts, runtime skills, policy, grants, memory
  contents/retention and operational records. Core's foundation stays independent
  of application providers. Diana's dataset SDK is usable without evaluation.

## Repository map

- `alphaapollo/`: the Python package. `execution.py` is the public single-problem
  API; `workflows/`, `reasoning/`, `tool_execution/`, `records/`, `task_service/`,
  `domains/`, `integrations/`, `configs/` and `prompts/` hold the implementation.
  Use the [implementation map](docs/architecture/layout.md) to locate source.
- `examples/`: runnable recipes by domain. `tests/`: unit, contract and
  integration tests ([test map](tests/README.md)). `docs/`: guides and
  architecture. `third_party/`: pinned upstream submodules.

## Local rules

- Keep public APIs, serialized schemas, configuration defaults and CLI behavior
  stable unless the change is an explicit, documented migration.
- Keep Apollo's online verification separate from formal benchmark scoring, and
  search feedback separate from independent promotion evidence.
- Keep dependency bounds and `third_party/` pins unchanged unless the task
  requires changing them; loading development guidance never requires a runtime
  upgrade.
- For RoboDojo, follow the [robotics guide](docs/domains/robotics/README.md).
  Keep simulator caches and outputs in your own directories, and do not stop
  processes you did not start.

## Development workflow

- Follow [CONTRIBUTING.md](CONTRIBUTING.md) and the
  [development guide](docs/DEVELOPMENT.md). Changes reach `main` through pull
  requests; say whether a change is ordinary or contract-affecting and why.
- Select one workflow through [SKILLS.md](docs/SKILLS.md) from the local
  `.agents/skills/` bundle. These development skills are separate from the
  product runtime skills under `alphaapollo/`.
- Preserve unrelated changes and isolate concurrent agents in separate working
  directories. Local work does not imply pushing; creating or updating a pull
  request does not imply merging, branch deletion, deployment or paid
  experiments.

## Validation

- Use the [installation guide](docs/INSTALL.md) to set up an environment from
  source and the [test map](tests/README.md) to select checks by impact.
- Fast checks: `ruff check alphaapollo tests`, `ruff format --check alphaapollo tests`,
  the affected `pytest` files, and `git diff --check`. Prose needs formatting,
  link and accuracy checks. Runtime changes need affected tests and, where
  relevant, consumer, installation and real-provider checks. Missing coverage is
  not a pass.
- Record the commands actually run, their results and any checks not run in the
  pull request description.
