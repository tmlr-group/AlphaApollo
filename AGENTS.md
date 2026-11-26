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

## Local rules

- Use the [implementation map](docs/architecture/layout.md) to locate source.
  Preserve historical evidence identities. Change public APIs, serialized schemas,
  configuration defaults or CLI behavior only within an authorized, reviewed migration.
- Keep Apollo's online verification separate from formal benchmark scoring, and
  search feedback separate from independent promotion evidence.
- Preserve reviewed dependency and `third_party/` pins unless the task requires
  changing them; loading development guidance does not authorize runtime upgrades.
- For RoboDojo, follow the [simulator guide](docs/domains/robotics/robodojo-sim-env.md):
  use `rd-sim` on hosts whose `rd-setup` verdict is `usable`; record launch mode and
  never pool incompatible launches. Keep release roots read-only and put caches
  and outputs in your own `RD_CACHE`/`RD_OUT`. Use idle GPUs and never stop another
  user's process.

## Development workflow

- Read and follow the adopted [development policy](docs/DEVELOPMENT.md). Classify
  the entire pending diff from target main to candidate: class A needs applicable
  verification; class B needs one independent human reviewer before integration.
- Select one workflow through [SKILLS.md](docs/SKILLS.md), loading the exact Core
  bundle in [core-skills.json](.agents/core-skills.json). Keep product runtime
  skills and runtime dependency pins unchanged when loading development guidance.
- Stay within existing task authorization, preserve unrelated changes, and isolate
  concurrent agents in separate working directories. Local work does not authorize
  remote writes; creating or updating a PR does not authorize merging, branch
  deletion, deployment or paid experiments.

## Validation and delivery

- Use the [installation guide](docs/INSTALL.md) and the
  [validation matrix](docs/development/validation.md) to select environments and
  checks by impact. Pure prose needs formatting, link and accuracy checks.
  Governance changes also need workflow scenarios. Runtime changes need affected
  tests, static checks, consumer and installed package checks, and real provider
  profiles as applicable. Missing coverage is not a pass.
- Regenerate affected component JSON Schemas in their owning repository and include
  resulting artifacts in the verified candidate.
- Record the candidate, environment, actual commands, results and uncovered paths.
  Reuse evidence only for matching code and an appropriate environment under the
  development policy; recheck affected paths when the candidate changes.
- Honor server checks and required review; never bypass protection or force-push
  main. After authorized main integration, verify the actual integrated SHA using
  [post-merge checks](.agents/skills/_shared/post-merge-checks.md). PR-only delivery
  stops at the verified PR state.
