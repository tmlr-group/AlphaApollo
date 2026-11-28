# Development guide

This guide describes how changes to AlphaApollo are prepared, validated and
reviewed. Start with [CONTRIBUTING.md](../CONTRIBUTING.md) for the short version;
this page adds the detail behind it.

## Workflow

1. `main` is the integration branch. Fork
   [tmlr-group/AlphaApollo](https://github.com/tmlr-group/AlphaApollo), create a
   short-lived topic branch, and open a pull request against `main`.
2. Keep each pull request focused and independently revertible. Split large
   features or research work into small steps that each leave `main` working;
   keep unfinished capabilities disabled by default or behind a separate entry
   point.
3. Search existing issues and pull requests before starting, and link related
   work. A small, well-defined fix does not need an issue first.
4. If you use coding agents, run each concurrent agent in its own checkout or
   worktree. You remain responsible for the change and its authorship.

## Set up a development environment

Use Python 3.10 or newer and a fresh virtual environment. AlphaApollo depends
on AlphaCore and, for some extras, AlphaDiana and AlphaHebe; install them from
source first, then install this checkout in editable mode.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git"
python -m pip install "alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli"
python -m pip install "alphacore-gui @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/gui"
python -m pip install -e ".[dev-light]"
```

`dev-light` covers fast local development: the CLI, the workbench, `pytest`,
`ruff` and `build`. The complete CPU suite uses `.[dev,bio]`, which also needs
AlphaDiana (with its `bio`, `data` and `robotics` extras) and AlphaHebe from
[tmlr-group/AlphaDiana](https://github.com/tmlr-group/AlphaDiana) and
[tmlr-group/AlphaHebe](https://github.com/tmlr-group/AlphaHebe). See
[INSTALL.md](INSTALL.md) for every installation profile and its prerequisites.

## Change categories

Most changes are **ordinary**: documentation, local fixes, internal
refactoring, new independent examples or tools, and additional tests. They need
the applicable checks below and a normal review.

A change is **contract-affecting** when it changes any of the following, or when
its effect on them cannot be determined:

| Area | Examples |
| --- | --- |
| Public interfaces and shared protocols | Public Python APIs, CLI semantics, configuration defaults, event and record schemas, consumer compatibility |
| Shared execution and resource lifecycle | Runtime and workflow scheduling, concurrency, process and container cleanup, tool execution and isolation |
| Research correctness | Scorers, validity rules, reference answers, data splits and leakage boundaries, candidate selection, benchmark thresholds |
| Budgets and recovery | Token, tool and time budgets, termination, retries, checkpoints, resume, persistent-memory semantics |
| Reproducibility identities | Artifact digests, lineage, replay identities, model or task-asset identity checks |
| Dependencies and installation | Sibling-package version bounds, critical runtime dependencies, base images, packaging configuration |
| Access and sandboxing | Credential handling, execution permissions, sandbox boundaries, remote-write capabilities |
| Development rules | `AGENTS.md`, development skills, CI gates, test selection, removed or weakened tests |

Say in the pull request description which areas a contract-affecting change
touches and why, and expect a maintainer to review that part closely. Touching a
directory, fixing a typo or a mechanical rename stays ordinary when the
protected behavior is demonstrably unchanged. Do not split a contract change
into apparently ordinary commits.

## Select validation by impact

| Change | Expected checks |
| --- | --- |
| Prose and comments | The diff, links and references, and the accuracy of any code example. |
| Development guidance and skills | Formatting, references, consistency with this guide, and a representative workflow scenario. |
| Local code, tests, independent examples | `ruff`, the affected module tests, and relevant entry-point or configuration parsing. A bug fix includes a regression test when practical. |
| Contract-affecting code | The checks above plus affected consumer, failure and cleanup, and compatibility tests; the full CPU suite when the impact is broad. |
| Dependencies, packaging, native tools, GPU or simulator interfaces | A clean installation check and a representative real run of the affected path. Mocks alone do not establish a real integration. |
| Effectiveness claims and benchmarks | Fixed revisions, data, configuration, seeds and budgets; see [evaluation-protocol.md](../.agents/skills/_shared/evaluation-protocol.md). |

Common commands from the repository root:

```bash
ruff check alphaapollo tests
ruff format --check alphaapollo tests
python -m pytest -q tests/unit/path/to/affected_test.py
python -m pytest -q -ra --ignore=tests/contracts/hebe_compatibility tests  # full CPU suite, needs .[dev,bio]
git diff --check
```

Use `-ra` to list skipped tests. A passing CPU suite does not certify real
simulators, live models, GPU training or container paths; report those as not
run when they apply. The [test map](../tests/README.md) describes the test
layout.

Keep engineering readiness separate from research effectiveness. Report null or
failed experiments honestly, and never change scoring, filter failed samples or
relax thresholds to obtain a pass.

## Describe the evidence in the pull request

Include one short record in the pull request description:

```text
Change:      What behavior changed and its impact
Category:    Ordinary or contract-affecting, with the reason
Checks:      Environment, commands actually run, and results
Limitations: Checks not run and why
```

Bind results to the code you tested. After a rebase that changes affected code,
rerun the affected checks rather than reusing old results. Do not include
credentials, private data or local absolute paths.

If a test already fails on `main`, reproduce it on `main` in the same
environment and mention it in the pull request instead of disabling it.

## Cross-repository changes

AlphaApollo consumes AlphaCore, AlphaDiana and AlphaHebe through declared
version bounds in `pyproject.toml`.

1. Add the new capability to the provider repository first while preserving
   contracts still in use.
2. Update AlphaApollo's calls and version bounds in a separate pull request and
   run the affected consumer checks against the provider revision you used.
3. State the exact provider revisions you tested in the pull request.
4. Remove old interfaces only after every supported consumer has migrated.

For long-running experiments, fix the code revisions, model and service
identities, data and split, configuration, seeds, budget and evaluation version
before starting, and do not update the checkout while the run is in progress.
Store large raw artifacts outside Git; keep manifests and summaries in the
repository when they are useful.

## Agent guidance and development skills

```text
AGENTS.md                      Short repository rules loaded by coding agents
CLAUDE.md                      Points to AGENTS.md
docs/SKILLS.md                 When to use each development skill
docs/DEVELOPMENT.md            This guide
.agents/skills/{0..7}-*/       Development workflows selected by task
.agents/skills/_shared/        Shared references loaded as needed
```

Development skills are optional aids for coding agents; they never replace the
review and validation described here. They are separate from AlphaApollo's
product runtime skills under `alphaapollo/`, and loading them does not require
initializing submodules or upgrading runtime dependencies.
