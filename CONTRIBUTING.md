# Contributing to AlphaApollo

Thanks for your interest in AlphaApollo. Bug reports, documentation fixes,
new examples, and code changes are welcome.

## Before you start

- Search [existing issues](https://github.com/tmlr-group/AlphaApollo/issues)
  first. For a larger change, open an issue describing the problem and the
  proposed approach before writing code.
- Report security vulnerabilities privately as described in
  [SECURITY.md](SECURITY.md), not in a public issue.

## Development setup

Fork the repository, clone your fork, and install AlphaApollo from source with
its sibling packages (AlphaCore, and AlphaDiana or AlphaHebe where needed) as
described in [docs/INSTALL.md](docs/INSTALL.md). For most changes the light
development profile is enough:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install \
  "alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli" \
  "alphacore-gui @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/gui"
python -m pip install -e ".[dev-light]"
```

For the full CPU test environment (`.[dev,bio]`), see
[CPU development and tests](docs/INSTALL.md#cpu-development-and-tests).

## Checks

Run lint and formatting, then the tests that cover your change:

```bash
ruff check alphaapollo tests
ruff format --check alphaapollo tests
python -m pytest -q -ra tests/unit/path/to/test_file.py
git diff --check
```

[`tests/README.md`](tests/README.md) describes the test layout. Tests that need
optional dependencies, model endpoints, GPUs, containers, or simulators are
skipped when those are unavailable; mention in your pull request which of these
you could not run. Optionally install the hooks in `.pre-commit-config.yaml`
with `pre-commit install`.

## Pull requests

- Branch from `main` and keep each pull request focused on one change.
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit
  messages and PR titles, for example `fix(workflows): ...` or `docs(readme): ...`.
- Describe what changed and why, how you tested it, and any user-visible
  behavior or configuration change.
- Add or update tests for behavior changes, and update the relevant README or
  guide when you change commands, configuration, or outputs.
- Do not commit credentials, private data, model checkpoints, or large
  generated artifacts.

See the [development guide](docs/DEVELOPMENT.md) for code layout and
conventions.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
