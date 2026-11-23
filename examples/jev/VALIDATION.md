# Local implementation evidence

## Pre-merge regression checks, November 23, 2026

The following scopes passed together with the Core CLI sources on the Python
path, using the dependency revisions listed below.

```sh
python -m pytest -q tests/unit/workflows \
  tests/unit/reasoning/verification/math/test_ale_bench.py \
  tests/unit/domains/software/test_flashinfer.py \
  tests/integration/workflows/test_math_preparation_boundary.py
```

The two invocations covered 98 unit tests and 4 integration tests. The new
cases cover frozen resource paths, a self-only Hydra defaults list, integer
precision and the scope of the decision HTTP credential. All 64 ALE design
variants also passed offline admission. The loopback HTTP CLI, wheel contents,
Ruff and Node syntax checks passed.

## November 23, 2026 — Pi continuation and prepared task binding

The branch incorporates main at `e3b8f96864c3aabe1d9f2438570939e76f401b58`.
Manual checks used macOS, Python 3.12.14, Node 25.8.0, AlphaCore source
`0dcc93b9d5f7fa95fa96ca2666bce809c9a30d7c` and Diana source
`636591d9d9cc6f39384debd86eb7bdfb63c9c0ea`.

```sh
python -m pytest -q tests/unit/workflows/test_decisions.py \
  tests/unit/workflows/test_decision_pi.py \
  tests/unit/workflows/test_decision_task_binding.py \
  tests/unit/reasoning/verification/math/test_ale_bench.py
```

- All 83 tests passed. The tests exercise the shipped Pi and Codex recipes,
  rejected continuation settings, prepared row selection and mismatches, data
  visibility, replay binding and the exported YAML checksum.
- A separate local sweep built the 64 proposed ALE configurations from the
  role, session and tool choices. Each passed the Jev compiler and native
  admission and matched its independently constructed native configuration,
  allowing for the per-selection output directory.
- The loopback HTTP CLI check received five decisions and completed a local
  fake-policy run. Ruff checks and Node syntax checks passed. A wheel build
  preserved the three Jev assets and the seven robotics assets from the
  package-data merge, checked byte for byte.

These checks cover configuration selection and task binding. Formal model
inference, benchmark judging and the full repository CPU suite were outside
this targeted run.

## Original implementation

Initial implementation base: a55718981dc2e0ce01bed025815aba4d67081082.
November 16 PR base: 8cb58c5ac6717be0f47034a1cc1e797606c6154a.
Branch: codex/jev-workflow-decisions. Related experiment: issue #624.
This adds an opt-in execution entry point and resource selection contract
(class B for eventual integration). Existing Workflow schemas and entry points
retain their behavior. Human integration review has not been performed.

Python 3.12, Node.js, and AlphaCore 0.1.1 source at
add253a4df9c8ed522d8c381defa16c02ede6680 were used. The compatible AlphaCore
release was unavailable on PyPI, so the source snapshot supplied the dependency.
No Core source or dependency requirements were changed.

Executed checks:

- Targeted pytest: 9 passed. Tests cover real bridge calls, native parser,
  composition/local validation, fake-backend Workflow execution, actual branch
  step order, per-task input identity, timeouts, invalid response identity,
  native validation failures, immutable evidence directories, host resource
  operations and admission of all 252 example leaves.
- CLI HTTP smoke: a temporary localhost System One fixture received five real
  HTTP requests. The CLI generated and validated the YAML and completed native
  policy execution with the fake backend.
- Ruff check and Ruff format check passed for the new Python code and tests.
- Wheel built successfully with --no-deps --no-build-isolation. All three
  JavaScript assets matched their source bytes inside the wheel.
- git diff --check passed.

The policy and decision outputs in these checks are synthetic. Live Kev inference,
model selection quality, production tools and GPU behavior have not been measured
by this implementation test. The full repository CPU suite was not run; this
change is isolated to the new opt-in entry point, packaged assets and example.
The copied compiler is the prototype's validated implementation, now shipped
with Apollo; the native admission step remains mandatory before execution.


Revalidation for PR publication on November 16, 2026:

```sh
python -m pytest -q tests/unit/workflows/test_decisions.py
ruff check alphaapollo/workflows/decisions.py tests/unit/workflows/test_decisions.py
ruff format --check alphaapollo/workflows/decisions.py tests/unit/workflows/test_decisions.py
python -m pip wheel --no-deps --no-build-isolation . -w <temporary-wheel-directory>
node --check alphaapollo/workflows/decision_assets/bridge.cjs
node --check alphaapollo/workflows/decision_assets/driver.cjs
node --check alphaapollo/workflows/decision_assets/graph-core.cjs
git diff origin/main --check
```

All checks above passed after rebasing. The targeted suite reported 9 passed.
The source checkout and the stated Core snapshot were supplied on PYTHONPATH.
The built wheel was opened and its three JavaScript assets compared byte for
byte with the candidate sources.
