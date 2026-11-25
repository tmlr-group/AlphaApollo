# Jev/KDA CPU integration — 2026-11-25

Base: `da26a543f4320cb48b177cf83107eda5628ed9d5` on
`feat/flashinfer-apollo-kda`. Delivery is to this feature branch, not main.
Class B: new selection/configuration and evidence contracts, plus fresh-session
follow-up context. No independent human review or research acceptance is claimed.

The dependency commit backports the 18-file change from
[#757](https://github.com/tmlr-group/AlphaApollo/pull/757), head
`671a7bdb9b807998472f6a7b1aa46645c4106146`, originally authored by X1angyuLu.
Its bridge/compiler and tests are reused without modification. The package-data
change is applied to this branch's pyproject; unrelated main changes are excluded.
The original `examples/jev/VALIDATION.md` remains historical evidence, not a new
claim about this candidate.

The adapter makes one pre-run decision between fresh and retained conversations,
then delegates to the existing KDA runner. Policy model/provider, system prompt,
sampling, skills, NCU configuration, timing protocol and round/turn allowances
remain operator-owned. Fresh follow-up prompts include the public task, previous
frozen source and evaluation feedback. Retained-session prompting is unchanged.
No skill contents/pins, scorer, memory guard or evaluation worker were modified.

## Candidate identity

The SHA256 of sorted `path + TAB + SHA256(file bytes) + LF` rows for the 23 changed
source/test/documentation files, excluding this validation record, is:

`a5510decff6f8d7679d209c771b0f4e0ec2a94873f53a9acf50575b1a1620b81`

Those files are the 18 dependency files above plus this directory's `jev.py`,
`run_one.py`, `test_jev.py`, `JEV.md` and `README.md`. Evidence was obtained from
GitHub-blob-verified source snapshots; these directories are not Git checkouts.
Only explicitly enumerated changed files are published. Downloaded test fixtures,
caches, wheel outputs and local deployment files are excluded.

## Environment and checks

Observed environment: macOS 26.3.2 ARM64, Python 3.13.18, Node.js 24.11.1,
pytest 9.2.0, PyYAML 6.0.3, Ruff 0.15.6, setuptools 84.2.1 and wheel 0.48.0.
Installed providers were AlphaCore 0.1.4 and AlphaDiana 0.2.3. Development-skill
pin remains `2df56710e42963e35b74329a8721ec66dbab0896`; no product dependency
pin was changed. This is a local compatibility witness, not certification of
every provider combination.

Commands below ran from the candidate root with `PYTHONPATH=.` and Node on PATH.
Example directories were run in separate pytest processes because some use
identical unqualified test module names.

```sh
python -m pytest -q tests/unit/workflows tests/unit/domains/software \
  tests/unit/reasoning/verification/math/test_ale_bench.py \
  tests/integration/workflows/test_math_preparation_boundary.py --tb=short
python -m pytest -q examples/software/flashinfer_bench/apollo_kda --tb=short
python -m pytest -q examples/software/flashinfer_bench/diana_pipeline \
  examples/software/flashinfer_bench/evaluation_queue --tb=short
python -m pytest -q examples/software/flashinfer_bench/direct_pipeline --tb=short
```

| Scope | Observed result |
| --- | --- |
| Workflow, Software and preparation boundaries | 102 passed |
| KDA, including 17 new Jev cases | 68 passed; 59 subtests passed |
| Diana pipeline and evaluation queue | 29 passed; 1 skipped |
| Direct pipeline | 13 passed |
| Jev cases against the installed Apollo wheel | 17 passed |

The skip is the existing native Pi test requiring `ALPHADIANA_PI_BIN` pointing
to Pi 1.5.0. It is not counted as a pass. The new CLI transport check uses a
real loopback HTTP server and was rerun with permission to bind localhost after
the default sandbox rejected the bind. No external model endpoint was contacted.
Missing files in the partial local snapshot were restored from the frozen remote
revision before rerunning tests; no tests were disabled to obtain a pass.

Ruff check and format-check passed for the 11 affected Python files. `node --check`
passed for all three decision assets. Changed-file whitespace checks passed.

The wheel was built with `setuptools.build_meta.build_wheel('../dist')` and
installed into an isolated target using `uv pip install --target ... --no-deps
--no-index ...`. Wheel SHA256:

`5570091555fa6432ec2ce7c4579b45c4f9c897ad7c5c3a9628a48d8ff5614f29`

All three packaged `.cjs` assets matched the candidate bytes and LICENSE was
present. From outside the source directory, the test process asserted that
`alphaapollo.__file__` came from the installed target, then ran `test_jev.py`
with `--import-mode=importlib`; its CLI subprocess inherited the installed package
path. The KDA adapter remains a repository example, not an installed entry point.

## What these results establish

The tests exercise the real Jev compiler, native admission, adapter, KDA loop and
CLI transport with synthetic decisions and scorer responses. They cover both
choices, fixed settings reaching the runtime factory, three-round source/feedback
inheritance, immutable task/config hashes, invalid official results, no retry or
fallback after failed selection, and cleanup after policy failure. Missing usage
remains null. An admitted but out-of-contract workflow is rejected rather than
silently projected onto the KDA loop.

Not run: live Jev selection, live Pi/model execution, GPU scoring/profiling,
Python 3.10, unrelated Robotics/Learning suites or server CI. No kernel speedup,
evolving quality improvement, or comparison with another experiment is claimed.
Those require a later isolated runtime experiment with frozen inputs and full
selection-plus-policy cost accounting; this implementation does not depend on
another developer's results.
