# Installation and validation evidence (#545)

This is a manual validation record for the narrowed scope of
[#545](https://github.com/tmlr-group/AlphaApollo/issues/545), based on
[#583](https://github.com/tmlr-group/AlphaApollo/pull/583).
It covers installation boundaries, documented test commands, and executable CI
configuration. It does not certify GPU training or simulator integration.

- Date: 2026-09-30.
- PR base: `0b1146ce47923305c608728dba7286581ff31301`.
- Implementation: `cb51297bf9bb340cc3fe122457b2a07454d0b288`.
- The Linux validation checkout matched its Git tree
  `4ca1861db3163694c05f3d53b3f9f0c94e5d5734` exactly.
- GitHub `Architecture foundation` workflow: observed `disabled_manually`.
  The results below are manual checks, not a GitHub Actions run.

## Installation and checks

Fresh base installations (`python -m pip install -e .`) on Python 3.10.21 and
3.13.15 passed `pip check` and isolated imports of the package, Workflow config,
and Robotics interfaces. Torch, MuJoCo, robosuite, OpenPI client, and the
simulation harness were absent from these base environments.

The CPU environments installed `.[dev,bio]` and the editable harness from the
pinned `third_party/vla-evaluation-harness` checkout (`5cf77e86884d3efa2a398c55343338dd6701c748`).
The regression command was:

```bash
python -m pytest -q -ra --ignore=tests/learning tests
```

| Platform | Python | Result |
| --- | --- | --- |
| macOS 27.0.1, arm64 | 3.10.21 | 5283 passed, 247 skipped |
| macOS 27.0.1, arm64 | 3.13.15 | 5287 passed, 243 skipped |
| Ubuntu 22.04, x86_64 | 3.10.21 | 5285 passed, 245 skipped |

Node.js 24 was available for the final runs. The macOS 3.10 environment used
SciPy 1.14.1: both 1.15.2 and 1.15.3 wheels failed to load a native library on
this OS. No repository dependency bound was changed for that local workaround.
The Linux 3.10 environment resolved SciPy 1.15.3 without that loader failure.

Learning uses a separate Python 3.12.14 environment, the unchanged official verl
`1876b06d0a3e4e71e06230be10af14492ca8a75b`, and its nested recipe gitlink
`e7f889574b8301cc0f0fc1d57c6d67f31ffeb689`. The installation and selection are
specified in `torch-contract` in [the workflow](../../.github/workflows/ci.yml).
The job covers `tests/learning` and four Generation bridge modules. Its fresh
registry import is deliberate: a failed optional engine import can leave
Megatron submodules cached and make a later registry test pass by import order.

On Ubuntu 22.04 / Python 3.12.14, dependency installation and `pip check`
passed. With all GPUs hidden, Torch reported `2.14.0+cpu` and no available CUDA
device. Fresh-process imports of the pretraining registry (all five entries)
and real verl `DataProto` passed. The complete contract selection passed:
**240 passed, 1 skipped**.

Resolved versions included Transformers 5.10.4, tensordict 0.10.0, Ray 2.58.0,
NumPy 2.5.3, FastAPI 0.142.2, cachetools 7.2.0, Megatron Core 0.18.0, and
Triton 3.8.0. The additional import dependencies are pinned in the CI job.

The macOS Learning run reached **240 passed, 1 skipped**, but its standalone
Megatron import required Linux-only Triton. That result is supplementary and is
not a substitute for the clean Linux import check. The skipped converter test
requires the optional Megatron Bridge package.

Additional checks passed in the local checkout:

- Ruff lint and format checks on `alphaapollo`, `requirements`, `tests`, and the
  changed Math evaluation entry point.
- `python -m alphaapollo._schema_export` (no schema changes).
- `python -m compileall -q alphaapollo requirements tests`.
- `git diff --check` and workflow YAML parsing.
- Wheel build, installation into a fresh Python 3.10 environment, `pip check`,
  and isolated verification of every packaged schema set and all three Learning
  configuration resources checked by the wheel job.

## Reproduced problems and scope

The checks exposed a Python 3.11-only `datetime.UTC` import in the Math entry
point, cross-platform floating-point equality in the Steiner replay test,
non-relocatable copied interpreters in two virtual-environment fixtures, and
assumptions about process startup time and socket shutdown errors in two cleanup
tests. The patch preserves production behavior except for the Python 3.10 import
compatibility correction; cleanup assertions remain in place.

The CI definition also used a stale verl pin and a Python 3.10 Learning job.
It now uses Python 3.12 and the current gitlink, initializes the nested SPIN
recipe, installs the actual contract-test dependencies, and selects the whole
Learning test directory separately from the general CPU suite.

## Coverage limits

- Skipped CPU tests remain visible through `-ra`: optional optimizer/memory and
  scientific packages, external benchmark assets, live model services, Podman,
  native simulators, and platform-specific behavior require separate evidence.
- The native Robotics install job, live RoboCasa containers, OpenPI model
  serving, and GPU/distributed training were not run for this documentation and
  CPU-validation change. Their runtime requirements remain in their domain guides.
- The dedicated real OpenPI client/source steps were not executed here; the
  general CPU environments intentionally did not install that client.
- A GitHub Actions run is still required to claim that the entire workflow is
  green. This record distinguishes manually executed checks from that claim.
