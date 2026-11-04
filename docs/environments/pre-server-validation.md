# Apollo preparation before Linux/NVIDIA validation

Core's [pre-server validation record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md)
is the current authority for the selected combination, remaining preparation,
review and delivery status. Current provisioning selects the approved
`626-training-cleanup.json` combination, which supersedes `626-pre-server.json`.
Use it only after its exact scope is approved; candidate status is not release
approval. The checks recorded below retain their original `626-pre-server` and
earlier artifact identities. They are historical evidence, not new runs against
the replacement combination. Do not infer current readiness from a historical
V3 or V5 phase count. The
[package procedure](package-combinations.md) keeps first-party wheels independent
from ordinary platform dependencies. M3 remains incomplete until the selected
native workloads actually run on the corresponding host.

## Robotics image handoff

The common manifest uses `packages`; Apollo's existing image builder reads a
validated `components` selection. Use the Core `export --format robotics`
operation in the [robotics guide](robotics-harness.md#sources-and-installation) with
an approved wheelhouse. It selects Core, Core CLI and Diana, preserves hashes
and source revisions, and emits absolute local paths. Regenerate it after
relocation. The container reader and image receipt checks remain unchanged.

The bounded installed consumer check used Core tooling `e1c4de35` and the approved
`626-package-boundary` artifacts. Apollo admitted exactly the three exported
providers, refused each tampered provider and an invalid revision, then admitted
the restored selection with identical identities. No Docker/Podman operation ran.
This replaces the previously failing direct-manifest handoff; it does not qualify
an official simulator image or its assets. The same checks also passed against
Core manifest revision `ea1eb300` (`626-pre-server`, candidate at execution);
its selected Core/CLI/Diana wheel bytes were unchanged. That separate result
does not convert candidate status into full-combination approval.

## Additional optional Mac checks

A fresh Python 3.13.18 environment on macOS 26.5.2 arm64 installed the approved
six wheels, RDKit **2025.9.6**, Regina **7.4.1**, and a separate Pi CLI **0.80.10**
installation with Node **24.22.1**. The Pi version is deliberately distinct from
Hebe/Diana's other Pi profiles. The existing accepted environments were untouched.

| Actual check | Result | Scope |
| --- | --- | --- |
| `tests/common/execution/tools/bio/test_chemistry.py` | 8 passed, zero skips | Actual RDKit public-molecule descriptors, fingerprints and bounded chemistry evidence |
| `tests/common/execution/tools/math/test_regina.py` plus `tests/examples/math/test_knot_simplification.py::test_real_regina_replays_the_published_monster_certificate` | 51 passed, zero skips | Adapter/lifecycle contracts including all five previously skipped actual Regina cases and the retained certificate |
| `tests/reasoning/runtime/test_external_pi_compaction.py` | 2 passed, zero skips | Actual Pi CLI compaction and failed-summary accounting against a constructed localhost provider; no model charge |

The runner preloaded all six Alpha packages from the selected environment under
`-I` before invoking pytest, then checked every imported Alpha module's origin.
It verified approved installed members before and after, and compared all **706**
Apollo package files with the frozen runtime source. The new result closes these
specific optional-profile gaps. The historical full-suite skips remain unchanged
in their original receipts; this was not another full CPU matrix.

The [portable evidence index](pre-server-validation.json) records exact versions,
source and manifest identities, commands and raw-record hashes without embedding
machine-specific paths. The initial relative-command/export-option harness
failures and restricted DNS attempt remain in the task evidence; the corrected
host provision and actual checks passed. No product fix or test relaxation was
needed for these three profiles.

## Select the first server profile

Prepare a single workload's pins, model/data/image identities, inputs, baseline,
limits and assertions before allocating expensive execution. On the destination,
record its OS/architecture, allocated GPU UUID and driver/CUDA stack, storage and
container permissions, and actual native dependency imports. Resolve and freeze
that selected ordinary-dependency profile there; the Mac inventory is not a
universal Linux lock.

The existing tiny SFT/GRPO engineering scripts, native training contracts,
robotics paired-stream rules and Bio Ready/preflight gates remain the starting
points linked by the canonical Core record. Do not count unavailable CUDA,
distributed, official scientific data or simulator runs as passed, and do not
expand this migration into unapproved future RFC capabilities. The earlier P10
zero-score tie remains no-quality-improvement evidence.
