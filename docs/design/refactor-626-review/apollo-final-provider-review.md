# Apollo provider facade review

This is a preserved detailed review snapshot. Its original findings, candidate ranges and
then-pending statements remain intact. The [consolidated review](final-skill-review.md)
and [current V3 evidence](README.md) record subsequent corrections and validation.
Raw evidence names refer to the retained task archive, not files bundled beside this document.

Review scope: `a7697092b32cbdef519597c76f1edda128c7b99e` through
`f0b696cb47b77bed1bf1e69c3481989e0cbeeecd`, using the pinned Core development
review checklist at `5a7bf834463a7199ec4219a0bcae116c4c1101a6`.
The reviewer read the changed provider facade hunks and traced consumers into the
approved Core 5017f632, Diana 2d41e330 and Hebe e727c2f1 packages. This is a
substantive code review, not human approval or simulator qualification.

## Validated blocker

**P1: robotics simulator images omit the newly mandatory provider packages.**
At the reviewed candidate, `alphaapollo/common/execution/robotics/containers.py`
lines 414–440 installs ordinary Python dependencies but not Core, Diana or Core
CLI. Its `plan()` mounts Apollo and `requirements/` only. The new robotics
`sources.py` immediately imports Core; preparation modules and formal protocol
facades require Diana; invoked legacy CLI modules forward to Core CLI.
`requirements/robotics/verify.py` therefore fails before simulator verification,
and prepared-data/workflow commands fail inside a freshly built image.

The bounded no-GPU reproduction copies the actual old and new `sources.py` plus
`versions.json`, then invokes each using `python -I -S`. The original source
returns zero; the migrated source fails with `ModuleNotFoundError: No module named
'alphacore'`. Evidence: `robotics-missing-providers/result.json`. This packaging
regression is independent of pending GPU/M3 qualification.

Root accepted this finding and authorized a scoped correction in the separate
`AlphaApollo-robotics-providers` worktree. The correction selects explicit local
Core/CLI/Diana wheels from the existing approved system manifest, verifies their
SHA256 and metadata before engine operations, installs them together while keeping
the existing NumPy pin, and binds version-2 receipts to a provider image label.
Legacy receipts remain historical evidence but cannot execute unprovisioned images.
The first affected test run passed 120 cases in 5.28 seconds; actual Linux image
verification and final candidate identity are recorded in the follow-up below.

## Reviewed paths and evidence

- Generation and execution: module aliases retain canonical class identity;
  lazy generation exports, local profile response admission, OpenPI callbacks,
  environment model content, workspace leases/snapshots/stores, runtime events,
  execution output, tools and sandbox presets were inspected. Apollo retains its
  policy/configuration defaults around neutral Core primitives. The OpenPI
  callback validators return the unchanged input, so the removed reassignment
  does not change validated payloads.
- Robotics: schemas/protocol/geometry/orientation/imaging/recording/remote aliases,
  source-root fallbacks and formal Diana catalogs were traced. Generic STATE
  model/receipt aliases preserve Apollo's explicit default arguments while public
  dataset mapping exports remain lazy Diana imports. Source-only rendering tests
  did not establish container provider installation, leading to the blocker above.
- Formal grading and preparation: canonical Diana aliases, integer and symbolic
  scorer routing, prepared core/I/O, math/search/research/Bio/robotics builders,
  resources and legacy `main()` forwards were inspected. Online voting/equivalence
  remains a separate Apollo inference policy. Existing canonical-code digest and
  tamper tests were read; canonical modules resolve their own packaged resources.
- Memory: six compatibility modules retain exported names and the existing wire
  metadata/scopes. Core does not import Apollo/Hebe/Diana to recover these helpers.
- Removed bundled Hebe: all 49 old Python module paths have corresponding canonical
  files. The changed artifact/control/search/method modules were compared, and the
  required prompt optimizer resolver was traced to its updated Apollo consumer.
  Canonical optimizer durable-state behavior is covered by the composition owner;
  training namespace/wildcard/import-order behavior is covered by the training
  owner. This report does not substitute for those independent slices.

`apollo-provider-aliases.json` inventories 100 scanner matches. The mechanical
probe in `apollo-provider-alias-probe.json` reports 95 exact-module/public-name
passes, three direct-import alias forms not recognized by that scanner, one
ordinary module (`containers.py`) falsely recognized through its CLI operation
argument, and one optional Torch prerequisite absent in the Apollo-only environment.
The three direct-import facades expose all original public names; the separate
Hebe CPU probe confirms the preference dataset facade is the canonical module and
retains its complete `__all__`. Name/identity probes do not establish semantic
parity by themselves; consumer code and relevant regression contracts were read.

No additional validated introduced defect was found in this provider slice.
The separate STATE copied-script deployment finding belongs to the composition
owner, and the training wildcard/import-order correction belongs to the training
owner. Those are not silently treated as covered by this review.

## Correction follow-up

Correction commit: `e0f174221cc6d31cf1ffc4daa04b34267e106358`. Only the five scoped container/test/installer/guide
paths changed; their committed Git blobs equal the final tested bytes (content
fingerprint `e74d75609874e67c54d0e22b2c983ea42314b94155b52a8afba71f6d71c9ccf5`).
The final focused matrix passed 120 cases on Python 3.13 and 119 cases on Python
3.10, with one pre-existing `tomllib`-only metadata-test skip. Ruff and diff checks
passed. The independent composition owner read the correction and ran 13 provider
rejection/receipt/staging/host-removal cases; no blocking finding was reported.

The actual Linux proof uses only cached Python/provider-test images and approved
local Core/CLI/Diana wheels. It executes the rendered provider installation layer,
checks the provider label, imports three real verifier modules and three real
backend modules, encodes a PNG, and runs six legacy CLI help entry points. The
final witness deliberately corrupts preinstalled same-version provider files,
then confirms forced reinstall restores all 988 non-RECORD wheel members exactly;
`pip check` passes. The runtime probe uses network none, a read-only filesystem,
no capabilities, no-new-privileges, 768 MiB RAM and two CPUs. It exercises no
simulator, GPU, paid API or benchmark assets.

Evidence:
- `robotics-provider-candidate.json` binds the commit to final source bytes.
- `robotics-provider-image-v3/result.json` records the final actual image and
  successful probe (5.919 seconds; wrapper 6.149 seconds).
- `.refactor/evidence/apollo-robotics-review/20261104T012331634578Z-actual-provider-image-v3-light/`
  retains the final runner record, command, source map and log.
- `.refactor/evidence/apollo-robotics-review/20261104T012025147540Z-final-providers-contracts-313/`
  and the corresponding `-310/` directory retain the final CPU checks.
- `apollo-robotics-provider-review.md` retains the independent correction review.

The initial raw `FROM sha256:<local image ID>` BuildKit attempt failed before
provider installation and remains retained separately. The successful witness
uses a cached named image verified against its immutable ID. The existing
production BASE_IMAGE raw-ID behavior predates this refactor and was reported to
root separately; this correction does not claim that all Docker/Podman simulator
build paths or M3 simulator/CUDA/asset qualification were exercised. The first
queued final witness was cancelled only after verifying it had no child; its
original queued record and additive cancellation reason remain preserved.
