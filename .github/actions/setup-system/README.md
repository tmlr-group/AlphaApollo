# Verified system artifacts in Apollo CI

All existing CI jobs fetch the same approved Core, CLI, GUI, Diana and Hebe
artifacts through `scripts/fetch_artifacts.py`. The checked-in
`artifacts/ci-combination.json` binds source revisions and wheel hashes;
`artifacts/ci-registry.json` binds that manifest and the canonical validator to the
registry locations. The action does not clone private provider repositories or
resolve Alpha packages from a public index.

The checked-in CI requires an approved offline bundle. Supply its absolute path
using the `artifact_bundle` workflow-dispatch input or repository variable
`ALPHAAPOLLO_ARTIFACT_BUNDLE`. The input takes precedence when nonempty and enters
the shell through the action's quoted `bundle` input. CI needs only `contents:
read`; it does not authenticate to GHCR or fall back to registry retrieval.

The directory must already exist on **each actual runner**, containing matching
`manifest.json`, `package_combination.py`, and all five selected provider wheels
under `wheels/`. A path value does not upload, download, or mount the bundle.
GitHub-hosted Ubuntu runners cannot read a Mac or server path merely because that
path is configured. The current workflow supplies no staging mechanism: without
separately approved per-job provisioning its preparation step fails explicitly.
No job/test is skipped or reported as passed to hide that missing input.

The action rejects empty, relative and nonexistent directory paths before calling
the fetcher. The fetcher then verifies the committed manifest, canonical validator,
wheel hashes, metadata and RECORD; invalid or incomplete bundles fail before pip.
Offline consumption needs Python 3.10 or newer and no Docker, token or private
source checkout. Ordinary third-party Python/npm setup elsewhere in CI is
unchanged and is not claimed to be offline.

Only the explicit Apollo source candidate is omitted from the generated Alpha
constraints. The five selected providers are installed from their verified wheel
paths. `PIP_CONSTRAINT` is written to `GITHUB_ENV` so later pip commands, including
Apollo extras and optional native dependencies, retain those exact provider
references. An unselected Alpha name receives a local failure sentinel rather
than a public-index fallback. Keep the fetch output for its manifest, constraints
and `receipt.json`; those files identify the artifacts actually selected.

The CPU, OpenPI, robotics, learning and wheel-resource checks remain enabled.
This setup does not change native framework pins or claim GPU/simulator
acceptance. See [the installation guide](../../../docs/INSTALL.md) and
[package combinations](../../../docs/guides/environments/package-combinations.md) for
local installed and explicit source-candidate profiles.

The action selects the `quality-20261112-apollo-ci` offline profile through
`artifacts/ci-combination.json` and `artifacts/ci-registry.json`. Its Core, CLI
and Diana wheels support the current Bio, Software and OpenPI contracts. Stage
the matching bundle for CI. The existing `artifacts/combination.json` and
`artifacts/registry.json` continue to identify the historical publication inputs.
