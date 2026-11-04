# Verified system artifacts in Apollo CI

All existing CI jobs fetch the same approved Core, CLI, GUI, Diana and Hebe
artifacts through `scripts/fetch_artifacts.py`. The checked-in
`artifacts/combination.json` binds source revisions and wheel hashes;
`artifacts/registry.json` binds that manifest and the canonical validator to the
registry locations. The action does not clone private provider repositories or
resolve Alpha packages from a public index.

The workflow grants `contents: read` and `packages: read` and passes its built-in
`github.token` to the action. The selected GHCR packages must grant this repository
Actions access. That access is an external package setting: a workflow permission
alone does not establish it. Public artifacts may be fetched without a token;
private package availability and successful hosted CI must be observed separately.
No repository or package visibility changes are made by this action.

Registry login uses a temporary `DOCKER_CONFIG`, password input on stdin, and
cleanup on success or failure. No credentials are stored in the fetched output.
The optional `bundle` input uses a verified offline bundle and skips registry
login entirely. Online fetching requires the local Docker client/runtime;
offline consumption requires Python 3.10 or newer and no Docker.

Only the explicit Apollo source candidate is omitted from the generated Alpha
constraints. The five selected providers are installed from their verified wheel
paths. `PIP_CONSTRAINT` is written to `GITHUB_ENV` so later pip commands, including
Apollo extras and optional native dependencies, retain those exact provider
references. An unselected Alpha name receives a local failure sentinel rather
than a public-index fallback. Keep the fetch output for its manifest, constraints
and `receipt.json`; those files identify the artifacts actually selected.

The CPU, OpenPI, robotics, learning and wheel-resource checks remain enabled.
This setup does not change native framework pins or claim GPU/simulator
acceptance. See [the installation guide](../../../INSTALL.md) and
[package combinations](../../../docs/environments/package-combinations.md) for
local installed and explicit source-candidate profiles.
