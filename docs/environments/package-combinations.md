# Installing an approved package combination

Apollo uses independent Core, Diana and Hebe wheels. Optional extras select
capabilities; installing Apollo's base inference API does not require the
Diana/Hebe providers or the Core CLI/GUI applications. Six distributions are
maintained in four repositories, with one reviewed first-party combination
manifest in Core.

The checked-in `artifacts/combination.json` and `artifacts/registry.json` bind
one approved combination and the canonical Core validator. The shared
`scripts/fetch_artifacts.py` retrieves inert OCI payloads from GHCR or reads an
offline bundle, then verifies manifest, validator, wheel hashes, metadata and
RECORD before publishing a new output directory. It installs nothing and never
runs a container image. No private source checkout is required to fetch artifacts.

Use Python 3.10+. Registry retrieval also requires Docker. For private GHCR
packages, authenticate with an account or workflow token granted package read
access; public packages can omit authentication. Private repository visibility
does not itself grant another repository's Actions token access to its package.
The shared fetcher's registry mode is an explicit alternative, not the current
CI policy. The [CI action](../../.github/actions/setup-system/README.md) requires
an approved pre-provisioned offline bundle and does not use a registry token or
fall back to registry retrieval. Missing runner-local inputs fail preparation.
No package visibility change is implied by these instructions.

For offline use, obtain the approved directory containing `manifest.json`,
`package_combination.py` and `wheels/`, and add `--bundle /absolute/path/to/bundle`
to the fetch commands below. Offline fetching needs no Docker or registry login.
A previous fetch output can also be used as a bundle for the packages it contains.
The committed manifest must match exactly; do not substitute latest wheels or
manually remove constraints. Consult the
[compatibility register](https://github.com/tmlr-group/AlphaCore/blob/main/docs/development/compatibility.md)
and [pre-server record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md)
for measured scope and platform prerequisites. Downloading artifacts is not a
new platform acceptance result.

## Installed Apollo profiles

Start with a fresh virtual environment. The example installs the base Apollo
wheel and its ordinary dependencies while reading only the two selected
first-party artifacts:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
mkdir -p .alpha-artifacts
python scripts/fetch_artifacts.py \
  --manifest artifacts/combination.json --registry artifacts/registry.json \
  --packages alphacore,alphaapollo --output .alpha-artifacts/base
export PIP_CONSTRAINT="$PWD/.alpha-artifacts/base/constraints.txt"
python -m pip install -c "$PIP_CONSTRAINT" alphaapollo
python -m pip check
```

Choose a new output directory when selecting another profile. The fetcher
refuses to overwrite existing output. Use the following exact closures with `--packages`
and the corresponding pip requirement:

| Capability | Selected first-party packages | Pip requirement |
| --- | --- | --- |
| Base Python inference | `alphacore,alphaapollo` | `alphaapollo` |
| HTTP generation | `alphacore,alphaapollo` | `alphaapollo[api]` |
| Command application | `alphacore,alphacore-cli,alphaapollo` | `alphaapollo[api,cli]` |
| Browser workbench | `alphacore,alphacore-gui,alphaapollo` | `alphaapollo[web]` |
| Formal evaluation/data | `alphacore,alphaapollo,alphadiana` | `alphaapollo[evaluation]` |
| Improvement API | `alphacore,alphaapollo,alphahebe` | `alphaapollo[optimization]` |

The improvement extra selects the provider API, not every optimizer or evaluation
runtime. TextGrad, GEPA, native training, scientific data and model assets retain
their own optional dependency profiles and validation requirements.

All six names remain constrained even for a subset. An unselected provider points
at an absent local sentinel, so a newly required Alpha dependency fails locally
rather than being fetched from an index. Add the provider explicitly if the
chosen extra needs it. Ordinary third-party packages may be resolved from your
configured index; the manifest does not claim those resolutions are a platform
lock. Record them with `python -m pip list --format=json` and use an existing
validated platform lock when reproducing a particular experiment.

## Explicit source development

An editable Apollo checkout is a deliberate exception to the approved Apollo
wheel. It is a new candidate to test, not the already validated six-wheel
combination. Keep every other first-party provider constrained to the selected
approved artifacts.

From the Apollo repository root, in a fresh environment, create new provider
constraints. Select only `alphacore` for base source work, or the five providers
shown below for the full CPU development profile:

```bash
mkdir -p .alpha-artifacts
python scripts/fetch_artifacts.py \
  --manifest artifacts/combination.json --registry artifacts/registry.json \
  --packages alphacore,alphacore-cli,alphacore-gui,alphadiana,alphahebe \
  --candidate alphaapollo --output .alpha-artifacts/development
export ALPHA_PROVIDER_CONSTRAINTS="$PWD/.alpha-artifacts/development/constraints.txt"
export PIP_CONSTRAINT="$ALPHA_PROVIDER_CONSTRAINTS"
export ALPHA_WHEELHOUSE="$PWD/.alpha-artifacts/development/wheels"
python -m pip install -c "$PIP_CONSTRAINT" \
  alphacore alphacore-cli alphacore-gui alphadiana alphahebe
python -m pip install -c "$PIP_CONSTRAINT" -e ".[dev,bio]"
python -m pip check
```

`--candidate alphaapollo` removes only Apollo's constraint because `-e .`
explicitly selects this source candidate. No other Alpha name is unconstrained.
For base source work, select only `alphacore` and install `-e .` without extras.
Follow [INSTALL.md](../../INSTALL.md#cpu-development-and-validation) for the
pinned harness, exact tests and separate Learning/Robotics environments.

The convenience `installation.sh --alpha-wheelhouse "$ALPHA_WHEELHOUSE"` can use
this verified selection in an explicitly selected environment. Keep
`PIP_CONSTRAINT` exported through that command and subsequent pip installs;
its filename selection is not a substitute for the fetcher's integrity checks.
The CI action exports the same constraint automatically. For local consumer
integration tests, set `ALPHA_ARTIFACT_TEST_BUNDLE` to the verified fetch output;
these tests use its hash-bound validator and synthetic wheels, without contacting
a model or registry.

Do not use an editable Diana main as a substitute for Hebe's independently
approved Diana artifact. Hebe still verifies its own evaluator trust anchor.
The common manifest neither changes that approval nor grants resume compatibility.

## Full combination verification and recovery

A full six-wheel gate uses the common tool's `install` command and requires all
six artifacts. Fetch all six packages into a new directory without `--candidate`, then
provision ordinary base dependencies in a fresh environment with
`pip install -r OUTPUT/constraints.txt`. Run the fetched
`package_combination.py install OUTPUT/manifest.json --wheelhouse OUTPUT/wheels
--python /absolute/path/to/venv/bin/python` using that environment's Python. It checks active dependency references and the no-index resolver plan
before changing first-party packages, then verifies installed bytes, archive
identity and RECORD. This gate must not overwrite an editable development
checkout's selected runtime.

Keep previous manifests, wheel files and identity-bound state when upgrading.
The same package version can name different wheel bytes; a changed Core/provider
identity can correctly refuse old execution history. Use the application's
explicit setup transition or a new run. Do not rewrite stored hashes or swap
private evaluator anchors to make a refused resume appear valid.
