# Installing an approved package combination

Apollo uses independent Core, Diana and Hebe wheels. Optional extras select
capabilities; installing Apollo's base inference API does not require the
Diana/Hebe providers or the Core CLI/GUI applications. Six distributions are
maintained in four repositories, with one reviewed first-party combination
manifest in Core.

The common [Core combination tool](https://github.com/tmlr-group/AlphaCore/blob/main/docs/package-combinations.md)
validates the selected wheel hashes, metadata and RECORD and exports local
constraints. Obtain its checkout and manifest at approved immutable revisions,
plus the corresponding wheel files. The tool does not download artifacts.
For current provisioning and selected platform prerequisites, consult the
canonical [pre-server validation record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md).
The current selection is `combinations/626-training-cleanup.json`; use it only
when the record approves its exact scope. Keep `626-pre-server.json` and earlier
manifests for their recorded historical checks. A candidate status is not release
approval.
Consult the [canonical compatibility register](https://github.com/tmlr-group/AlphaCore/blob/main/docs/development/compatibility.md)
for measured combinations and their limits. A historical manifest is for
reproduction, not automatic approval of a newer environment.

Set these paths to the artifacts you actually obtained. Keep the manifest's full
commits and wheel hashes; do not replace them with whatever each repository's
main currently contains:

```bash
export CORE_CHECKOUT=/absolute/path/to/approved/AlphaCore
export ALPHA_MANIFEST=/absolute/path/to/approved-combination.json
export ALPHA_WHEELHOUSE=/absolute/path/to/approved/wheels
```

## Installed Apollo profiles

Start with a fresh virtual environment. The example installs the base Apollo
wheel and its ordinary dependencies while reading only the two selected
first-party artifacts:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python "$CORE_CHECKOUT/scripts/package_combination.py" export "$ALPHA_MANIFEST" \
  --wheelhouse "$ALPHA_WHEELHOUSE" --packages alphacore,alphaapollo \
  --output apollo-first-party.txt
python -m pip install -c apollo-first-party.txt alphaapollo
python -m pip check
```

Choose a new constraints filename when selecting another profile. The exporter
refuses to overwrite evidence. Use the following exact closures with `--packages`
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
export ALPHA_PACKAGES=alphacore,alphacore-cli,alphacore-gui,alphadiana,alphahebe
ALPHA_CONSTRAINTS_DIR="$(mktemp -d)"
python "$CORE_CHECKOUT/scripts/package_combination.py" export "$ALPHA_MANIFEST" \
  --wheelhouse "$ALPHA_WHEELHOUSE" --packages "$ALPHA_PACKAGES" \
  --output "$ALPHA_CONSTRAINTS_DIR/first-party.txt"
export ALPHA_PROVIDER_CONSTRAINTS="$ALPHA_CONSTRAINTS_DIR/providers.txt"
python - "$ALPHA_CONSTRAINTS_DIR/first-party.txt" "$ALPHA_PROVIDER_CONSTRAINTS" <<'PY'
from pathlib import Path
import sys
source, target = map(Path, sys.argv[1:])
lines = source.read_text().splitlines(keepends=True)
assert sum(line.startswith("alphaapollo @ ") for line in lines) == 1
with target.open("x") as output:
    output.writelines(line for line in lines if not line.startswith("alphaapollo @ "))
PY
python -m pip install -c "$ALPHA_PROVIDER_CONSTRAINTS" -e ".[dev,bio]"
python -m pip check
```

Removing only the Apollo constraint is necessary because `-e .` explicitly names
the source candidate; retaining a wheel URL constraint for Apollo would conflict
with it. No other Alpha constraint is removed. To develop the base API instead,
set `ALPHA_PACKAGES=alphacore` before exporting and install `-e .` without the
extra. Follow [INSTALL.md](../../INSTALL.md#cpu-development-and-validation) for the
pinned harness, exact test commands and separate Learning/Robotics environments.

Do not use an editable Diana main as a substitute for Hebe's independently
approved Diana artifact. Hebe still verifies its own evaluator trust anchor.
The common manifest neither changes that approval nor grants resume compatibility.

## Full combination verification and recovery

A full six-wheel gate uses the common tool's `install` command and requires all
six artifacts. Provision the ordinary base dependencies in a fresh environment
using a full export and `pip install -r first-party.txt`; then run the common
installer. It checks active dependency references and the no-index resolver plan
before changing first-party packages, then verifies installed bytes, archive
identity and RECORD. This gate must not overwrite an editable development
checkout's selected runtime.

Keep previous manifests, wheel files and identity-bound state when upgrading.
The same package version can name different wheel bytes; a changed Core/provider
identity can correctly refuse old execution history. Use the application's
explicit setup transition or a new run. Do not rewrite stored hashes or swap
private evaluator anchors to make a refused resume appear valid.
