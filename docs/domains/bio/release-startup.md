# Four-cell zero-shot DB-on startup

These are the release entry points for Apollo 0.3.0 and Diana 0.2.4 with its Bio
extension. Use Core 0.1.5 or newer: the STATE artifact export uses the bounded
`copy_out` API introduced in that patch. Build all packages from the reviewed
revisions together before a package-index release.

The original [results](results.md) remain the completed archived comparison.
This procedure checks live startup: one complete Hallmark episode per selected
cell in official TEST split 1. Diana leaves those units incomplete and unscored.
A complete benchmark unit requires all 50 Hallmarks.

## Inputs and runtime

Retain the archives in the [inventory](reproduction.md#archive-inventory). They are not distributed with this repository; without them, use the [runnable public routes](results.md#run-bio-without-the-archives).
The retained YAML and policies contain resolved absolute asset paths. Restore
those paths before preparing a deployment; `--archive-root` selects the outer
archive directories and does not rewrite paths embedded in their files.

Apollo reads the original initial VC64 features, TRAIN-fitted heads, positive
database weights, full TEST axes and basal matrices. It does not refit them.
Every episode must query the frozen database and produce a fresh QC-passing
STATE H5AD before finalizing. Common candidate axes are only used by scoring.

Provide four reviewed zero-shot STATE images and their Core model-binding YAMLs
named `state-zeroshot-{k562,rpe1,hepg2,jurkat}.yaml`. The binding must retain the
original checkpoint, configuration, gene and perturbation axes. Its image
reference must be an immutable digest. The container contains arc-state 0.11.1,
the canonical Apollo STATE worker and its documented runtime patch. See the
[STATE image guide](../../../examples/bio/README.md). The startup recipe neither
downloads checkpoints nor builds images implicitly.

The tested deployment uses Linux, rootless Podman 5.8.3 with NVIDIA CDI, an
allocated A100, Pi 1.5.0 and the Qwen3.8-27B-FP8 gateway. Keep the gateway and GPU
allocation available until the commands finish. Set deployment paths explicitly:

```bash
export APOLLO_SOURCE=/path/to/AlphaApollo
export DIANA_SOURCE=/path/to/AlphaDiana
export CORE_SOURCE=/path/to/AlphaCore
export BIO_ARCHIVE_ROOT=/path/to/retained-archives
export BIO_BINDINGS_ROOT=/path/to/reviewed-bindings
export BIO_RUN=/path/to/new-run-directory
export BIO_GPU=0
export BIO_PI_BASE_URL=http://your-gateway/v1
export POOL_API_KEY=your-runtime-key
export ALPHAAPOLLO_PI_RUN_ID=your-unique-run-id
mkdir -p "$BIO_RUN/wheels" "$BIO_RUN/tmp" "$BIO_RUN/cache"
export TMPDIR="$BIO_RUN/tmp"
export UV_CACHE_DIR="$BIO_RUN/cache/uv"
export PIP_CACHE_DIR="$BIO_RUN/cache/pip"
```

Use a new directory for each run. Preserve previous raw predictions and logs.
Keep environments, checkpoints and output directories outside Git.

## Install into two empty environments

Use an available Python 3.10 interpreter and an installed `uv`. The build
interpreter needs setuptools (at least 77) and wheel. Package-index publication
is not part of this procedure.

```bash
python -m pip wheel --no-deps --no-build-isolation \
  "$CORE_SOURCE" "$APOLLO_SOURCE" "$DIANA_SOURCE" \
  "$DIANA_SOURCE/extensions/bio" -w "$BIO_RUN/wheels"

uv venv --python python3.10 "$BIO_RUN/env-apollo"
uv venv --python python3.10 "$BIO_RUN/env-diana"
for entry in apollo diana; do
  uv pip install --python "$BIO_RUN/env-$entry/bin/python" \
    "$BIO_RUN"/wheels/*.whl \
    numpy==2.2.6 pandas==2.3.3 anndata==0.11.4 scipy==1.15.3 \
    scikit-learn==1.7.2 mcp==1.30.0 tqdm==4.70.1
  uv pip check --python "$BIO_RUN/env-$entry/bin/python"
done

npm install --prefix "$BIO_RUN/pi" @earendil-works/pi-coding-agent@1.5.0
export PATH="$BIO_RUN/pi/node_modules/.bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$BIO_GPU"
export LANGFUSE_ENABLED=false LANGFUSE_TRACING_ENABLED=false OTEL_SDK_DISABLED=true
```

The host data stack above was used to read and validate real STATE H5AD files.
The container owns the STATE model environment. The historical scoring
environment is a separate qualification.

## Bind the original settings

The supplied Pi profile preserves medium reasoning, a 262144-token context,
4096 output tokens, native sampling defaults and disabled compaction.
K562 disables Pi internal retry. The other three cells retain the original
one internal retry with provider retries disabled. Each episode permits two
model sessions sharing one worker, its accepted evidence and the same budget.

Stage the profile from the Apollo source checkout:

```bash
cd "$APOLLO_SOURCE"
"$BIO_RUN/env-apollo/bin/python" - "$BIO_RUN/pi-agent" <<'PY'
import os
import sys
from pathlib import Path
from examples.bio.pi_profile import load_pi_profile

profile = load_pi_profile(
    Path("examples/bio/configs/pi_db_on_settings.json"),
    Path("examples/bio/configs/pi_db_on_models.json"),
    "qwen-gateway/qwen3.8-27b-fp8",
    environment=os.environ,
)
profile.stage(Path(sys.argv[1]))
PY

"$BIO_RUN/env-apollo/bin/python" examples/bio/prepare_db_on.py \
  --archive-root "$BIO_ARCHIVE_ROOT" --bindings-root "$BIO_BINDINGS_ROOT" \
  --pi-agent-dir "$BIO_RUN/pi-agent" --gpu "$BIO_GPU" \
  --out "$BIO_RUN/deployment.yaml"
```

The generated deployment binds source files by SHA-256. Every episode verifies
the 64 initial predicted cells, 64 controls, seed 42, frozen readouts and
checkpoint identity. Each append selects one to five supported TEST candidates
and requests 64 additional cells plus 64 paired controls. At most three append
attempts and 256 total cells per candidate are allowed. Failed attempts retain
their original seed and consume an attempt. Evo2 stays disabled.

## Apollo: one task at a time

Run outside the source checkout so imports resolve from the installed wheel:

```bash
cd "$BIO_RUN"
for cell in K562 RPE1 HepG2 Jurkat; do
  export ALPHAAPOLLO_PI_RUN_ID="apollo-$cell-startup"
  "$BIO_RUN/env-apollo/bin/python" "$APOLLO_SOURCE/examples/bio/run_db_on.py" \
    --config "$BIO_RUN/deployment.yaml" --cell "$cell" --split 1 \
    --hallmark HALLMARK_ADIPOGENESIS --out "$BIO_RUN/apollo-$cell"
done
```

Success requires exit zero, `episode.json`, a database query, at least one fresh
STATE append, raw H5AD QC and an accepted `finalize`. The trajectory retains Pi's
actual termination state; cancellation after accepted finalization is expected.
Each run saves the resolved model/profile digests, worker identity, raw
artifacts, requests, merge receipts and ranking.

## Diana: benchmark subset through the normal runner

Prepare the retrospective provider for the previously evaluated public TEST
archive. Dataset status: retrospective public TEST, without protected Ready
admission.

```bash
"$BIO_RUN/env-diana/bin/python" "$DIANA_SOURCE/examples/bio/prepare_db_on.py" \
  --deployment "$BIO_RUN/deployment.yaml" --archive-root "$BIO_ARCHIVE_ROOT" \
  --out "$BIO_RUN/retrospective.json"
export BIO_MANIFEST_SHA256="$(sha256sum "$BIO_RUN/retrospective.json" | cut -d' ' -f1)"

cd "$BIO_RUN"
export ALPHAAPOLLO_PI_RUN_ID=diana-four-cell-startup
"$BIO_RUN/env-diana/bin/python" "$DIANA_SOURCE/examples/bio/run_db_on.py" \
  --manifest "$BIO_RUN/retrospective.json" --manifest-sha256 "$BIO_MANIFEST_SHA256" \
  --cells K562 RPE1 HepG2 Jurkat --splits 1 --startup-only \
  --out "$BIO_RUN/diana-startup"
```

This invokes `ad.runner.compute`, the registered dataset, Apollo subject and
original scorer contract. It runs serially with one sample and no task retries.
Each unit stops after its first complete real Hallmark episode. Success prints
`startup_only_unscored` with four units and exits zero after checking every
record's task identity and its raw episode evidence. Canonical records retain
`StartupCheckComplete`, no score and no correctness value. Remaining Hallmarks
are not executed.

For a separately authorized full evaluation, omit `--startup-only` and use a
fresh output directory. Each cell/split then requires all 50 Hallmarks before
scoring. The scorer defines top-2% hits on the full TEST axis before restricting
to the common axis, and uses the original shared tie RNG across all Hallmarks.

## Verification record and cleanup

Live validation records are summarized in [results](results.md#release-startup-validation).
Archived scorer conformance separately reconstructed all 600 stored Apollo
Hallmark scores; it does not count as new inference.

After all runs stop, remove the run's build cache and temporary installation
files. Retain the environments needed for rerunning, reviewed bindings, images,
raw H5AD samples, trajectories and logs. Release the GPU allocation.
