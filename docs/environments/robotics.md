# LIBERO robotics environments

LIBERO and LIBERO-Pro use the pinned `vla-evaluation-harness` as their runtime
boundary. The host repository carries verified task catalogs, not simulator
checkouts. Each simulator and its MuJoCo, Robosuite and Torch dependencies live
inside a separate harness image.

See [the shared harness boundary](robotics-harness.md) for protocol ownership,
container receipts and runtime validation requirements.

## Boundary

```text
host AlphaApollo
├── packaged LIBERO / LIBERO-Pro task catalogs
├── prepared public/private task rows
├── OpenPI model server in its own pinned environment
└── container build and execution control
        │
        ▼
pinned harness image
├── vla_eval benchmark adapter
├── pinned LIBERO or LIBERO-Pro simulator source
├── MuJoCo / Robosuite runtime
└── AlphaApollo backend and evaluator
```

Standard LIBERO and LIBERO-Pro cannot share one image because both upstream
projects own the `libero` Python namespace.

## Build an image

First install the approved host Core CLI and export the Core/CLI/Diana wheel
selection using [the shared image prerequisites](robotics-harness.md#sources-and-installation).
Keep `ALPHAAPOLLO_ROBOTICS_PROVIDER_MANIFEST` set to that exported file in this
shell. Then initialize the harness source and choose a persistent data-disk root:

```bash
git submodule update --init --depth 1 third_party/vla-evaluation-harness
export ROBOTICS_ROOT=/absolute/short/path/to/robotics-runtime
```

Build standard LIBERO:

```bash
bash requirements/install.sh robotics \
  --env libero \
  --root "$ROBOTICS_ROOT"
```

LIBERO-Pro requires the verified published asset snapshot prepared as described
in [the data guide](../../alphaapollo/data_preprocess/README.md#prepare-libero-pro-task-metadata):

```bash
bash requirements/install.sh robotics \
  --env liberopro \
  --root "$ROBOTICS_ROOT" \
  --assets "$LIBEROPRO_ASSET_ROOT"
```

Podman is the default engine. Standard LIBERO can use `--engine docker`; the
current Pro build requires Podman's read-only build volume so its asset snapshot
can be verified and copied without entering the build context. A successful
build writes `$ROBOTICS_ROOT/libero.json` or
`$ROBOTICS_ROOT/liberopro.json`; it does not by itself certify scene execution.

## Verify the image

The source verifier runs inside the selected image:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env libero \
  --root "$ROBOTICS_ROOT" \
  -- python /opt/alphaapollo/requirements/robotics/verify.py --env libero
```

For Pro, use `--env liberopro` in both positions. Source/import verification is
not a reset/step smoke; formal readiness also requires a real scene reset,
observation, action step and cleanup on the target GPU runtime.

## Prepare task rows

Preparation runs on the host and needs no simulator import, asset tree or GPU:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --output-root "$ROBOTICS_ROOT/data"
```

The standard catalog contains 130 tasks across the five official suites. The
evaluator expands each selected task into its profile-owned contiguous rollout
prefix.

Pro preparation needs Torch to count initial states. Run it inside the built
Pro image, which contains the verified asset snapshot and its pinned HF tree
cache. The output root is mounted from the host:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env liberopro --root "$ROBOTICS_ROOT" -- \
  python -m alphaapollo.data_preprocess.robotics.prepare_liberopro \
    --asset-root /opt/alphaapollo/liberopro-assets \
    --suite libero_goal_object \
    --output-root "$ROBOTICS_ROOT/data"
```

The four unpublished `*_env` cells remain outside the benchmark denominator.

## Run AlphaApollo

Start the pinned OpenPI service separately. The simulator image reaches a local
service with `--network host`; do not put the JAX/CUDA model environment inside
the harness image.

Datasets, resolved configuration and run outputs must live beneath
`$ROBOTICS_ROOT/data` or `$ROBOTICS_ROOT/outputs`, which are mounted into the
container at the same absolute paths. Then execute the resolved workflow:

```bash
python -m alphaapollo.common.execution.robotics.containers exec \
  --env libero \
  --root "$ROBOTICS_ROOT" \
  --gpu 5 \
  --network host \
  -- python -m alphaapollo.workflows.robotics \
       --config "$ROBOTICS_ROOT/data/resolved-libero-run.yaml"
```

Use one physical GPU index; never pass `all` or a comma-separated list. The
container controller records the image identity, source pins, harness recipe
digest and asset identity, preserves the child exit status, and removes its
owned container on completion or interruption.

## Updating task catalogs

Ordinary users do not initialize `third_party/libero` or
`third_party/liberopro`; those paths are intentionally absent. When a source pin
changes, a maintainer regenerates the matching catalog from an explicit clean
external checkout:

```bash
python -m alphaapollo.data_preprocess.robotics.generate_libero_catalog \
  --benchmark libero \
  --source-root /absolute/path/to/LIBERO
```

Use `--benchmark liberopro` for Pro and add `--check` to compare the committed
catalog without replacing it. Pin, catalog, image and prepared dataset changes
must land together; old prepared rows must be rebuilt, never relabeled.
