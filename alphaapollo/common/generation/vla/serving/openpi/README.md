# OpenPI inference serving

`alphaapollo.common.generation.vla.serving.openpi` owns the installed
`alphaapollo-openpi-libero` command, its shell preflight, and the standalone
Python server. It has no Workflow dependency; it can serve an independently
managed LIBERO client. Workflow's `_robotics/deployment.py` consumes these same
files for managed evaluation and hashes their contents into the run identity.
The scripts under `examples/robotics/services` retain the source-checkout
commands and delegate to this implementation. The model loader and protocol
behavior are unchanged. Serving belongs to the VLA generation domain alongside
its clients and adapters. The package is named for the inference framework;
its current managed implementation supports only the pinned `pi05_libero`
policy. RoboCasa365 uses a different OpenPI fork and an externally managed
service, as listed below. Adding a benchmark requires validating its runtime
and policy contract before enabling managed support. The VLA package resolves its existing public exports on demand, keeping this launcher
usable without NumPy or model dependencies.

## Installation and launch

AlphaApollo's wheel includes this service wrapper, not OpenPI, JAX, CUDA, model
weights, or a simulator. The OpenPI interpreter remains separate from the
AlphaApollo evaluator. With a source checkout, the existing
`examples/robotics/services/setup_openpi_server.sh` installs the pinned
`third_party/openpi/uv.lock` in its own virtual environment using
`uv sync --frozen --no-dev`.

For an installed AlphaApollo wheel, provide an existing clean checkout of the
same OpenPI revision and its matching virtual environment. The standalone server
also needs the approved Core CLI parser **inside that model interpreter**;
installing it only beside the Apollo evaluator is insufficient. Complete the
frozen OpenPI setup first, then add the approved Core and Core CLI wheels using
the [shared package-combination procedure](https://github.com/tmlr-group/AlphaCore/blob/main/docs/package-combinations.md).
Set these paths to the approved local checkout, manifest and wheelhouse:

```bash
export ALPHAAPOLLO_OPENPI_SOURCE=/path/to/pinned-openpi
export ALPHAAPOLLO_OPENPI_VENV=/path/to/openpi-venv
export CORE_CHECKOUT=/path/to/approved-immutable-AlphaCore-checkout
export ALPHA_MANIFEST=/path/to/approved-combination.json
export ALPHA_WHEELHOUSE=/path/to/approved-wheels
python "$CORE_CHECKOUT/scripts/package_combination.py" export "$ALPHA_MANIFEST" \
  --wheelhouse "$ALPHA_WHEELHOUSE" --packages alphacore,alphacore-cli \
  --output openpi-first-party.txt
uv pip install --python "$ALPHAAPOLLO_OPENPI_VENV/bin/python" \
  --no-index --no-deps --reinstall-package alphacore --reinstall-package alphacore-cli \
  -c openpi-first-party.txt alphacore alphacore-cli
"$ALPHAAPOLLO_OPENPI_VENV/bin/python" -I -c \
  'from alphacore_cli.openpi_server import parse_args; parse_args(["--help"])'
alphaapollo-openpi-libero \
  --checkpoint /path/to/checkpoint \
  --checkpoint-identity public-checkpoint-label
```

The exporter verifies the selected wheel hashes, metadata and RECORD and keeps
all other Alpha names constrained to absent local sentinels. The `uv pip` command
works even when the upstream environment contains no pip; it changes only the
two named first-party packages. It performs no index resolution and does not
upgrade or replace OpenPI, JAX, CUDA or their locked dependencies. If the upstream
`uv sync --frozen --no-dev` is repeated, repeat this explicit two-wheel step
because synchronization may remove packages outside the upstream lock. Use a
new constraints filename for each export and regenerate it after moving the
wheelhouse. Parser help establishes only this prerequisite, not GPU readiness.

The source-checkout setup script accepts `ALPHAAPOLLO_CORE_CLI_WHEEL` and checks
the same parser contract. Its existing upstream lock and source pin remain the
authority for the model stack.

`python -m alphaapollo.common.generation.vla.serving.openpi` exposes the same launcher. Both
entry points can show `--help` without Workflow, OpenPI, or model dependencies.

For managed evaluation, `deployment.options.source_checkout` names that source
directory. The packaged `robotics/deployment/openpi/local` recipe reads
`ALPHAAPOLLO_OPENPI_SOURCE`, defaulting to `third_party/openpi` relative to the
evaluator's working directory. Thus the standard source-checkout commands keep
their existing default. Callers launching from another directory must supply
the source location explicitly. `source_checkout` is rejected for external
deployments, whose server source location is not owned by the evaluator.

The manual source-checkout wrappers resolve their own checkout before forwarding
the command. The installed command uses the current directory for relative
source/virtualenv paths. Use absolute paths when the evaluator and model runtime
have different working directories. Paths identify resource locations; they are
not copied into the location-free service identity.

Before serving, the wrapper checks the OpenPI Git revision, local changes,
required files, and isolated interpreter. The server runs with `python -I`,
independently checks the imported OpenPI package's actual origin, and requires
JAX GPU execution. The evaluator still checks the live handshake identity before
reset. An operator checkpoint label remains explicitly unverified.

Managed evaluation owns and terminates only the process group it starts,
including startup failure. External evaluation closes its client and leaves the
operator's service running. There are no installation or download side effects
in the launcher itself; loading a remote checkpoint retains OpenPI's existing
download behavior.

## Current support boundaries

| Entry point / recipe | Supported scope | Separate requirements |
| --- | --- | --- |
| `requirements/robotics`, LIBERO installation smoke | LIBERO-family simulator stack: Python 3.11, MuJoCo 2.3.7, robosuite 1.4.0 | Its local smoke executes LIBERO; it does not certify other benchmarks. |
| `alphaapollo-openpi-libero`, `robotics/deployment/openpi/local` | Managed `pi05_libero`, JAX GPU, LIBERO adapter contract | Pinned OpenPI checkout, frozen independent environment, checkpoint. |
| `robotics/deployment/openpi/remote` | External service matching the LIBERO adapter identity; also used with LIBERO-Pro's LIBERO-compatible policy contract | Benchmark setup is separate; the evaluator does not launch or stop the server. |
| `smoke_openpi_server.py` | One `pi05_libero` request with its existing 8-value state and `(10, 7)` action contract | Not a general Robotics policy smoke. |
| `robotics/deployment/openpi/robocasa365_external` | RoboCasa365's separate OpenPI fork and `pi05_pretrain_human300` identity | Operator-owned RoboCasa/model environments; not the managed LIBERO server. |
| `robotics/deployment/openpi/vlabench_external` | VLABench Track 1, separate Shiduo OpenPI fork, `pi0_ft_vlabench_primitive` identity | External π0 server and harness simulator image; see the [integration guide](../../../../../../docs/robotics/vlabench.md). Managed serving remains unsupported. |
| CALVIN, RoboTwin | No support added by this service package | Dataset preparation or an open integration PR is not a runnable supported server recipe. |

## Pin ownership and upgrade checks

The `third_party/openpi` Git link is the authoritative LIBERO OpenPI source pin;
its `uv.lock` owns model-server dependencies. Existing independent consumers keep
their identity declarations so the client can reject a mismatched server.
`test_openpi_pin_consumers_match_the_gitlink` checks the service helper/server,
adapter, install verifier, smoke command, deployment recipes, and evaluation
profile against the Git link. Updating the pin requires updating and validating
all those consumers together; this is not a new promise of compatibility with
an untested upstream revision. RoboCasa's different fork/pin is intentionally
outside that LIBERO consistency check.
