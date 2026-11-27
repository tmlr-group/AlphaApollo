# Installation

The base package supports Python 3.10+ and installs on CPU. Its direct
dependencies are AlphaCore, Hydra, NumPy, OmegaConf, Pydantic v2, and PyYAML;
[`pyproject.toml`](../pyproject.toml) is the authority for version bounds.
Installing the base package does not install Torch or a simulator.

## Choose an installation

| Goal | `alpha_packages` | Pip requirement | Extra runtime inputs |
| --- | --- | --- | --- |
| Base Python API | `alphacore,alphaapollo` | `alphaapollo` | Caller-supplied task and workflow config. |
| Offline workflow Quickstart | `alphacore,alphacore-cli,alphaapollo` | `alphaapollo[cli]` | The checkout supplies the fixture and inspector. |
| Local model inference | Same as offline Quickstart | `alphaapollo[api,cli]` | The chosen endpoint and a matching model/profile. |
| Scored AIME workflow | `alphacore,alphacore-cli,alphaapollo,alphadiana` | `alphaapollo[api,cli,data]` | AIME dataset access, a provider with the required request options, and a fresh run directory. |
| Browser workbench | `alphacore,alphacore-gui,alphaapollo` | `alphaapollo[web]` | A registered project/profile, state directory and appropriate model binding. |
| RoboDojo host client | `alphacore,alphaapollo,alphadiana` | `alphaapollo[robodojo-client]` | Diana Robotics contracts and an externally provisioned simulator/policy service. |
| CPU development, Learning or Robotics | The provider set for the selected environment below. | Follow the corresponding section. | Source tests, training frameworks or simulator prerequisites specific to that environment. |

Current source command, test, development and Learning extras require Core CLI
0.2.1 or newer in the supported 0.2 series. The OpenPI serving parser must retain
explicit `--policy-seed 0` and `--policy-rng-advance`; Core CLI 0.2.0 cannot do so.
A historical approved combination containing CLI 0.2.0 remains suitable for
reproduction, but cannot satisfy these current source extras. The checked-in
[delivery manifest](../artifacts/combination.json) and
[CI manifest](../artifacts/ci-combination.json) are both approved and select CLI
0.2.1. Use the [source profile instructions](guides/environments/package-combinations.md#explicit-source-development)
to select an approved combination and verify its matching registry and wheel
bundle. Independently built CLI candidates need combination review before use
as approved providers.

For source development, first create `ALPHA_PROVIDER_CONSTRAINTS` and export
`PIP_CONSTRAINT` using that procedure in a fresh environment. Keep only the
explicit local Apollo checkout outside the approved wheel constraints before
installing the selected source extras.

The CLI row includes Core CLI explicitly. Some approved Apollo wheels delegate
`python -m alphaapollo.workflows.main` to it. The
[offline Quickstart](guides/quickstart.md) uses the canonical installed
`alpha-workflow` command.

## Create a clean Quickstart environment

Set the profile in the same Bash shell you will use for the examples.
The example selects the offline Workflow CLI profile. A real model requires the API extra from the table.

<!-- quickstart-check: apollo-profile -->
```bash
alpha_packages=alphacore,alphacore-cli,alphaapollo
alpha_requirements=('alphaapollo[cli]')
```

Open `docs/getting-started.md` in the reviewed AlphaCore checkout. Set the
inputs under **Install an approved wheel profile**, keep the package
selection above, and run **Install the selected profile** in the same
Bash shell from this checkout.

The Core procedure leaves the new environment active and records the selected wheel verification in its output directory.

To exercise the current source checkout, use a reviewed provider profile that
satisfies the current CLI requirement above; a historical wheel-only Quickstart
profile may not satisfy it. Install only Apollo from the checkout and keep the
reviewed providers installed and constrained. Check the resulting dependency set
before running.

```sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e .
python -m pip check
```

For provider fetching, other source-development profiles and complete
combination verification, follow the
[approved package-combination procedure](guides/environments/package-combinations.md).
For a small local model and diagnostics, follow
[Mac/local development](guides/environments/mac-local-development.md).

## CPU development and validation

The optional [local Alpha workbench](guides/environments/alpha-workbench.md) uses
the `web` extra with the approved provider constraints. It installs the
independent `alphacore-gui` application and packaged browser assets. End users need no Node build. Frontend development
dependencies and their lockfile now live in `AlphaCore/apps/gui/frontend`;
use the Core GUI developer instructions for frontend builds.
The canonical launcher is `alpha-workbench`; `python -m alphacore_gui`
forwards the same arguments. Dataset and optimization extras install the
independent Diana and Hebe providers. Provision the approved private wheel set
before installing these extras, as shown below.
Base inference imports do not require the command or browser applications.
Use the separately installed `alphacore-cli` commands provided by `.[cli]` or the
development extras; retired Apollo CLI module paths are no longer available.

The CPU validation profile targets Python **3.10 and 3.13**. Use a fresh environment
for each version, create the five-provider constraints using the
[source-development procedure](guides/environments/package-combinations.md#explicit-source-development),
then run the following commands from the repository root:

```bash
python -m venv .venv-dev
source .venv-dev/bin/activate
python -m pip install --upgrade pip
python -m pip install -c "$ALPHA_PROVIDER_CONSTRAINTS" -e ".[dev,bio]"
git submodule update --init --depth 1 third_party/vla-evaluation-harness
python -m pip install -e third_party/vla-evaluation-harness
python -m pip check
ruff check alphaapollo install tests
ruff format --check alphaapollo install tests
python -m pytest -q -ra --ignore=tests/contracts/hebe_compatibility tests
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo install tests
git diff --check
```

The `dev` and `test` extras pin TextGrad 0.1.8 because the CPU suite executes the
actual improvement provider and durable selection loop. The Bio extra supplies
the matrix/data dependencies used by the CPU tests. The development and test
profiles also request Diana's Bio and Robotics extras. For a Diana release
that distributes these as separate companion wheels, provision its matching
`alphadiana-bio` and `alphadiana-robotics` wheels in the offline wheelhouse
before resolving the Apollo extras. The
pinned evaluation harness supplies RoboCasa adapter contracts without installing
a simulator. Node.js 24 is also needed for browser and external-agent bridge tests.
`.[dev]` alone is sufficient only for tests whose optional dependencies are
already satisfied; it does not provide a whole-repository test environment.

The command above covers non-Learning tests. Run the
[CPU Learning contracts](development/validation.md#cpu-learning-contracts)
separately on Linux with Python 3.12 and the
[Robotics boundary checks](development/validation.md#robotics-boundary)
with Python 3.11. Real simulator, live model, GPU training and container
checks still require their documented runtimes. Use `-ra` to report skipped tests and
record those gaps; a passing CPU suite does not certify those integrations.
Unqualified `python -m pytest -q` still selects every test and requires all of
the corresponding optional dependencies.

`install/setup.sh` verifies dependency consistency with `pip check` and imports
the base execution API by default. It does not run the whole test suite or
qualify the selected optional runtime. Add `--verify-fast` with `--extras dev-light`
(or a provisioned superset) to run the existing offline development checks;
`--skip-verify` explicitly omits these installation checks.
For CPU development, pass the verified `--alpha-wheelhouse "$ALPHA_WHEELHOUSE"`,
keep `PIP_CONSTRAINT` exported, select `--extras dev,bio`, install the pinned
harness, and run the CPU commands above. Learning and real-provider checks retain
their separate environments.

Run the applicable checks in the [validation guide](development/validation.md)
before landing. Record the candidate revision, operating system, Python version,
installation commands, results and unavailable checks.

## Isolated wheel validation

Run this developer check from a Git checkout. The source distribution includes
the offline Quickstart recipe and inspector, but does not include the repository's
development scripts, complete domain guides, or provisioned assets. Links to those
resources require access to the source repository; unpacking the source archive
alone does not provide the full development setup.

Use explicit locally approved artifacts from the canonical compatibility manifest,
checking each SHA256 before execution. Set `CORE_WHEEL`, `CLI_WHEEL` and, for
`--web`, `GUI_WHEEL` to those exact local wheel paths. The checker builds Apollo, installs its
inference/interaction profile, runs an actual offline Workflow, and separately
proves base API imports without CLI, GUI, OpenAI, Diana or Hebe:

```bash
python scripts/check_wheel.py \
  --core-wheel "$CORE_WHEEL" --cli-wheel "$CLI_WHEEL"
# Add --web --gui-wheel "$GUI_WHEEL" for installed workbench validation.
```

The optional `--live` mode also requires explicit model and server-manifest paths;
see the Mac and workbench guides. An unexecuted or failed checker is not an
installed-package acceptance result.

## Learning

Use a separate Python 3.12 Linux environment for the
[CPU Learning contracts](development/validation.md#cpu-learning-contracts).
These cover the remaining Hebe contracts for offline DPO, the generic HF
rollout worker, and the Megatron registry.
The current pinned verl no longer contains `recipe.spin`; DPO parity uses
the retained official SPIN float64 loss/gradient vectors and their source
revision/hash, rather than importing an absent nested recipe. FastAPI/cachetools support the real trainer
imports, and Megatron Core/Triton support the pretraining registry imports;
these are separate from the base and general CPU-development environment.
These checks do not exercise GPU kernels, distributed training, or checkpoints.

The Learning runtime uses the unmodified official verl v0.9.1 release pinned by
AlphaHebe (`1876b06d0a3e4e71e06230be10af14492ca8a75b` from
`https://github.com/verl-project/verl.git`); AlphaApollo no longer tracks a
`third_party/verl` submodule. Use a separate Python 3.12 training environment
and install verl from AlphaHebe's pinned dependency setup:

```bash
python -m pip install -c "$ALPHA_PROVIDER_CONSTRAINTS" -e ".[learning]"
```

GPU rollout engines such as vLLM or SGLang still follow verl's platform-specific
installation guide. They remain optional and are imported only on the Learning
runtime path.

This is an explicit upgrade from the previous official `74cebc50` pin. The
release preserves full-precision FSDP weight synchronization, serializes explicit
false vLLM flags, and permits NumPy 2 required by current vLLM dependencies.
Hebe's SFT path continues through `verl.trainer.sft_trainer.run_sft`.

Respect verl's Transformers bound (`>=5.5.3,!=5.6.0,<5.11`) when resolving the
environment. A compatible CUDA profile is Torch 2.10.0, vLLM 0.19.1,
Transformers 5.10.2, tokenizers 0.22.2, PEFT 0.18.1, and NumPy 2.2.6.
FlashAttention must be built for that Torch/CUDA ABI. Run `python -m pip check`
and the actual trainer imports; an editable install alone is not a runtime check.
The native HF exporter can still label FP32 tensors as BF16: consumers publishing
full-weight checkpoints must validate their reload dtype against the saved
tensors (Hebe performs this at its export boundary).

## Robotics

The Robotics evaluator uses a separate harness image because its simulator
stack is not compatible with every AlphaApollo domain runtime. First install the
approved host Core CLI and export the approved provider selection using
[the shared image prerequisites](guides/environments/robotics-harness.md#sources-and-installation).
Keep `ALPHAAPOLLO_ROBOTICS_PROVIDER_MANIFEST` set to that generated selection in
the shell running these commands:

```bash
git submodule update --init --depth 1 third_party/vla-evaluation-harness
bash install/install.sh robotics \
  --env libero \
  --root /absolute/path/to/robotics-runtime
```

This puts LIBERO and the lightweight OpenPI client inside the image; it does not
install either on the host. LIBERO-Pro uses its own image because the two
simulators share a Python namespace. The OpenPI JAX/CUDA server remains
process- and environment-separated. See
[`docs/guides/environments/robotics.md`](guides/environments/robotics.md) for system
prerequisites, verification, and environment ownership.

For the managed LIBERO OpenPI server, the separate model interpreter must also
contain the approved Core CLI parser. The installed evaluator's CLI extra does
not provide packages to that interpreter. Follow the packaged
[OpenPI installation and launch instructions](../alphaapollo/domains/robotics/policy/serving/openpi/README.md#installation-and-launch)
to export only the approved Core/CLI selection and install it offline into the
model environment after its frozen OpenPI setup. The command uses `uv pip`, so
the model environment need not contain pip, and `--no-deps` leaves the pinned
OpenPI/JAX/CUDA stack unchanged. Keep those approved wheel constraints when
repeating the step after an upstream environment sync.

RoboCasa365 uses a separate container-backed harness installation; follow
[`docs/guides/environments/robotics-harness.md`](guides/environments/robotics-harness.md).
VLABench Track 1 uses `install/install.sh robotics --env vlabench` and an
external π0 server with its own pinned OpenPI environment. See
[`docs/guides/robotics/vlabench.md`](guides/robotics/vlabench.md) for the harness contract,
server commands, diagnostic scope and measured results.
These Robotics installations are not part of the base or development extras.
