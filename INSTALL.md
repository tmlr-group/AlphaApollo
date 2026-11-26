# Installation

The base package supports Python 3.10+ and installs on CPU. Its direct
dependencies are AlphaCore, Hydra, NumPy, OmegaConf, Pydantic v2, and PyYAML;
[`pyproject.toml`](pyproject.toml) is the authority for version bounds.
Installing the base package does not install Torch or a simulator.

## Choose an installation

| Goal | `alpha_packages` | Pip requirement | Extra runtime inputs |
| --- | --- | --- | --- |
| Base Python API | `alphacore,alphaapollo` | `alphaapollo` | Caller-supplied task and workflow config. |
| Offline workflow Quickstart | `alphacore,alphacore-cli,alphaapollo` | `alphaapollo[cli]` | The checkout supplies the fixture and inspector. |
| Local model inference | Same as offline Quickstart | `alphaapollo[api,cli]` | The chosen endpoint and a matching model/profile. |
| Scored AIME workflow | `alphacore,alphacore-cli,alphaapollo,alphadiana` | `alphaapollo[api,cli,data]` | AIME dataset access, a provider with the required request options, and a fresh run directory. |
| Browser workbench | `alphacore,alphacore-gui,alphaapollo` | `alphaapollo[web]` | A registered project/profile, state directory and appropriate model binding. |
| CPU development, Learning or Robotics | The provider set for the selected environment below. | Follow the corresponding section. | Source tests, training frameworks or simulator prerequisites specific to that environment. |

Current source command, test, development and Learning extras require Core CLI
0.2.1 or newer in the supported 0.2 series. The OpenPI serving parser must retain
explicit `--policy-seed 0` and `--policy-rng-advance`; Core CLI 0.2.0 cannot do so.
A historical approved combination containing CLI 0.2.0 remains suitable for
reproduction, but cannot satisfy these current source extras. The draft consumer
manifests in this PR select CLI 0.2.1; their adoption and exact artifact gates
remain pending. Select a reviewed combination with a matching registry/offline
bundle as described in the [source profile instructions](docs/guides/environments/package-combinations.md#explicit-source-development).
An independently built CLI candidate is not an approved provider combination.

For source development, first create `ALPHA_PROVIDER_CONSTRAINTS` and export
`PIP_CONSTRAINT` using that procedure in a fresh environment. Keep only the
explicit local Apollo checkout outside the approved wheel constraints before
installing the selected source extras.

The CLI row includes Core CLI explicitly. Some approved Apollo wheels delegate
`python -m alphaapollo.workflows.main` to it. The
[offline Quickstart](docs/guides/quickstart.md) uses the canonical installed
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
[approved package-combination procedure](docs/guides/environments/package-combinations.md).
For a small local model and diagnostics, follow
[Mac/local development](docs/guides/environments/mac-local-development.md).

## CPU development and validation

The optional [local Alpha workbench](docs/guides/environments/alpha-workbench.md) uses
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
[source-development procedure](docs/guides/environments/package-combinations.md#explicit-source-development),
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
`tests/contracts/hebe_compatibility` contracts in the separate Python 3.12
Learning environment. Validate Robotics harness recipes, preparation and
installation contracts in the Python 3.11 Robotics profile.
Real simulator, live model, GPU training and container
checks still require their documented runtimes. Use `-ra` to report skipped tests and
record those gaps; a passing CPU suite does not certify those integrations.
Unqualified `python -m pytest -q` still selects every test and requires all of
the corresponding optional dependencies.

`install/setup.sh` currently verifies with unqualified `pytest -q`; its default
`dev` extra does not satisfy that whole-suite command. For CPU development use
the explicit setup above, or pass `--alpha-wheelhouse "$ALPHA_WHEELHOUSE"`
from the verified fetch output, keeping `PIP_CONSTRAINT` exported,
with `--extras dev,bio --skip-verify` to create the environment, then install
the harness and run the listed checks.

Run the applicable checks from the
[validation guide](docs/development/validation.md) before landing. Record the
candidate commit, OS/Python, install commands, results, and unavailable checks
in one task, PR, or commit record. Missing necessary proof still blocks landing.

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

Run CPU Learning checks in a separate Python 3.12 Linux environment. The
[historical CPU Learning recipe](https://github.com/tmlr-group/AlphaApollo/blob/b85c3af950b9fc950fc3cbfc93d1966c5b648aa9/.github/workflows/ci.yml#L71-L107)
records the test selection and dependency versions for the former `torch-contract`
job. Set up the approved provider constraints using the
[source-development procedure](docs/guides/environments/package-combinations.md#explicit-source-development)
before running its installation and test commands locally.
The current pinned verl no longer contains `recipe.spin`; DPO parity uses
the retained official SPIN float64 loss/gradient vectors and their source
revision/hash, rather than importing an absent nested recipe. FastAPI/cachetools support the real trainer
imports, and Megatron Core/Triton support the pretraining registry imports;
these are separate from the base and general CPU-development environment.
These checks do not exercise GPU kernels, distributed training, or checkpoints.

The Learning runtime pins the unmodified official verl v0.9.1 release at
`1876b06d0a3e4e71e06230be10af14492ca8a75b` from
`https://github.com/verl-project/verl.git`. It does not require a personal fork.
Use a separate Python 3.12 training environment and keep this pin unchanged:

```bash
git submodule update --init third_party/verl
test "$(git -C third_party/verl rev-parse HEAD)" = \
  "1876b06d0a3e4e71e06230be10af14492ca8a75b"
python -m pip install -c "$ALPHA_PROVIDER_CONSTRAINTS" -e ".[learning]"
python -m pip install -e third_party/verl
```

GPU rollout engines such as vLLM or SGLang still follow verl's platform-specific
installation guide. They remain optional and are imported only on the Learning
runtime path.

This is an explicit upgrade from the previous official `74cebc50` pin. The
release preserves full-precision FSDP weight synchronization, serializes explicit
false vLLM flags, and permits NumPy 2 required by current vLLM dependencies.
Apollo's on-policy adapters use the release's `main_ppo_v0.BaseTaskRunner`;
training remains on the existing V0 trainer, not the new V1 pipeline. SFT
continues through `verl.trainer.sft_trainer.run_sft`.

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
[the shared image prerequisites](docs/guides/environments/robotics-harness.md#sources-and-installation).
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
[`docs/guides/environments/robotics.md`](docs/guides/environments/robotics.md) for system
prerequisites, verification, and environment ownership.

For the managed LIBERO OpenPI server, the separate model interpreter must also
contain the approved Core CLI parser. The installed evaluator's CLI extra does
not provide packages to that interpreter. Follow the packaged
[OpenPI installation and launch instructions](alphaapollo/domains/robotics/policy/serving/openpi/README.md#installation-and-launch)
to export only the approved Core/CLI selection and install it offline into the
model environment after its frozen OpenPI setup. The command uses `uv pip`, so
the model environment need not contain pip, and `--no-deps` leaves the pinned
OpenPI/JAX/CUDA stack unchanged. Keep those approved wheel constraints when
repeating the step after an upstream environment sync.

RoboCasa365 uses a separate container-backed harness installation; follow
[`docs/guides/environments/robotics-harness.md`](docs/guides/environments/robotics-harness.md).
VLABench Track 1 uses `install/install.sh robotics --env vlabench` and an
external π0 server with its own pinned OpenPI environment. See
[`docs/guides/robotics/vlabench.md`](docs/guides/robotics/vlabench.md) for the harness contract,
server commands, diagnostic scope and measured results.
These Robotics installations are not part of the base or development extras.
