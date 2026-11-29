# Installation

AlphaApollo supports Python 3.10+ and installs on CPU. The base package depends
on AlphaCore, Hydra, NumPy, OmegaConf, Pydantic v2, and PyYAML;
[`pyproject.toml`](../pyproject.toml) is the authority for version bounds and
extras. The base install does not include Torch or a simulator.

AlphaApollo's sibling packages are installed from source on GitHub:

| Distribution | Source | Pip requirement |
| --- | --- | --- |
| `alphacore` | [tmlr-group/AlphaCore](https://github.com/tmlr-group/AlphaCore) (repository root) | `"alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git"` |
| `alphacore-cli` | AlphaCore, `alphacore/interfaces/cli` | `"alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli"` |
| `alphacore-gui` | AlphaCore, `alphacore/interfaces/gui` | `"alphacore-gui @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/gui"` |
| `alphadiana` | [tmlr-group/AlphaDiana](https://github.com/tmlr-group/AlphaDiana) | `"alphadiana[data] @ git+https://github.com/tmlr-group/AlphaDiana.git"` |
| `alphadiana-robotics`, `alphadiana-bio` | AlphaDiana, `extensions/robotics` and `extensions/bio` | `"alphadiana-robotics @ git+https://github.com/tmlr-group/AlphaDiana.git#subdirectory=extensions/robotics"` (same pattern for `extensions/bio`) |
| `alphahebe` | [tmlr-group/AlphaHebe](https://github.com/tmlr-group/AlphaHebe) | `"alphahebe @ git+https://github.com/tmlr-group/AlphaHebe.git"` |

Install the sibling packages you need **before** AlphaApollo, or in the same
`pip install` command. AlphaApollo's extras refer to them by name, so pip then
uses the GitHub copies instead of searching a package index for them.

## Choose an installation

| Goal | Sibling packages | AlphaApollo extras | Other inputs |
| --- | --- | --- | --- |
| Python API | `alphacore` | none | Your task and workflow config. |
| [Offline Quickstart](guides/quickstart.md) | `alphacore`, `alphacore-cli` | `cli` | None; the checkout supplies the fixture and inspector. |
| Live model inference | `alphacore`, `alphacore-cli` | `api,cli` | An OpenAI-compatible endpoint and model. |
| Scored AIME workflow | `alphacore`, `alphacore-cli`, `alphadiana[data]` | `api,cli,data` | Dataset access, a compatible endpoint, and a fresh run directory. |
| Browser Workbench | `alphacore`, `alphacore-gui` | `web` | A project/profile registry, state directory, and model binding. |
| Harness search | `alphacore`, `alphacore-cli`, `alphahebe` | `cli,optimization` (or an `alphahebe-*` extra) | The recipe's evaluation inputs. |
| FlashInfer kernel recipes | `alphacore`, `alphacore-cli`, `alphadiana[flashinfer-bench]` | `api,cli,mcp` | Linux, one CUDA GPU, Node.js, the pinned Pi runtime. See [Software](#software-flashinfer). |
| RoboDojo client | `alphacore`, `alphadiana-robotics`, `alphadiana[robotics]` | `robodojo-client` | A separately provisioned simulator and policy service. See [Robotics](#robotics). |
| CPU development | all of the above | `dev,bio` | See [CPU development and tests](#cpu-development-and-tests). |
| Learning | `alphacore`, `alphacore-cli`, `alphahebe` | `learning` | A separate Linux Python 3.12 environment. See [Learning](#learning). |

The `cli` and `dev-light` extras need AlphaCore CLI 0.2.1 or newer; `dev`,
`test` and `learning` need 0.2.2 or newer (all within the 0.2 series).

## Create an environment

Clone AlphaApollo and create a virtual environment:

```bash
git clone https://github.com/tmlr-group/AlphaApollo.git
cd AlphaApollo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Then install the profile you chose. The offline Quickstart profile is:

```bash
python -m pip install \
  "alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli"
python -m pip install -e ".[cli]"
python -m pip check
alpha-workflow --help
```

For live inference, install `-e ".[api,cli]"` instead. For other profiles,
start from the Quickstart profile above (it installs `alphacore`) and add the
sibling packages from the table, for example:

```bash
# Scored benchmarks: AlphaDiana datasets and graders
python -m pip install "alphadiana[data] @ git+https://github.com/tmlr-group/AlphaDiana.git"
python -m pip install -e ".[api,cli,data]"

# Browser Workbench
python -m pip install \
  "alphacore-gui @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/gui"
python -m pip install -e ".[web]"

# RoboDojo host client: AlphaDiana robotics contracts
python -m pip install \
  "alphadiana-robotics @ git+https://github.com/tmlr-group/AlphaDiana.git#subdirectory=extensions/robotics" \
  "alphadiana[robotics] @ git+https://github.com/tmlr-group/AlphaDiana.git"
python -m pip install -e ".[robodojo-client]"

# Harness search with AlphaHebe
python -m pip install "alphahebe @ git+https://github.com/tmlr-group/AlphaHebe.git"
python -m pip install -e ".[cli,optimization]"
```

To pin a specific revision of a sibling package, append `@<tag-or-commit>` to
its Git URL, for example `git+https://github.com/tmlr-group/AlphaCore.git@<commit>`.

The commands are provided by `alphacore-cli` (`alpha-workflow`, `alpha`, and
related tools) and `alphacore-gui` (`alpha-workbench`). Base inference imports
do not need either application. Continue with the
[Quickstart](guides/quickstart.md), or use
[local model setup](guides/environments/mac-local-development.md) for a small
local model and the [Workbench guide](guides/environments/alpha-workbench.md)
for the browser UI.

## CPU development and tests

The CPU test profile targets Python 3.10 and 3.13. The `dev` and `test` extras
request every sibling package, including AlphaDiana's Bio and Robotics
companion distributions, which live in subdirectories of the AlphaDiana
repository. Install them first:

```bash
python -m pip install \
  "alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli" \
  "alphacore-gui @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/gui" \
  "alphadiana-bio @ git+https://github.com/tmlr-group/AlphaDiana.git#subdirectory=extensions/bio" \
  "alphadiana-robotics @ git+https://github.com/tmlr-group/AlphaDiana.git#subdirectory=extensions/robotics" \
  "alphadiana[bio,data,robotics] @ git+https://github.com/tmlr-group/AlphaDiana.git" \
  "alphahebe @ git+https://github.com/tmlr-group/AlphaHebe.git"
python -m pip install -e ".[dev,bio]"
git submodule update --init --depth 1 third_party/vla-evaluation-harness
python -m pip install -e third_party/vla-evaluation-harness
python -m pip check
```

Then run the checks from the repository root:

```bash
ruff check alphaapollo install tests
ruff format --check alphaapollo install tests
python -m pytest -q -ra --ignore=tests/contracts/hebe_compatibility tests
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo install tests
git diff --check
```

For a lighter setup, `-e ".[dev-light]"` installs the CLI, GUI, pytest, ruff,
and the OpenAI client; it is enough for local-inference and workflow tests whose
optional dependencies it satisfies. Use `-ra` to see skipped tests: a passing
CPU suite does not exercise real simulators, live models, GPU training, or
containers. Node.js 24 is needed for browser and external-agent bridge tests.
Run the CPU Learning contract checks separately on Linux with Python 3.12, and
the Robotics boundary checks with Python 3.11.

Current source requires Core >=0.1.5. For the separate exact local candidate
selection, run `python install/prepare_source_providers.py --help` from a complete
checkout before `install/setup.sh`. The helper validates five provider wheels
and exports hash constraints; it does not approve the candidate. Historical
approved artifact files retain an older Core for reproduction and do not satisfy
the current source requirement.

`install/setup.sh` creates a virtual environment from a local directory of
sibling-package wheels and runs `pip check` plus an import check; see
[`install/README.md`](../install/README.md).

### Wheel check

`scripts/check_wheel.py` builds AlphaApollo, installs it into a fresh
environment with local AlphaCore wheels, runs the offline workflow, and checks
that base API imports work without the CLI, GUI, OpenAI, AlphaDiana, or
AlphaHebe. Build the sibling wheels from GitHub source first:

```bash
python -m pip wheel --no-deps -w wheels \
  "alphacore @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli"
python scripts/check_wheel.py \
  --core-wheel wheels/alphacore-*.whl --cli-wheel wheels/alphacore_cli-*.whl
# Add --web --gui-wheel <alphacore_gui wheel> to check the installed Workbench.
```

## Learning

Use a separate Linux Python 3.12 environment for training and the CPU Learning
contract checks. The `learning` extra requires `alphahebe` and
`alphacore-cli[training]` 0.2.2 or later:

```bash
python -m pip install \
  "alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli[training] @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli" \
  "alphahebe @ git+https://github.com/tmlr-group/AlphaHebe.git"
python -m pip install -e ".[learning]"
```

The training runtime uses the official verl v0.9.1 release pinned by AlphaHebe
(`1876b06d0a3e4e71e06230be10af14492ca8a75b` from
`https://github.com/verl-project/verl.git`); install verl through AlphaHebe's
dependency setup. GPU rollout engines such as vLLM or SGLang follow verl's
platform-specific installation guide and are imported only on the Learning path.

Respect verl's Transformers bound (`>=5.5.3,!=5.6.0,<5.11`). A compatible CUDA
profile is Torch 2.10.0, vLLM 0.19.1, Transformers 5.10.2, tokenizers 0.22.2,
PEFT 0.18.1, and NumPy 2.2.6. FlashAttention must be built for that Torch/CUDA
ABI. Run `python -m pip check` and the actual trainer imports; an editable
install alone is not a runtime check. The native HF exporter can label FP32
tensors as BF16, so validate the reload dtype of full-weight checkpoints against
the saved tensors (AlphaHebe does this at its export boundary).

The CPU Learning checks cover the AlphaHebe contracts for offline DPO and the
generic HF rollout worker. They do not exercise GPU kernels, distributed
training, or checkpoints.

## Software (FlashInfer)

The [FlashInfer recipes](../examples/software/flashinfer_bench/README.md) need a
Linux CUDA environment. Install the sibling packages first, then AlphaApollo:

```bash
python -m pip install \
  "alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli[evaluation] @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli" \
  "alphadiana[flashinfer-bench] @ git+https://github.com/tmlr-group/AlphaDiana.git"
python -m pip install -e ".[api,cli,mcp]"
npm ci --prefix alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime
python examples/software/flashinfer_bench/skills/registry.py /absolute/path/to/skills
python -m pip check
```

The `flashinfer-bench` extra installs Torch, Triton and FlashInfer and pins
upstream FlashInfer-Bench by Git commit (keep that VCS metadata; Diana checks it).
Nsight Compute (`ncu`) is needed only for Apollo's profiling tools and requires
GPU performance-counter access. Then follow the recipe's operator inputs.

## Robotics

RoboDojo is the primary robotics target. Keep three Python environments
separate: the AlphaApollo client (`robodojo-client` extra, plus `openpi-client`
for VLA recipes, installed in the same `pip install` command because it pins
`numpy<2`), the RoboDojo/Isaac Sim worker environment, and the OpenPI
policy server environment. See the [RoboDojo guide](../examples/robotics/ROBODOJO.md)
and the [robotics documentation](domains/robotics/README.md) for pinned
revisions, dataset preparation, and launch commands.
