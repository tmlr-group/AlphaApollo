# VLABench integration validation — 2026-10-19

Manual validation ran on a Linux RTX 3090 server, using an isolated copy of this
workspace on `main` base `69134066afb8f4d16790a2f2cf25971933e6a9cf`. No tests ran
on the Windows workstation. [The machine-readable record](validation.json)
identifies the tested Python source by SHA-256, with line endings normalized to LF.
The PR description records the corresponding final commit.

## Environment

- Existing harness-derived VLABench image:
  `sha256:cc2d01f5c52de80c4a8197519542ebc32539dcbeda96cd0c9356282c45e304f2`.
- Python 3.10.21, pytest 8.3.5, Ruff 0.15.6. Pytest/Ruff came from the existing
  offline validation tools; simulator and client dependencies came from the
  already provisioned image/runtime. This was not a fresh `.[dev,bio]` install.
- GPU smoke: RTX 3090, NVIDIA driver 535.161.07, EGL, MuJoCo 3.2.2. CPU tests
  hid the GPUs; test containers had networking disabled. No proxy downloads.
- Native VLABench and harness source checkouts were preserved. The image's
  source aliases and pinned upstream recipe were used for contract checks.

## Results

| Check | Result |
| --- | --- |
| Focused VLABench, OpenPI transport and installation contracts | 126 passed, 1 skipped |
| Expanded Robotics regression | 1689 passed, 31 skipped, 4 existing Pillow deprecation warnings |
| Ruff check, entire `alphaapollo requirements tests` | Passed |
| Ruff format, 41 changed Python files | Passed |
| Ruff format, entire `alphaapollo requirements tests` | Four unchanged main-branch files need formatting; listed below |
| `python -m compileall -q alphaapollo requirements tests` | Passed |
| `python -m alphaapollo._schema_export` | Passed; adjacent schema artifacts unchanged |
| Real VLABench GPU smoke | Passed: pinned checkout, configured reset, one IK/action step, three camera artifacts and cleanup |
| Published result reconciliation | 1,050 CSV rows and 20 multi-seed job summaries agree with JSON counts/rates/SD; 500 diagnostic pairs and 50 fixed-cache pairs reconciled |
| Source snapshot audit | 1,508 uploaded files matched their manifest before final documentation packaging |
| `git diff --check` | Passed in the local source workspace |

The expanded suite includes the focused cases; do not add their counts together.
The four pre-existing formatting failures, byte-for-byte unchanged from the base
after newline normalization, are:

- `alphaapollo/common/execution/robotics/backends/robodojo/capture.py`
- `tests/common/execution/robotics/test_robodojo_capture.py`
- `tests/common/execution/robotics/test_robodojo_worker.py`
- `tests/workflows/test_robodojo_evaluation.py`

The 31 skips are 8 gated LIBERO protocol checks, 16 gated LIBERO-Pro checks,
1 CALVIN enumeration without its initialized sources, 1 live Agent/model probe,
2 gated LIBERO/MCP action checks, 2 gated LIBERO Workflow checks and 1 `tomllib`
metadata check unavailable on Python 3.10. The latter is the focused suite's
single skip as well.

## Commands

Commands ran from the server source snapshot. Output filenames and storage
locations are omitted; `changed-python-files.txt` denotes the 41-file list in
the JSON record.

```bash
python -m pytest -q -ra \
  tests/common/execution/robotics/test_harness_session.py \
  tests/common/execution/robotics/test_vlabench_harness.py \
  tests/common/execution/robotics/test_vlabench_observation.py \
  tests/common/generation/vla/test_vlabench_openpi.py \
  tests/common/generation/vla/test_openpi.py \
  tests/data_preprocess/robotics/test_prepare_vlabench.py \
  tests/reasoning/robotics/test_vlabench_evidence.py \
  tests/workflows/test_vlabench_evaluation.py \
  tests/installation/test_robotics_install.py

python -m pytest -q -ra \
  tests/common/execution/robotics tests/common/execution/tools/robotics \
  tests/common/environment/test_robot_projection.py \
  tests/common/environment/test_robot_environment.py \
  tests/common/environment/test_direct_pose_feedback.py \
  tests/common/generation/vla tests/data_preprocess/robotics tests/reasoning/robotics \
  tests/workflows/test_vlabench_evaluation.py tests/workflows/test_robotics*.py \
  tests/workflows/test_robocasa_evaluation.py tests/workflows/test_robodojo*.py \
  tests/workflows/resources/test_robotics_resolution.py \
  tests/installation/test_robotics_install.py

python -m ruff check alphaapollo requirements tests
python -m ruff format --check alphaapollo requirements tests
xargs python -m ruff check < changed-python-files.txt
xargs python -m ruff format --check < changed-python-files.txt
python -m compileall -q alphaapollo requirements tests
python -m alphaapollo._schema_export

python requirements/robotics-vlabench/verify.py \
  --smoke --artifacts "$SMOKE_ARTIFACTS"
```

## Scope and remaining checks

The CLI contract test prepares 500 configured episodes and executes the public
Robotics CLI with the real harness subclass plus constructed physics/policy.
The GPU smoke uses real physics but performs no model inference. Historical
real-model results are published [separately](results/README.md); they are not
claimed as new success-rate runs of this PR's main-branch adaptation.

Not run in this validation: a fresh container build, the full repository CPU
suite including Bio/Math/Learning/browser domains, the Python 3.13 matrix,
real LIBERO/Pro/Agent services, or another 500-episode model evaluation.
These require separate environments/services and are outside this scoped
server regression. CI results must be read from the PR rather than inferred
from these manual checks.
