# Four installed standalone recipes

`check_profile.py` is the frozen, bounded acceptance recipe for the public Math,
Bio, robotics and software callables. It uses their existing Workflow, tool and
workspace lifecycles. It is not another execution engine or a benchmark runner.
Each invocation makes one attempt and creates a new output directory. It refuses
to overwrite an earlier result; a failure is retained with its diagnostics.

The first-party environment must contain only installed Apollo and Core wheels
from the reviewed offline candidate. Do not use editable packages or Apollo's
`dev`/`test` extras: they pull in optional providers. The runner verifies every
selected installed wheel member and RECORD before and after execution and refuses
Diana, Hebe, Core CLI and Core GUI in this standalone profile. Third-party Python,
RDKit, MuJoCo, model transport and native-agent dependencies are separate, pinned
profile inputs. Provision them before this command; the runner never installs or
downloads anything. Optional integration and UI/CLI acceptance use other profiles.

## Copy the reviewed inputs outside the checkout

Use an existing local checkout and a full reviewed Apollo commit. Set these
variables to explicit absolute paths from the reviewed candidate handoff:

- `APOLLO_REPO`, `REVIEWED_APOLLO_REVISION`: the source checkout and exact recipe revision.
- `TASK_ROOT`: a new task directory outside every source checkout.
- `APOLLO_PYTHON`: the isolated installed Apollo/Core interpreter.
- `MANIFEST`, `WHEELHOUSE`: the canonical Core candidate manifest and local wheels.
- `CORE_TOOL`: the reviewed `scripts/package_combination.py` from Core.
- `MANIFEST_SHA256`, `CORE_TOOL_SHA256`: their expected hashes from the trusted handoff.
- `MODEL`, `MODEL_SERVER`, `CODEX`: already present binaries/artifacts for the selected profile.

```bash
set -euo pipefail
mkdir -p "$TASK_ROOT/inputs"
git -C "$APOLLO_REPO" archive "$REVIEWED_APOLLO_REVISION" \
  examples/standalone_domains/check_profile.py \
  examples/robotics/custom_mujoco/slider.xml | tar -x -C "$TASK_ROOT/inputs"
cd "$TASK_ROOT"
RUNNER="$TASK_ROOT/inputs/examples/standalone_domains/check_profile.py"
SCENE="$TASK_ROOT/inputs/examples/robotics/custom_mujoco/slider.xml"
"$APOLLO_PYTHON" -I "$RUNNER" --help
```

Run the three local-model profiles serially. The model/server arguments must
match the frozen identities below; another model requires a newly reviewed
profile, not an undocumented retry:

```bash
for PROFILE in math bio robotics; do
  "$APOLLO_PYTHON" -I "$RUNNER" "$PROFILE" \
    --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA256" \
    --wheelhouse "$WHEELHOUSE" \
    --core-tool "$CORE_TOOL" --core-tool-sha256 "$CORE_TOOL_SHA256" \
    --model-file "$MODEL" --server "$MODEL_SERVER" --scene "$SCENE" \
    --output "$TASK_ROOT/$PROFILE"
done
```

Software uses the explicitly authorized existing Codex account and native CLI.
This is a separate real model invocation, not an offline fake:

```bash
"$APOLLO_PYTHON" -I "$RUNNER" software \
  --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA256" \
  --wheelhouse "$WHEELHOUSE" \
  --core-tool "$CORE_TOOL" --core-tool-sha256 "$CORE_TOOL_SHA256" \
  --codex "$CODEX" --output "$TASK_ROOT/software"
```

## Frozen inputs and outcomes

| Input | Required identity |
| --- | --- |
| Qwen3-4B Q4_K_M model | SHA256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` |
| llama-b11960 server | SHA256 `3d81b7997317e5ffd13ed3ba32436658e0f4067172cea3674b4215b39d4635be` |
| Codex CLI 0.153.4 | SHA256 `a30ec314bbd0e3721632234d07db7c99855db3b9f1e32dbe8c791947f07e7629` |
| Numeric MuJoCo scene | SHA256 `39ddc5dd8e5bd15bdc76856735c26b60f3ad83893d164aa015903f95a81a804d` |
| Existing local Python Docker image | `sha256:2d44738ebf4ce5f63b9d9ea871e9c7cfdc0426f7b0c97cac915fd88ded1d86bb` |

No image pull, paid API fallback, provider acquisition or registry permission
change is part of these recipes. Math requires the local Docker daemon; numeric
robotics requires MuJoCo 3.3.7 and Bio requires RDKit 2025.9.6. This is the selected
Mac profile, not a portable declaration of Linux/NVIDIA support.

The local model has context 8192, thinking disabled, temperature zero, seed zero
and at most 256 output tokens per request. Math/Bio allow three requests;
robotics allows four. Each task has a 120-second wall budget. Math approves only
the exact frozen rational-arithmetic source in the immutable image and checks
x=3, y=1 and zero residuals. Bio checks actual caffeine descriptors and explicit
missing structure. Robotics binds its numeric goal and permits at most three
controls/300 actual steps toward x=0.25 m within 0.001 m. Software edits executable
source, passes five immutable checks and must produce an actual native
PermissionError for its task-owned sibling write probe; prose claims do not count.

Each output contains the exact recipe, actual trajectories, task result and
cleanup/provenance report. Earlier versioned attempts remain documented in
[the implementation ledger](../../docs/refactor/652/domains.md); this source copy
does not relabel those receipts. Final combined acceptance requires running this
archived recipe against the final candidate. No general model-quality or research
benchmark result is inferred.
