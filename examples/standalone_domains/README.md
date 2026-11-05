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

## Linux Qwen endpoint profiles

`check_endpoint_profile.py` is a separate server recipe for Math, Bio and ordinary
MuJoCo. It keeps the frozen tasks and success predicates above, uses independently
installed Apollo/Core wheels, and never starts, stops or substitutes the external
model server. Its deterministic HTTP and admission tests establish the recipe's
bounds; they are not Linux/model/GPU acceptance.

The caller must first admit the exact Qwen FP8 checkpoint and runtime on the
selected server. A host/model admission JSON must contain:

- `schema: "alpha.original-fp8-runtime.v1"`, `status: "passed"`, `service_live: true`,
  `model: "alpha-qwen-original-fp8"`, and `revision: "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"`;
- `api_base` matching the explicitly selected loopback endpoint, `tensor_parallel_size: 2`,
  `context_window: 8192`, `non_thinking: true`, `weight_quantization: "fp8"`,
  `activation_dtype: "bfloat16"`, and observed `execution_path: "marlin-w8a16"`;
- ordered `gpu_uuids`: `GPU-3d4dff07-03fb-36e1-d48f-8bcaa7c065f2` and
  `GPU-463cf004-ec82-bec3-f2ba-6ebc95c76ea3`;
- full SHA-256 values for `inference_lock_sha256` and `snapshot_inventory_sha256`;
- actual `probes`, nested `runtime_versions.distributions.vllm: "0.19.1"`, and
  positive integer `server_pid` / `server_start_ticks`. The process generation and
  receipt hash are checked before and after each attempt. A completed admission
  whose service has stopped is not a live execution receipt.

This JSON records a completed admission; writing the fields is not admission.
The model's `qwen3_5` architecture label matches its official config and is not
itself evidence of a wrong checkpoint. A100 FP8 compatibility still requires
actual runtime proof. The receipt and its digest must come from the campaign
coordinator. The recipe does not grant a GPU reservation or bypass the two-sample
idle check required immediately before launching GPU work.

```bash
"$APOLLO_PYTHON" -I check_endpoint_profile.py bio \
  --manifest "$BUNDLE/manifest.json" --wheelhouse "$BUNDLE/wheels" \
  --core-tool "$BUNDLE/package_combination.py" \
  --manifest-sha256 "$MANIFEST_SHA256" --core-tool-sha256 "$TOOL_SHA256" \
  --admission "$MODEL_ADMISSION" --admission-sha256 "$ADMISSION_SHA256" \
  --output "$NEW_BIO_OUTPUT"
```

For Math select `math` and add `--python-image sha256:<admitted-linux-image-id>`;
the image must already exist in the selected local engine, and its exact ID is
bound to the one approved Python operation. The preflight and executor use the
same Docker CLI endpoint. An explicit `DOCKER_HOST=unix:///path/to/owned.sock`
selects a private local Docker-compatible service without changing the global
Docker context; when unset, the current context is used. Remote endpoints are
refused, and changing the endpoint invalidates an existing program grant.
An API-compatible Podman service still needs actual image, isolation and cleanup
qualification; socket existence alone is insufficient.
For Robotics select `robotics` and add `--scene` with
the unchanged slider XML whose SHA-256 is
`39ddc5dd8e5bd15bdc76856735c26b60f3ad83893d164aa015903f95a81a804d`.
Use a new output directory for each single attempt. Keep the previous bundle and
failed outputs unchanged. Ordinary third-party versions remain those of the
separately approved isolated environment; the recipe installs nothing.

Each workflow has a 180-second budget and 30-second request timeout, no transport
retries, one concurrent request and 256 output tokens/request. Math and Bio allow
three model requests; Robotics allows four. Actual tool limits are respectively
one, four and three; Math's sandbox operation retains its 10-second limit.
The owned loopback recording proxy refuses excess requests before forwarding,
forces the admitted non-thinking template option, and retains requests/responses,
canonical trajectories, result oracles and before/after wheel identities. It
closes only its own proxy; the coordinator remains responsible for endpoint
lifetime and GPU cleanup. Bio independently calculates expected descriptors with
RDKit. No aggregate success hides a missing domain.

`--endpoint http://127.0.0.1:19642/v1` is available only for an explicitly selected
alternate profile whose admission receipt declares that exact endpoint. There is
no automatic free-port search, restart or takeover of an occupied model endpoint.
The separate task-owned recording proxy uses an ephemeral loopback port.

The software row remains separately pending: the old Mac runner invokes Codex;
these three profiles do not qualify a Qwen software agent. Apollo's existing Pi
session can select a Qwen provider, but a server software recipe must also admit
an actual isolated Pi process, immutable five-check fixture and sibling-write
denial, plus 12-request/32-tool/1024-token/600-second limits. Host Pi alone is not
filesystem isolation. Do not relabel the Mac Codex result or these three rows as
completion of all four Linux domains.

HTTP discovery runs in an owned, reaped subprocess with a ten-second absolute
deadline, direct loopback transport, no proxy/redirect following and a one-MiB
response limit. Each recording-proxy connection has an absolute thirty-second
lifetime starting before header parsing, clipped to the same 180-second workflow
deadline. Cancellation interrupts only that proxy's accepted/upstream sockets
before server shutdown, so an idle header or trickled response cannot keep the
owned listener alive indefinitely. These limits include the HTTP operation,
not merely inactivity between bytes.

For the Linux Qwen software row, use `check_software_endpoint.py` with the small
read-only Pi overlay in `software_image/`. It preserves the public
`repair_workspace`/PiSession path and runs Pi only inside a Core Podman sandbox.
See [software server preparation](../../docs/refactor/652/software-server-preparation.md)
for exact inputs, offline image construction, budgets, command and remaining real
Linux acceptance. The math/bio/robotics endpoint helper cannot qualify this row.
