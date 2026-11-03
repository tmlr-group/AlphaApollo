# Local model controls and durable chats

> Current refactor setup: this guide retains earlier measurements and command
> records. Use the approved private wheels and profiles in [INSTALL.md](../../INSTALL.md)
> for the current version. The installer now requires `--alpha-wheelhouse
> "$ALPHA_WHEELHOUSE"` (or explicit `--alpha-wheel` inputs). Frontend commands
> target `"$ALPHA_CORE_GUI_SOURCE/frontend"`, where `ALPHA_CORE_GUI_SOURCE` is the
> reviewed `AlphaCore/apps/gui` checkout; see [frontend ownership](../../frontend/README.md).
> Every current `check_wheel.py` invocation requires `--core-wheel "$CORE_WHEEL"
> --cli-wheel "$CLI_WHEEL"`; `--web` also requires `--gui-wheel "$GUI_WHEEL"`.
> Historical command tables below are preserved as evidence, not current
> installation instructions.

Open **Local models & storage** in the sidebar, or click the model status below
the composer. Choose a registered model, load/unload it, or change its prompt
cache and idle settings. Managing a model does not switch an existing chat's
profile. Select the appropriate profile when starting a new chat.

Sending a message automatically loads an unloaded managed model, shows
**Loading before sending…**, and continues once it is ready. This also applies
to **Send pending message**. Saving held input alone does not load anything.
The GUI only retries an explicit pre-admission `model_not_ready` rejection and
reuses the same request identity; an ambiguous network failure is not retried.
Loading is attempted once, with a two-minute readiness deadline. A load failure
retains the draft/pending input. Changing the chat or draft while loading stops
automatic dispatch; it does not claim to cancel the backend's loading operation.
External services and unloading operations are left untouched. Direct API
clients retain the explicit load/admission contract.

Defaults are **512 MiB prompt cache** and **300 seconds idle**. Cache accepts
0–2,048 MiB (0 disables it). Idle accepts 0 or 5–3,600 seconds (0 disables sleep).
**Apply and restart model** restarts a loaded server; applying to an unloaded
model saves its next-start settings. Choices persist separately for each model.
Context, decoding and tool permissions remain defined by the existing profile.

## Status and memory

| Status | Evidence and behavior |
| --- | --- |
| Loaded | Owned process reports the expected model path, alias, context, slot count and build; `is_sleeping` is false. |
| Sleeping | Same process reports `is_sleeping: true`. llama.cpp unloads weights and context; inference wakes it. Explicit Load uses empty tokenization, not a generated answer. |
| Loading / unloading | Lifecycle action is in progress; duplicate actions and new task admission are held. |
| Unloaded | No owned process is running and the port is free. The GUI loads on the next sent message, or use Load explicitly. |
| Externally managed | Another process occupies the port; Apollo never adopts its PID or stops/reconfigures it. |
| Status unavailable | Readiness could not be established. Stale observations are not shown as current readiness. |

Polling uses `/props` every two seconds, which neither wakes the model nor resets
its idle timer. `/slots` is not used. This is the existing llama.cpp single-model
server, not the router's `/models/load` API. See the pinned official
[sleep contract](https://github.com/ggml-org/llama.cpp/blob/8642541b2/tools/server/README.md#sleeping-on-idle)
and [wake implementation](https://github.com/ggml-org/llama.cpp/blob/8642541b2/tools/server/server-context.cpp).

The cap controls the prompt cache, **not total process/GPU memory**. Weights,
KV cache, compute buffers and macOS file cache are separate. Requested GPU layers
are not proof of acceleration; inspect the startup log. Per-process RSS is not
exact physical unified-memory consumption. macOS may retain reclaimable file-cache
pages after unloading. No memory sandbox or global resource scheduler is claimed.

## Register existing models

Keep the operator registry and absolute paths outside Git. Its version-1 format
now optionally accepts `models`; link existing profiles with `model_id`:

```json
{
  "version": 1,
  "models": [{
    "id": "qwen3-4b",
    "name": "Qwen3 4B · Q4_K_M",
    "executable": "/absolute/path/to/llama-server",
    "threads": 4,
    "gpu_layers": 99,
    "settings": {"cache_mib": 512, "idle_seconds": 300}
  }],
  "projects": [{
    "id": "playground",
    "name": "Alpha local playground",
    "runs": [],
    "profiles": [{
      "id": "read",
      "name": "Qwen3 4B · Read and calculate",
      "model_id": "qwen3-4b",
      "recipe": "/absolute/path/to/qwen3_4b_readonly.yaml",
      "workspace_manifest": "/absolute/path/to/workspace.json",
      "artifact_path": "/absolute/path/to/Qwen3-4B-Q4_K_M.gguf"
    }]
  }]
}
```

Existing optional `python` declarations still work. Profiles sharing a managed
model must agree on artifact, endpoint, context, sampling and request timeout.
Each model needs a distinct `http://127.0.0.1:<port>/v1` endpoint and one backend
slot. Add another descriptor/profile for an already downloaded model such as
Qwen2.5 0.5B. The panel does not download weights. Unmanaged profiles and old
registries retain their previous behavior.

The manager verifies model checksum and backend executable before launch. Its
argv includes cache/idle settings, loopback binding, offline operation, no context
shift, Jinja and non-thinking mode. Profile sampling supplies temperature, top-p,
seed and output budget; server-side top-k=20, min-p=0 and presence penalty=1.5
match the verified Qwen3 setup. Inherited backend overrides, including
`LLAMA_ARG_RPC`, template and API-key options, are excluded. Browser requests
accept only registered IDs and the two bounded integers, never paths or argv.

Changes and unload are refused while a Workbench task or surviving worker holds
the execution lease. This controls this Workbench instance, not independent
clients of the same endpoint. Explicit unload waits for its owned process to
exit. An inference HTTP timeout alone still does not prove backend cancellation.
Graceful Workbench shutdown stops owned model processes. A crash may leave a
process behind; a restarted Workbench treats that occupied port as external and
never uses saved PIDs as ownership evidence.

`tasks/.models/<id>/serving-<digest>.json` is immutable serving configuration;
`launch.json` and `server.log` describe starts and observations. Accepted tasks
also record a `model_service` observation in `request.json`. Identical reloads
reuse serving identity; changed settings create another manifest. Historical
records remain untouched. These records are local provenance, not remote
attestation of loaded weights.

## Durable storage and migration

macOS CLI defaults are now:

```text
~/Library/Application Support/AlphaApollo/registry.json
~/Library/Application Support/AlphaApollo/tasks/
```

Other systems use `$XDG_STATE_HOME/AlphaApollo`, or `~/.local/state/AlphaApollo`.
Explicit `--registry` and `--state` still work. The GUI displays the actual
directory and distinguishes temporary storage. There is no automatic Git
publication or cloud upload. Browser drafts/preferences remain in localStorage;
retain the same hostname and port during migration.

Stop Workbench and wait for its worker to exit, then run:

```sh
python -I -m alphaapollo.workbench.migrate \
  --source "$OLD_STATE" \
  --destination "$HOME/Library/Application Support/AlphaApollo/tasks"
```

Migration locks service and execution ownership, rejects symlinks/unreadable
paths, checks disk, copies every record including hidden chats/memory, and
verifies size/SHA256 before publication. Files/directories are owner-only. The
source remains a backup with a relocation marker; starting it again is refused.
A failure between publishing and marking the source leaves the destination
unavailable for service. Rerun the same command to verify and finalize it.
Finished migrations never overwrite subsequent destination chats. Preserve both
copies if verification fails; do not remove markers to run divergent histories.

Move the *live* registry, workspace and manifests out of tmp too. Materialize
fully composed recipes or preserve their Hydra dependencies; a YAML wrapper
alone is insufficient. Keep weights in their existing external cache. Use a
persistent virtual environment and installed wheel for daily operation. Never
rewrite historical request paths: they describe the original execution.

An upgrade or relocation changes strict chat identity. For a settled old chat,
open **Chat details → After an app upgrade or storage move → Use current setup**.
This pins the old request/trajectory, verifies unchanged model/artifact, workspace
file hashes, decoding, tools and Python image, and records the current application,
interpreter and manifest. No code executes and no permission expands. The worker
revalidates before inference. Remove a held input first; its composer draft is
retained. Branches require their own explicit setup acceptance. A pending
read-to-Python transition cannot be combined with an upgrade; start a new Python
chat or complete that transition under its original setup.

Start on the previous origin:

```sh
python -I -m alphaapollo.workbench --port 8791
```

## Repeatable validation

Offline checks require no model server or download:

```sh
python scripts/check_dev.py
python -m pytest -q tests/workbench/test_models.py \
  tests/workbench/test_migrate.py tests/workbench/test_setup_transition.py
cd frontend && pnpm check && pnpm test
```

Use a separate registry with **unused ports** and fresh evidence directory for
real acceptance. Reuse existing artifacts and composed public recipes. The
checker performs three real Apollo runs per model, idle sleep, non-waking polls,
explicit wake, inference wake, settings restart, stable-identity reload, busy
refusal and final owned-process cleanup:

```sh
python scripts/check_model_lifecycle.py \
  --registry "$TEST_REGISTRY" --output "$EVIDENCE/live"
python scripts/check_wheel.py --web --constraints "$CONSTRAINTS"
# Copy the checker and standalone recipes outside all checkouts, then:
"$WHEEL_PYTHON" -I "$EVIDENCE/check_model_lifecycle.py" \
  --registry "$STANDALONE_TEST_REGISTRY" --output "$EVIDENCE/wheel-live"
```

Summaries, trajectories, identities, backend logs and migration receipts remain
outside Git. The real checker uses the production adapter and TaskService
worker. Empty tokenization only wakes the model. Controlled backend/browser
fixtures are reported separately from live evidence.

## Validated Mac mini deployment (2026-11-02)

Manual acceptance used application commit `4a79d859` on an Apple M4 Mac mini
with 16 GiB memory, native arm64 Python 3.14.6 and macOS 26.5.2 (25F84).
The existing llama.cpp `b11960-8642541b2` binary and official Qwen artifacts
were reused. Startup logs confirmed Metal on the Apple M4; no model was
downloaded for this change. This is a functional lifecycle check, not a general
performance benchmark.

| Check | Observed result |
| --- | --- |
| `python scripts/check_dev.py` | 531 passed; 56.57 seconds overall. Includes focused lifecycle, migration and setup-transition tests. |
| `cd frontend && pnpm check && pnpm test` | Static checks passed; 43 browser tests passed in 58.3 seconds. |
| `python scripts/check_wheel.py --web --constraints "$CONSTRAINTS"` | Clean wheel imports, CLI, resources, fake workflow, GUI assets, base-only isolation and dependency consistency passed outside the checkout. |
| Standalone lifecycle checker with installed wheel | Six real Apollo tasks completed in 55.78 seconds across both models; no transport/runner errors or output truncation. All test-owned model processes stopped. |
| Real in-app browser against a disposable wheel GUI | Load, sleep, explicit wake, cache/idle restart, unload and two real chat turns passed. Explicit setup acceptance preserved the first turn while continuing with changed cache settings. |
| Durable deployment | 189 files / 1,209,707 bytes verified; all seven conversations and 15 completed tasks retained. Original state remains a backup. |

The tested wheel was `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA256
`c0cb933b9fb10a4bb2648193f51d86c63dc63a8c05f84dcdedbf2eba95e91b5d`.
Its build manifest records a clean `4a79d859` source tree. The subsequent
documentation-only commit does not change that application code. The wheel
checker and recipes were copied outside all checkouts; the real worker imported
Apollo from that wheel environment's `site-packages`. Daily operation uses the
same wheel in a persistent user-level environment with `pip check` passing.

Both models used Q4_K_M quantization, one backend slot, sequential Apollo
requests and a 256-token output budget. The lifecycle test started with a
128 MiB prompt cache and five-second idle interval, then restarted with
256 MiB and sleep disabled. It verified stable identity on identical reload,
changed identity after settings changes, busy refusal, non-waking status
polling and inference waking a sleeping backend.

| Model | Artifact revision / SHA256 | Real answers to `2 + 3`, `READY`, `LOCAL` |
| --- | --- | --- |
| Qwen2.5 0.5B Instruct | `9217f5db79a29953eb74d5343926648285ec7e67` / `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` | `4` (incorrect), `READY`, `LOCAL` |
| Qwen3 4B | `bc640142c66e1fdd12af0bd68f40445458f3869b` / `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` | `The result of 2 + 3 is 5.` (correct value, violates number-only format), `READY`, `LOCAL` |

These answer/format failures are model-quality failures; successful execution
does not imply a correct answer. Real GUI turns returned `GUI READY` and
`CONTINUED`. Warm-filesystem startup to readiness took 0.82 seconds for 0.5B
and 1.94 seconds for 4B. Sampled process RSS fell from 643,104 to 147,744 KiB
and from 3,130,976 to 120,496 KiB respectively after sleep. These observations
are neither a cold-start benchmark nor exact physical-memory savings.

The live installation keeps 4B available with 512 MiB cache and a five-minute
idle interval; 0.5B is separately selectable and initially unloaded. Those
conservative defaults balance repeat use and idle release; this change does not
claim they maximize throughput. Test services were stopped; the requested
daily-use GUI remains on its original loopback origin.

Full CPU, learning, robotics and paid-provider suites were not run because this
change concerns the optional local workbench. Browser failure cases use
controlled fixtures, not disruption of user services. Raw trajectories, logs,
hash inventories and machine paths stay outside Git; only this sanitized
summary is published.

### Send-triggered loading follow-up

Application commit `0631f7ca` adds automatic GUI loading on a definite
pre-admission rejection. Validation passed: 531 fast tests (56.50 seconds
overall), frontend static checks and 53 browser tests (1.2 minutes). Coverage
includes new chats, follow-ups, held/pending inputs, busy admission, failed loads,
timeout, navigation/draft changes, sleeping/external models and lost-ACK identity.

The clean wheel check passed again. Wheel SHA256:
`0cd5c43fc00d19deac0baab3b3a26914708c5c700617c151fef20f9721ba6e91`.
A disposable GUI running that installed wheel automatically loaded the real
Qwen3 4B model, returned `AUTO READY`, then returned `AUTO AGAIN` in the same
chat after explicit unload and automatic reload. Each turn recorded one
pre-admission rejection, one load action and one successful Apply with the same
input ID. The first acceptance harness checked the previous turn's completed
status too early; after waiting for the new task identity, the full check passed.
Both original real runs had also completed successfully. Test services were
stopped. The persistent daily GUI was updated with this tested wheel.
