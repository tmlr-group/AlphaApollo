# Local model controls and durable chats

Open **Local models & storage** in the sidebar, or click the model status below
the composer. Choose a registered model, load/unload it, or change its prompt
cache and idle settings. Managing a model does not switch an existing chat's
profile. Select the appropriate profile when starting a new chat.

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
| Unloaded | No owned process is running and the port is free. Load before sending. |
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
