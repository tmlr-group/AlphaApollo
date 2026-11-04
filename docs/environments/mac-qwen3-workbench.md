# Explicit Qwen3-4B workbench profile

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

This is an explicitly approved, optional follow-up to the 0.5B foundation.
It does not change the original model, server, recipes, or their historical
acceptance results. Use the existing development environment and llama.cpp
b11960 (commit `8642541b2`). No new backend or dependencies are required.

## Artifact and serving configuration

Use the official [Qwen publisher artifact](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf):

- Source: `Qwen/Qwen3-4B-GGUF`.
- Revision: `bc640142c66e1fdd12af0bd68f40445458f3869b`.
- File: `Qwen3-4B-Q4_K_M.gguf`, 2,497,280,256 bytes.
- SHA256: `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`.
- Quantization: Q4_K_M; served identifier: `qwen3-4b`.

Set `MODEL_FILE`, `LLAMA_SERVER`, and `EVIDENCE` to operator-owned paths outside
Git. Reuse existing bytes after checking `shasum -a 256 "$MODEL_FILE"`. If absent,
download the pinned artifact from the publisher link above after checking disk
and memory availability. Never add weights or raw machine reports to Git.

```sh
"$LLAMA_SERVER" --model "$MODEL_FILE" --alias qwen3-4b \
  --host 127.0.0.1 --port 8081 --ctx-size 4096 --parallel 1 \
  --n-gpu-layers 99 --threads 4 --jinja --reasoning off \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --predict 256 --seed 0 --timeout 60 --no-context-shift --offline \
  --no-webui --verbosity 4 > "$EVIDENCE/server.log" 2>&1 &
MODEL_PID=$!
curl --fail http://127.0.0.1:8081/health
curl --fail http://127.0.0.1:8081/props > "$EVIDENCE/server-props.json"
```

Wait for a successful health response before launching Apollo. Record the PID,
exact argv, backend version, startup-to-ready duration, and observed offload in
the existing server-manifest format from the
[local profile guide](mac-local-profiles.md). The manifest is local operator
evidence; it is not a server attestation. Inspect `/props` and the actual startup
log. A requested GPU layer count alone does not prove acceleration.

The [Qwen non-thinking guidance](https://huggingface.co/Qwen/Qwen3-4B-GGUF)
supplies sampling defaults. In the pinned backend,
[`--reasoning off`](https://github.com/ggml-org/llama.cpp/blob/8642541b2/common/arg.cpp)
disables thinking in the embedded chat template. `--reasoning-format none` alone
does not. Preserve the embedded template; record its hash from `/props` locally.

## Select the profile in the existing registry

Use `examples/local_inference/qwen3_4b_readonly.yaml` for read-only tools and
conversations, or `qwen3_4b_scoped.yaml` for approved edit/test. Both inherit the
existing tool grants and resource bounds. `qwen3_4b_model.yaml` is a runtime
overlay, not a standalone workflow. The wrappers compose the existing base
recipe first and the model overlay second.

Create a fresh public fixture with either command:

```sh
python examples/local_inference/prepare_workspace.py "$EVIDENCE/read" --filtered-csv
python examples/local_inference/prepare_edit_workspace.py "$EVIDENCE/edit"
```

Register each recipe using the existing project registry fields: `id`, `name`,
`recipe`, `workspace_manifest`, `artifact_path`, and `server_manifest`. Point
`workspace_manifest` to the fixture's `workspace.json`. Keep the independent
`acceptance.json` outside the registered workspace and model input.

```sh
python -I -m alphaapollo.workbench --registry "$EVIDENCE/registry.json" \
  --state "$EVIDENCE/tasks" --port 8791
```

Open `http://127.0.0.1:8791`. Select the profile and submit the public fixture
prompt. Review and allow or deny each proposed action. Inspect canonical
trajectories and operation receipts in the task evidence view. For a conversation,
enable bounded context and set its budget to 4096 before follow-up retrieval.
Display estimates are advisory. Before each dispatch, Apollo enforces the
server-token-counted input plus reserved output plus 32-token margin against that
budget; the backend separately enforces its actual context window.

The existing browser driver is also reusable:

```sh
node frontend/live.mjs http://127.0.0.1:8791 "$EVIDENCE/browser" daily "$EVIDENCE/plan.json"
```

A daily plan has `steps` containing `scenario`, `profile_id`, `prompt`, optional
`tools`, `expected`, `path`, and `decision` (`allow` or `deny`). Expected text is
case-sensitive. For CSV follow-up, use `context` mode with `context_budget: 4096`
and a `csv` object containing `header`, `first_value`, `sum`, and `prompt`.
Do not treat a fluent answer or tool-name string as proof of execution: inspect
the actual call arguments, permission decisions, result receipts, and hashes.

## Limits and independent installation

The profiles retain one active client request, four model turns, three tool
calls, 256 output tokens per request, 60-second request timeout, no transport
retries, and the inherited 180-second experiment bound. Four turns allow
read → edit → test → final, with no spare repair turn. A client timeout does
not prove server-side cancellation. Native registered tests are not a memory
sandbox, and normal-exit descendant cleanup remains unknown.

```sh
python scripts/check_dev.py
python -m pytest -q tests/common/generation/test_local_profile.py
python scripts/check_wheel.py --web --constraints "$CONSTRAINTS"
```

For a real installed-wheel check, copy the YAML default chain and standalone
fixture generators outside every checkout. Use the returned wheel environment's
`python -I -m alphaapollo.workbench`, an external registry/state/cwd, and those
copied recipes. Verify imports resolve inside that environment's `site-packages`.
The source browser driver may drive the installed HTTP application; it does not
provide application Python code. Record wheel filename/checksum and origins.

Stop only the GUI and model PIDs created for this validation. Preserve any
pre-existing server, including the original 0.5B listener on port 8080.
Results and limitations are appended to the [integration audit](mac-integration-audit.md).
