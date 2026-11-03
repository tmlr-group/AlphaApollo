# Integration audit file coverage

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

Pinned cumulative range: `b7d7644a..30a9ff54` (83 paths). Every substantive
handwritten change and its surrounding contract was inspected. New files were
read in full; changes to large existing runtime/environment modules were read
with their complete affected methods and relevant unchanged callers. This is
explicit diff coverage, not a claim that every unchanged repository file was read.

The final audit adds seven paths listed below, for 90 cumulative paths from the
same main baseline. Follow-up edits to existing paths remain covered by their
listed owner and targeted validation. The Qwen3 overlay and keyboard driver
received a separate focused review; application APIs and assets were unchanged.

| Additional audit path | Classification | Review |
| --- | --- | --- |
| `docs/environments/mac-integration-audit.md` | Evidence report and acceptance matrix | Root and evidence reviewers |
| `docs/environments/mac-integration-coverage.md` | Review ledger | Root |
| `docs/environments/mac-qwen3-workbench.md` | Reproducible explicit model profile | Root and inference reviewer |
| `examples/local_inference/qwen3_4b_model.yaml` | Runtime-only model overlay | Development and inference reviewers |
| `examples/local_inference/qwen3_4b_readonly.yaml` | Existing read-only policy composition | Development reviewer |
| `examples/local_inference/qwen3_4b_scoped.yaml` | Existing scoped policy composition | Development reviewer |
| `tests/workflows/test_main.py` | Cleanup regression spy corrected for existing constructor contract | Root and runtime reviewer |

The only dependency lock is `frontend/pnpm-lock.yaml`: exact four-package pinned
Playwright/Prettier resolution was checked against package.json and reproduced
with offline frozen-lockfile installation. The browser assets are handwritten,
served directly, and byte-hashed; no generated frontend bundle or binary appears
in the cumulative diff. Build products and raw machine reports are excluded.

| Path | Classification | Review |
| --- | --- | --- |
| `INSTALL.md` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `alphaapollo/common/environment/default/_environment.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/common/environment/default/bridge.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/common/execution/control.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/common/execution/process_group.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/common/execution/sandbox/_podman/runner.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/common/execution/tools/readonly.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/common/execution/tools/scoped.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/common/generation/backends/_chat_stream.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/common/generation/backends/openai_compatible.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/common/generation/local.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `alphaapollo/reasoning/runtime/alphaapollo_agent_runtime.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/workbench/__init__.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/workbench/__main__.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/workbench/context.py` | Handwritten code, fixture, configuration or documentation | Context reviewer |
| `alphaapollo/workbench/control.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/workbench/conversations.py` | Handwritten code, fixture, configuration or documentation | Context reviewer |
| `alphaapollo/workbench/http.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/workbench/notes.py` | Handwritten code, fixture, configuration or documentation | Context reviewer |
| `alphaapollo/workbench/progress.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/workbench/projection.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/workbench/recovery.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/workbench/service.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/workbench/storage.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `alphaapollo/workbench/web/app.js` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `alphaapollo/workbench/web/index.html` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `alphaapollo/workbench/web/style.css` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `alphaapollo/workbench/worker.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `alphaapollo/workflows/_resources/environment.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `alphaapollo/workflows/_resources/runtime.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `alphaapollo/workflows/config.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `alphaapollo/workflows/local.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `alphaapollo/workflows/resources.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `alphaapollo/workflows/run.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `docs/environments/alpha-workbench.md` | Handwritten code, fixture, configuration or documentation | Documentation reviewer |
| `docs/environments/mac-context-memory.md` | Handwritten code, fixture, configuration or documentation | Context reviewer |
| `docs/environments/mac-conversations.md` | Handwritten code, fixture, configuration or documentation | Context reviewer |
| `docs/environments/mac-daily-workbench.md` | Handwritten code, fixture, configuration or documentation | Documentation reviewer |
| `docs/environments/mac-local-development.md` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `docs/environments/mac-local-profiles.md` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `docs/environments/mac-recovery-resume.md` | Handwritten code, fixture, configuration or documentation | Documentation reviewer |
| `docs/environments/mac-stop-permissions.md` | Handwritten code, fixture, configuration or documentation | Documentation reviewer |
| `docs/environments/workbench-streaming-tools.md` | Handwritten code, fixture, configuration or documentation | Documentation reviewer |
| `examples/local_inference/README.md` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/batch.jsonl` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/benchmark.json` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/benchmark.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/conversation.yaml` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/inspect_results.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/prepare_edit_workspace.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/prepare_workspace.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/readonly_stream.yaml` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/scoped_edit.yaml` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/single.jsonl` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `examples/local_inference/workflow.yaml` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `frontend/.gitignore` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `frontend/check.mjs` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `frontend/live.mjs` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `frontend/package.json` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `frontend/playwright.config.mjs` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `frontend/pnpm-lock.yaml` | Generated dependency lock, source relation verified | Root: GUI, fixtures, browser driver |
| `frontend/tests/workbench.spec.mjs` | Handwritten code, fixture, configuration or documentation | Root: GUI, fixtures, browser driver |
| `installation.sh` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `pyproject.toml` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `scripts/check_dev.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `scripts/check_package.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `scripts/check_wheel.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `scripts/check_workbench.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `scripts/doctor.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `tests/common/generation/test_chat_stream.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `tests/common/generation/test_local_profile.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `tests/installation/test_development.py` | Handwritten code, fixture, configuration or documentation | Packaging/profile reviewer |
| `tests/workbench/__init__.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `tests/workbench/conftest.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `tests/workbench/test_context.py` | Handwritten code, fixture, configuration or documentation | Context reviewer |
| `tests/workbench/test_control.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `tests/workbench/test_conversations.py` | Handwritten code, fixture, configuration or documentation | Context reviewer |
| `tests/workbench/test_http.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `tests/workbench/test_projection.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `tests/workbench/test_readonly.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `tests/workbench/test_recovery.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |
| `tests/workbench/test_scoped.py` | Handwritten code, fixture, configuration or documentation | Boundary reviewer |
| `tests/workbench/test_service.py` | Handwritten code, fixture, configuration or documentation | Runtime reviewer |

Important unchanged contracts followed include tool gateway/registry and argument
validation, environment normalization, runtime trajectory slots and canonical
serialization, capture sanitization, owned-resource lifecycle, workflow task
and role grants, configuration digest rules, and cancellation tokens. Four
bounded code reviewers plus the root and documentation reviewer consolidated
findings before root applied repairs. Reviewers made no source edits. Historical
reports were treated as claims; fresh validation and limitations are in
[the audit report](mac-integration-audit.md).
