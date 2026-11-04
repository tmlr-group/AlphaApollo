# Python execution with explicit per-program approval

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

The workbench can extend a registered read-only chat with `run_python`. In the
composer, choose **Enable Python · ask before each run**, then ask Apollo to run
the code. The conversation and previous messages remain in place. Enabling the
capability executes nothing. Each proposed program appears as literal source in
an approval card; **Allow this action** authorizes that exact program once.
**Deny this action** dispatches nothing. Changed code requires a fresh approval.
Tool activity shows the actual stdout, stderr and exit status. A model's claim
that code ran is not execution evidence.

## Local operator setup

Reuse the existing local model, registry, editable environment and workbench
startup procedure in [Mac daily workbench](mac-daily-workbench.md). This feature
adds no Python package dependency. It needs a local Docker daemon and one locally
installed Python image. Remote Docker contexts and mutable image tags are refused
at execution time; Apollo never pulls an image automatically.

```sh
open -a Docker                       # macOS; wait for docker info to succeed
docker info
docker pull python:3.13-slim         # operator setup, once
docker image inspect python:3.13-slim --format '{{.Id}}'
```

Record the returned immutable image ID in the existing **read** profile's local
registry entry (replace the placeholder with that actual ID):

```json
"python": {
  "profile_id": "python",
  "image": "sha256:<64 lowercase hexadecimal characters>"
}
```

The server derives one companion profile from the registered read-only recipe.
The browser cannot supply an executable, image, mount, endpoint or arbitrary
recipe. Existing read and scoped-edit profiles keep their behavior. Restart the
workbench only after its current task settles, using the same state directory:

```sh
python -I -m alphaapollo.workbench --registry "$REGISTRY" --state "$STATE" --port 8791
```

An existing chat can enable Python only at its latest settled answer with no
queued input. This explicit transition adopts the current application bytes,
interpreter and package origin, and pins them with the new recipe. Workspace,
model artifact and server identity must still match. Earlier canonical messages
are retained, the system policy is updated, and previous tool calls are never
replayed. Further identity drift is refused. Branching from an older read boundary
retains a separately pinned transition. Settled Python receipts or explicit
denials can be reused as history; uncertain operations require reconciliation.
The saved-first-read recovery action remains restricted to read-only profiles.

## Actual execution scope

- Fresh, disposable Linux container; Python standard library only. Source is
  limited to 8,192 UTF-8 bytes, passed as an argv value without a shell.
- No host mounts, Docker socket, caller environment or network. Read-only root,
  unprivileged UID/GID 65534, dropped capabilities and no-new-privileges.
- Docker enforces 256 MiB memory with no extra swap, one CPU, 32 processes,
  64 file descriptors, and 16 MiB each for temporary workspace and `/tmp`.
- Execution is bounded to ten seconds and the remaining task deadline. An
  in-container watchdog also bounds execution if the client disappears.
  Creation and removal each have a separate five-second cleanup/setup budget.
- Captured output is capped at 64 KiB; stdout/stderr exposed to the model are
  bounded to 1 KiB each, with truncation recorded in the operation receipt.
- The existing single-task worker, per-turn tool restriction and three-call
  budget remain. Permission waiting consumes the task's existing time budget.
- Stop and timeout explicitly force-remove the owned container. Only successful
  daemon removal confirms cleanup. Lost Docker connectivity leaves an uncertain
  receipt with the container name; it never permits automatic replay. A stopped
  model HTTP client still does not prove that model-server computation stopped.

These are Docker/container controls, not a guarantee against runtime/kernel
vulnerabilities or a measurement of whole-Mac physical memory. Generated files
are discarded; this feature does not install packages, grant host filesystem
access, or implement general shell execution. Operator-chosen images are trusted
runtime dependencies. See Docker's [container run documentation](https://docs.docker.com/engine/containers/run/)
for the enforcement flags.

## Validation

```sh
python scripts/check_dev.py
python -m pytest -q tests/workbench/test_approved_python.py tests/workbench/test_python_lifecycle.py
cd frontend
pnpm install --frozen-lockfile
pnpm run check
pnpm test
```

Offline fixtures exercise exact-code consent, denial, stale approvals, same-chat
transition, canonical receipt reuse, branch history, container lifecycle failures,
deadline admission, worker cleanup reporting and browser interaction races.
They do not establish real Docker or model execution. For a live check, use a
disposable chat: request `print(333 * 444)`, enable Python, ask to run it, approve
the displayed code, verify stdout `147852` and a completed receipt with
`container_removed: true`, then ask about that output without running it again.
Repeat with a new harmless program and deny it; the receipt must say denied.
Inspect the run's `operations`, canonical trajectory and request artifacts using
**Chat details**. Raw machine-specific records belong outside Git.

### Mac validation, 2026-10-31

Validated on an arm64 M4 Mac mini with 16 GiB RAM, macOS 26.5.2, Python 3.14.6,
Docker 29.6.1, and the existing local Qwen3-4B Q4_K_M server (llama.cpp b11960,
Metal, 4,096-token context). The Docker image was official `python:3.13-slim`,
locally pinned to
`sha256:2d44738ebf4ce5f63b9d9ea871e9c7cfdc0426f7b0c97cac915fd88ded1d86bb`.

- Final fast suite: **497 passed**, 45.50 seconds including checks. Browser suite:
  **38 passed**, 45.3 seconds. Ruff, frontend static/format checks, schema export,
  compile checks and dependency consistency passed. The full CPU, learning and
  robotics suites were not run for this change.
- Real browser journey: read chat → enable Python in the same chat → approve
  `print(333 * 444)` → stdout `147852`, exit 0, confirmed container removal.
  Actual container execution/setup/cleanup took 1.81 seconds; the 63.9-second task
  duration included human approval waiting. A follow-up used the recorded output
  with **zero new tool calls**. A separately denied proposal had no execution.
- Real container checks: arithmetic, syntax error, blocked network, inaccessible
  host paths, read-only root, timeout, output cap and Stop. Every owned container
  was removed. These probes establish those observed controls, not resistance to
  every possible container escape.
- A disposable copy of three existing chats preserved the same conversation IDs
  and canonical messages during explicit capability migration; no code was run.
- Clean wheel `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA256
  `6375f62f92309a0adf05860cf98ddba604ee30bbd139c5ba33f2620de8e6f62e`, passed the
  existing `scripts/check_wheel.py --web` procedure. A separate live check used
  its installed `site-packages` service from outside checkouts, a copied recipe,
  the same real model, and exact-program approval: stdout `147852`, exit 0,
  completed task and confirmed container removal. No source code was imported
  from the editable checkout.

One initial real run exposed a missing tool-only-response opt-in in the production
generation adapter. It failed before execution; the branch now includes the fix,
adapter regression tests and successful real reruns. Model quality remains
separate: Qwen3 once proposed execution despite a request only to write code, and
described a user denial as a policy restriction. The permission gate prevented
execution, and the GUI retained the actual denied receipt. Review displayed code
and receipts rather than treating model wording as authority. Some long chats
still reach the existing context bounds; this feature does not silently enlarge
or truncate those limits.
