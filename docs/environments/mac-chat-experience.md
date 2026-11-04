# Apollo chat experience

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

The workbench now opens into one current chat, with searchable chats in the
sidebar and a persistent composer below the transcript. Select **New chat**,
choose the registered read-only profile, and send a message. **Enter** sends;
**Shift + Enter** inserts a newline. Chinese IME confirmation does not send.
Subsequent messages continue the selected conversation. Switching chats preserves
each unsent draft in this browser.

The supplied Apollo, Diana and Hebe PNG logos are packaged unchanged. Apollo uses
crimson accents with white and charcoal themes. The initial theme follows the
system preference; the sidebar switch stores an explicit browser preference.
Diana and Hebe remain labelled future integrations, without fabricated controls.

## Execution and history

One explicit Send action composes the existing conversation creation, input and
Apply APIs. There is no new runner, queue, generation adapter or history format.
The server advertises an additive `conversation_supported` profile capability
using the same boundary check as conversation creation. Unsupported profiles,
including scoped editing/testing, remain visibly independent executions.

The left list contains conversations and clearly labelled independent historical
runs. Only the selected conversation's ordered turns appear in the transcript.
**Chat details** contains naming, branching, context/memory settings, exact run
configuration, provenance, token usage, artifacts and comparison. An older
message's **View run details** selects that run's evidence without changing the
conversation's next-message boundary. Stop, approvals and necessary recovery
actions remain next to the response.

Send retains its original message ID and history boundary through an uncertain
network acknowledgement. A busy worker leaves a visible pending message; select
**Send pending message** after it settles, or **Remove pending input**.
Reloading, polling and reconnection never dispatch it. A confirmed rejection or
removal can be corrected without leaving the composer locked. Advanced users can
explicitly hold conversation input for later in Chat details.

Existing provenance rules are unchanged: older records remain readable, but an
application/model/profile/workspace change can refuse continuation. Start a new
chat in that case. Independent historical runs are not silently adopted as model
context. The existing conversation/input/context bounds still apply; this is not
unlimited ChatGPT-style storage or cross-version context migration.

## Reproduce

Reuse the verified local Python environment, model, server manifest and operator
registry from [the Qwen3 workbench guide](mac-qwen3-workbench.md). Do not repoint
an environment used by a running GUI. An isolated environment can use the
existing installer and a previously frozen external constraints file:

```bash
PIP_CONSTRAINT="$CONSTRAINTS" bash installation.sh \
  --python "$PYTHON" --venv "$DEV_ENV" --extras dev-light --skip-verify
"$DEV_ENV/bin/python" -m pip install -c "$CONSTRAINTS" -e '.[web]'
"$DEV_ENV/bin/python" -m pip check
"$DEV_ENV/bin/python" scripts/check_dev.py
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend check
pnpm --dir frontend test
"$DEV_ENV/bin/python" -m alphaapollo._schema_export
"$DEV_ENV/bin/python" scripts/check_wheel.py --web --constraints "$CONSTRAINTS"
"$DEV_ENV/bin/python" -I -m alphaapollo.workbench \
  --registry "$REGISTRY" --state "$STATE" --port 8791
```

Keep registry, state, environments and logs outside Git. Wait for the existing
loopback model server to become ready before submitting. Stop an idle task-owned
GUI before reusing its state directory; preserve unrelated services and active
work. For an installed-wheel check, use the wheel checker's disposable
`venv/bin/python`, copy the YAML recipe inputs outside every checkout and start
the same module from there with a separate state and port.

Browser acceptance:

1. Send `The project codename is ORION. Reply with only ORION.`
2. In the same composer, send `What is the project codename I told you? Reply with only that word.`
3. Confirm two ordered turns, then create another chat and switch back using the
   sidebar. Reload; verify history and unsent draft. Try both themes.
4. In the installed GUI, send `Use calculate to multiply 137 by 29. Reply with one short sentence.`
   Inspect Model & tool activity and the canonical trajectory in Chat details.

## Validation on 2026-10-31

Baseline: integration PR #635 at `bc485b5a`, following conversation #636,
context #637 and daily-use #638. Open and closed related work was searched with
`chat OR conversation`; no separate chat-first redesign was identified in the
bounded results. This change preserves that stack and the separate #626 / #627
architecture work.

Actual machine/runtime: Apple M4, 16 GiB unified memory, native arm64 Python
3.14.6. Reused Qwen3-4B Q4_K_M, served as `qwen3-4b` by llama.cpp b11960 on
loopback, Metal 37/37 layers, 4096-token context, one backend slot, 256 maximum
output tokens. No model download or remote inference was used.

| Check | Observed result |
| --- | --- |
| Fast developer command | 470 tests passed; total 43.27 s |
| Browser fixture suite | 36 tests passed in 43.9 s |
| Ruff, format, frontend static checks, schema export | Passed |
| Clean wheel and base-only isolation | Passed; all six installed web assets exactly match source |
| Real source first message | `ORION`; completed; 4.885 s; 1590 input / 18 output tokens |
| Real source follow-up | `ORION`; completed; 4.634 s; 879 input / 3 output tokens |
| Real installed-wheel chat | `The product of 137 and 29 is 3973.`; completed; 5.931 s; 1604 input / 53 output tokens |

Times are task lifecycle wall time, not time to first token or a performance
benchmark. There were no transport/runner failures in these three real runs.
The first codename response unnecessarily called the allowed read-only `ls`
tool; its receipt is retained. The wheel run actually called `calculate` with
137 and 29, with observed stdout `3973`.

The source runs recorded the baseline revision with dirty state and the intended
editable origin. The wheel recorded `editable: false` and its
`site-packages/alphaapollo` origin; its Git revision is unavailable, not inferred.
All runs retain canonical trajectories, outputs, usage and model identity.
Their shared web asset SHA256 is
`3a1c2bd5031ad454cb9d7e1c479d680a1e679eb69a0286b17e822153fc28dceb`.
Wheel: `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA256
`9e9382051e53912ba00b3d60a4ad553af5b1a1becd90455e63a79bd316076397`.

Fixture tests separately exercise lost create/input/apply/remove acknowledgements,
delayed polling and navigation, corrected rejection, history ordering, IME,
mobile drawer focus, streaming scroll, safe Markdown, approvals, Stop, recovery,
artifacts and comparison. They are not model evidence. Full CPU, learning,
robotics and the historical long-running daily acceptance sessions were not
rerun for this UI-focused change.
