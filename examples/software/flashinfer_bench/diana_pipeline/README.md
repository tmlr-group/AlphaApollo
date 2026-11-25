# Diana Pi experiment pipeline

This opt-in runner follows the ALE experiment layout: a thread owns one task's
complete revision loop, the unmodified Diana Pi bridge owns every fresh native
session, and the existing qpool worker owns serialized official GPU evaluation.
It does not use Apollo PiSession or change shared Workflow scheduling.

The pinned configuration is KDA5, ten rounds, 128 assistant turns per round,
Pi 1.5.0, 131072 tokens including input and output, remaining-context output,
medium reasoning, temperature1, top_p0.95, seed0, and top_k20. Diana's existing
runtime_settings owns context budgeting and compaction16384/20000. Its native
budget reminders are part of this new protocol. Old experiments remain separate.

Diana runtime_settings currently disallows sampling_params and does not expose
top_k. The experiment's authenticated relay therefore applies the explicit
transport_sampling fields from config.json (top_k20 and reasoning_effort medium)
to every upstream generation/compaction request. Retain both the received and
sent bodies. This is an experiment transport setting, not a Diana code patch.
Diana also sends reasoning in chat_template_kwargs and preserves thinking.

Each round has a new isolated HOME and conversation, the same task workspace,
input.json, raw request/response, stderr, frozen candidate and official evidence.
The next round inherits the latest frozen source and feedback. Selection retains
the best measured correct speedup (earlier candidate on ties); incomplete official
results remain invalid even when an allowed candidate failure gets zero search
reward. Infrastructure failures stop that task without resampling.

Run within the documented CPU-only outer sandbox with the sibling
`evaluation_queue` modules, /opt/node, /opt/pi, /opt/python and the exact Diana
bridge directory mounted read-only. Only the task's workspace and fresh state
are writable inside the Pi sandbox; datasets, queue and credentials are absent.
The parent connects to a credential-free local proxy; authentication remains in
the outer relay. Run one existing qpool worker; do not duplicate it or proactively
release its hold when the queue is empty.

```sh
python runner.py config.json
python -m pytest -q test_runner.py
```

The tests cover independent round progression, latest-code/feedback inheritance,
zero-reward continuation, failure preservation and real Diana policy validation.
Live Pi, sandbox and GPU evidence are separate deployment checks. This commit
alone does not certify a remote launch or completed benchmark.

## Multi-round context and stopping

The default still supplies the full history. For a **new experiment**, add
`"history_window": 2` alongside the official prompt profile and its matching
timing protocol. Each tuner prompt then contains the last two attempts, plus
the best officially valid, all-correct candidate if it is older. Ties keep the
earlier candidate. Failed recent attempts remain visible for repair. Entries
stay chronological, so the last source remains the edit target. This is a bound
on the number of historical entries, not a token limit; a single large candidate
can still exhaust context. No entry is truncated.

Every attempt is still generated, evaluated and saved, including byte-identical
source. Only the prompt projection changes. `input.json.history_rounds` records
the included 1-based round numbers. Omit the option to reproduce full-history
prompts. Do not mix these protocols under the same run identity or update a
running experiment in place. See [the experiment plan and validation](../MULTIROUND.md).

Create `STOP` in the overall output directory to stop **all seeds** at their next
round boundary. A seed-local `STOP` stops that seed only. In-flight generation
and scoring finish normally; this is not an interrupt or cancellation API.
