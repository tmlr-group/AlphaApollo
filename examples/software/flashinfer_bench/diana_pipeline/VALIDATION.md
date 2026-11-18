# Diana execution-line validation — 2026-11-18

Implementation `03b64a1f0102fc76382379c55a070ca576d16ad9`; Diana provider
`5d88d3f7453688619298c0b7650a26a4efa17097`, Pi1.5.0. No shared Apollo PiSession,
Pi extension or Workflow executor/run/setup changes remain relative to main.

Local `pytest -q examples/software/flashinfer_bench/diana_pipeline`: four passed,
including installed Pi1.5 and unmodified Diana bridge with a scripted provider.
The native fixture enforces a two-turn cap, writes a source file, validates
remaining-context output budgeting and exact sampling on the upstream wire.
Production configuration is128 turns/round,10 rounds,5 KDA definitions,128K context.

Existing software/Pi regression files:121 passed,25 skipped. Those skips include
optional live/Pi fixture opt-ins not enabled in that command; the separate native
Diana fixture above was enabled and passed. Ruff check/format and diff checks pass.

A fresh agent executed the documented A100-1 CPU invocation verbatim and reported
exit0, PI_ISOLATION_PASS, four passed in1.84s, DIANA_PIPELINE_CPU_PASS. One harmless
pytest cache warning came from its read-only source mount. No GPU evaluation or
upstream model generation was part of that scripted-provider validation.

The first deployment witness failed because its isolation-probe command omitted
the Python executable. It was corrected in the deployment script, with the
failed log preserved; a new fresh witness passed. A partial archive unpack during
transfer is also preserved. Neither preparation failure is a benchmark result.

The new protocol uses Diana's budget reminders, fresh conversations and dynamic
context/compaction policy. Old run evidence stays under its original identity;
no old candidates count as new128-turn results. Candidate errors may receive zero
search reward and continue while retaining official invalidity; infrastructure
failures block that task. qpool evaluation remains serial, with no proactive hold
release on empty queue. CPU acceptance does not establish benchmark effectiveness.
