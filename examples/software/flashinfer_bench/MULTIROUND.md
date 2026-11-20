# Multi-round follow-up — 2026-11-20

This delivery fixes round context and stop propagation, and adds an opt-in
prompt-memory experiment. It does not establish GPU speedup or complete a
benchmark. Base: Apollo `a768c5f6899e0408182431f5117e1a1e683e9502`.

## Existing work and ownership

| Work | Location and boundary |
| --- | --- |
| Prior Direct fixes by Tian_Cheng | Diana `fix/flashinfer-source-backticks`: `5536ccc` admits backticks inside valid Python; `e905846` forwards recipe runner options; `38d5dd8` preserves the evaluation exception when cleanup also fails. These are separate branch changes, not prerequisites silently included here. |
| Prior session documentation by Tian_Cheng | Apollo `docs/flashinfer-pi-session-storage`, `ad1b254`; explains session state outside the editable workspace. |
| Portable review rules | Core `codex/share-code-review` at `bc25b184`; Apollo and Hebe have consumer branches with the same name. No workflow pin is changed by this delivery. |
| Current evolving implementation | [Apollo #779](https://github.com/tmlr-group/AlphaApollo/pull/779) and the November 19 main commits already provide fresh rounds, independent seeds, official prompts, reference timing reuse, remote evaluation and curves. |
| Profiling work in progress | `feat/flashinfer-apollo-kda` at `4cc7244` adds NCU report/snapshot work. This delivery leaves its profiler files untouched. |
| Repeated evaluation proposal | [Apollo #776](https://github.com/tmlr-group/AlphaApollo/issues/776). No evaluation reuse is implemented or enabled here. |

## Findings and changes

| Finding | Evidence | Resolution / remaining work |
| --- | --- | --- |
| Fresh KDA sessions lose task context after round one when no prompt profile is configured | A two-round constructed run on the base receives only feedback in round two; the missing-task assertion fails, while retained-session control passes. | Include the public task and previous frozen source with feedback in fresh-session followups. Retained-session behavior is unchanged. |
| Multi-seed pipeline ignores a top-level STOP file | Base CPU reproduction creates STOP during seed 0 round 1; the command still completes all rounds/seeds instead of stopping. | Pass the overall output root to each chain and check it alongside the seed-local root. Active rounds are not interrupted. |
| Full history is resubmitted on every fresh tuning round | `prompt_profile.render` joins all prior code/metrics; cumulative history bytes grow quadratically with the number of similarly sized attempts. | Optional positive `history_window` keeps recent attempts plus the best correct anchor. Raw evidence, all generation/evaluation calls, and winner selection remain intact. Model/GPU benefit is unmeasured. |
| Duplicate evaluation frequency is unknown | The relevant current multi-round output directory was not readable by the checking account. The historical Direct run is not multi-round evidence. | Do not enable reuse. An owner-provided read-only result snapshot can support the #776 audit without exposing credentials or model transcripts. |

The older Direct run made 10 model calls and exited, but its recorded full-run
gate is `blocked_no_automatic_retry`: `top_k_sampling_from_probs_v128256 /
incomplete_evaluation`. This is a retained terminal status, not a new failure or
evidence that the full benchmark completed. No job was restarted in this work.

## Research basis and bounded next experiment

The pinned [upstream iterative baseline](https://github.com/flashinfer-ai/mlsys26-agent-baseline/blob/780e8878661afd9b4e974c03882912d3041098c9/agent/iterative_agent.py)
limits recent tuning memory with `max_memory_round` and separately retains its
best kernel. Apollo's current official-profile adaptation supplies every prior
attempt. The new option tests a related design: recent attempts for local repair
plus an older all-correct incumbent as context. The incumbent is never installed
over the latest workspace source automatically. This is an experimental
hypothesis, not a claim that fewer messages improve kernel quality.

For a new comparison, freeze two configs differing only by `history_window: 2`:
the control omits it. Use the same reviewed tasks, independent seeds, ten rounds,
Pi/model revisions, sampling, context/turn budgets, hardware and official timing.
Use fresh sessions in both arms. Keep reference/baseline inputs out of model
context and never rescore old results under a new label. A small paired task
should precede a larger comparison; this document does not launch either.

Report actual prompt/completion tokens (not estimated from characters), model
and queue/evaluator wall time separately, unique candidate digests, all attempted
rounds, validity/correctness and selected all-correct speedup. Count unsuccessful
and unchanged attempts. Prompt reduction alone cannot establish end-to-end
speedup or non-inferior kernel quality. Keep evaluation reuse disabled pending
the independent identity/evidence work in #776.

## Validation record

- Windows / Python 3.11.9: fresh-context regression first failed on the base;
  the retained-session control passed. After the changes, 12 prompt/KDA checks
  passed. The Linux queue's directory-fsync operation is not supported by the
  Windows filesystem API, so full runner checks were moved to Linux instead of
  weakening durability.
- Linux / Python 3.10.12, Core 0.1.4, Diana 0.2.3, isolated source snapshot:
  the original pipeline tests passed and the new global-STOP regression failed
  on the base (`4 passed, 1 failed`). The candidate's targeted checks passed
  (`18 passed`). GPU visibility was empty throughout.
- Relevant CPU suite: `python -m pytest -q -ra
  examples/software/flashinfer_bench tests/unit/domains/software --tb=short`:
  **46 passed, 1 skipped**. The skip requires an installed Pi 1.5.0 CLI through
  `ALPHADIANA_PI_BIN`. No live Pi/model/GPU result is claimed.
- Existing Linux test environment was used read-only. Missing Hydra dependencies
  were installed into a separate test-only target directory: hydra-core 1.3.2,
  OmegaConf 2.3.1, antlr4-python3-runtime 4.9.3, PyYAML 6.0.3, packaging 26.3.
- Ruff check/format and `git diff --check` cover changed Python and documentation.
  Constructed eight-round control/treatment checks prove all 16 evaluations run,
  byte-identical attempts still count, the winner is unchanged, older raw records
  remain, and final bounded context contains rounds 1, 6 and 7.

Class B: stop/round execution and reproducible prompt selection are affected.
Independent human review is required before landing. These local/CPU checks do
not replace live protocol or research acceptance. The candidate commit and PR
bind this record to the full diff; no running checkout, dependency pin, shared
runtime, scorer, model service, or GPU allocation was changed.
