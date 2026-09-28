# Multi-round evolution for Apollo Math

## Scope

This note compares bounded multi-round methods for automatically verifiable Math
tasks, with HorizonMath as the immediate integration target. It covers candidate
generation, evaluator feedback, history reuse, search, incumbent retention, and
known limitations. Repository capability statements were checked at commit
`6d1be0e1fe3b5235b10554b0ab2ad5fef06e8aae`.

The methods below are design references, not interchangeable implementations.
In particular, AlphaEvolve is described by its paper rather than a reusable public
implementation, and AlphaApollo pins SkyDiscover commit
`dc10ece02c55f49fd2f20cc1b5355fab4d8ba9e9`; features advertised by the current
SkyDiscover `main` branch are not assumed to exist in that pinned revision.

## Methods

| Method | Candidate generation and feedback | History and search | Incumbent | Best fit and limitation |
| --- | --- | --- | --- | --- |
| One-shot / best-of-N baseline | Generate one candidate, or several independent candidates, and call the official verifier once per candidate. There is no revision feedback. | No cross-attempt history; best-of-N adds breadth only. | Select the best officially valid result. | Cheap control for every task type. It does not test learning from feedback. |
| Sequential reflection baseline | Generate a candidate, return compact verifier feedback and the current best candidate to the same solver, and request a revision for a fixed number of rounds. | Linear history, preferably limited to the incumbent and the last failure so context remains bounded. | Replace the incumbent only with an officially valid improvement. | Lowest-cost evolving baseline. It can repair explicit errors but explores only one trajectory and can become stuck. |
| FunSearch | An LLM completes a small target function in a fixed program skeleton. A prompt normally contains two sampled prior implementations ordered by score; invalid or non-executing programs are discarded. | Correct programs are stored in independent islands. Sampling favors higher-scoring and shorter programs, and weak islands are periodically restarted from strong survivors. | High-scoring valid programs remain available for final selection. | Appropriate for cheap graded evaluators and compact functions. Sparse pass/fail tasks are difficult because invalid attempts do not enter the population and valid candidates may all tie. See the [FunSearch paper](https://www.nature.com/articles/s41586-023-06924-6). |
| AlphaEvolve | Evolves marked blocks across a complete code file, normally through exact `SEARCH/REPLACE` diffs, with full rewrites available for short code. Prompts can contain several prior programs, rendered evaluator results, multiple metrics, cascaded checks, and optional model-generated critique. | A growing program database uses MAP-Elites-inspired quality diversity and islands; generation and evaluation are asynchronous. The evolved abstraction may be a raw object, constructor, or search algorithm. | Promising evaluated programs are retained and the best verified program is returned. | Strong design reference for graded constructions with rich automated feedback. It is not a public AlphaApollo dependency. See the official [AlphaEvolve paper](https://arxiv.org/html/2506.13131), Sections 2.1–2.6. |
| OpenEvolve | Open-source whole-program evolution from an initial program and evaluator. Evaluators can return scalar metrics and artifacts such as errors, warnings, or profiling data, which are included in later prompts. | Uses MAP-Elites, islands, migration, and elite/diverse/exploratory sampling. | Returns the best evaluated code and associated result. | Useful open reference for graded construction and failure repair. AlphaApollo does not vendor its search loop, so the existing `openevolve_native` name must not be read as full OpenEvolve integration. See the official [architecture](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/README.md#how-openevolve-works) and [artifact feedback](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/README.md#artifacts--debugging). |
| AdaEvolve | Treats the LLM as a semantic program mutation operator. Measured improvement adjusts local exploration, compute allocation across islands, and stagnation-triggered high-level tactics. | Maintains island archives, routes budget with an improvement-based bandit, and can reuse evaluator feedback and recent failures for meta-guidance. | Returns the global best program across the archives. | Promising when the verifier supplies an ordered finite fitness. Long sequences of binary failures provide little signal for its adaptive policy. See the official [AdaEvolve paper](https://arxiv.org/html/2602.20133), Section 3. |
| EvoX | Jointly evolves candidate programs and the strategy that selects and varies them. The outer strategy loop is evaluated by progress made in the inner solution loop. | Reuses both candidate history and strategy-window outcomes, allowing the search policy to change over time. | The best verified candidate is retained while strategies change. | Intended for longer horizons with enough evaluations to judge strategies. It is not mapped by AlphaApollo's pinned MathMemory implementation, and a 20-round run may provide too little evidence for the outer loop. See the official [EvoX paper](https://arxiv.org/html/2602.23413) and [SkyDiscover source](https://github.com/skydiscover-ai/skydiscover). |

SkyDiscover's current README describes AdaEvolve and EvoX as complementary and
states that the project is under active development. These current-branch claims
should be treated as research context, not evidence about AlphaApollo's pinned
dependency. See [SkyDiscover Optimize](https://github.com/skydiscover-ai/skydiscover#skydiscover-optimize).

## Recommendations by verifier feedback type

HorizonMath exposes three materially different feedback regimes. A single search
policy should not pretend that they provide the same optimization signal.

| Evaluation mode | Official signal | Recommended bounded method | Main limitation |
| --- | --- | --- | --- |
| `benchmark_best_known` | A construction is checked for validity, then its achieved objective is compared with a baseline. AlphaApollo converts minimize objectives to a canonical maximize score. | Start with sequential reflection; for larger budgets, retain the verified incumbent plus a small set of diverse valid candidates. Include concise validator feedback and the raw objective in subsequent prompts. | Invalid candidates are not rankable by the official objective. Validity must be a gate before score comparison. |
| `new_construction` | Invalid candidates have no official score; a valid construction is pass/fail. | Use a repair-oriented loop that preserves the last diagnostic and tries structurally different candidates. Stop after the first verified witness unless the task defines another official objective. | There is no official gradient among failures or among valid witnesses. A task-specific residual or satisfied-constraint count may be reported as a clearly labeled diagnostic, but must not be presented as the benchmark score. |
| `ground_truth_computable` | `matching_digits` measures agreement with a fixed numerical reference, and evaluator success applies an effective task threshold. | Use one-shot, best-of-N, or short sequential reflection. Retain the candidate with the most verified matching digits and stop at the evaluator-reported task-effective success threshold. | Better digit agreement is useful numerical feedback but is not, by itself, evidence of an open mathematical discovery. The configured `required_digits=20` may be overridden or effectively lowered when reference precision is lower, so callers must not hard-code 20 as the stopping rule. |

For all modes, report best-so-far official score, validity rate, iterations to the
best candidate, and recovery after execution or dependency failures. Never create
a synthetic official gradient for a binary task. Any secondary repair metric must
remain separate from the official verifier result.

## What AlphaApollo supports at the inspected commit

- The HorizonMath [workflow](../../examples/math/horizon_math/workflow.yaml) is a
  one-shot `WorkflowInput` path: Codex returns complete Python source defining
  `proposed_solution()`, followed by an official verifier step. Its
  [configuration](../../examples/math/horizon_math/config.yaml) selects the
  catalog, external runtime, verifier, and `environment: none`.
- The HorizonMath [verifier](../../examples/math/horizon_math/verifier.py)
  delegates to the pinned official evaluator and preserves validity, benchmark
  success, raw metrics, a canonical maximize score, settings, and provenance.
  The three modes are routed in `_project_result`; human-readable revision
  feedback is built in `_feedback`.
- The existing [MathMemory implementation](../../alphaapollo/workflows/memory/math.py)
  maps `topk`, `best_of_n`, `beam_search`, `openevolve_native`, and `adaevolve`
  policies. It samples parents in `render_context`, materializes
  `SEARCH/REPLACE` children through `task_metadata`, admits evaluated candidates
  in `observe_output`, and returns a stored incumbent in `finalize_output`.
- That implementation explicitly requires `environment.type='circle_packing'`
  and an agent-only workflow. Its candidate evidence comes from the final
  environment transition, not a `VerificationResult`. It therefore does **not**
  currently compose with HorizonMath's environment-free agent-plus-verifier
  workflow.
- The current Math presets are CirclePacking-specific. The candidate
  [initial program](../../examples/circle_packing/initial_program.py) evolves
  `construct_packing()` inside marked blocks and exposes fixed `run_packing()` as
  its execution entrypoint. HorizonMath instead requires `proposed_solution()`.
- The [upstream note](../../alphaapollo/common/environment/circle_packing/UPSTREAM.md)
  states that AlphaApollo does not vendor OpenEvolve's search loop, checkpoints,
  or best program. The SkyDiscover revision is pinned in
  [pyproject.toml](../../pyproject.toml).

[PR #477](https://github.com/tmlr-group/AlphaApollo/pull/477) contains an
experimental native workflow loop and was closed without merge after handoff.
Its pinned 40–79 execution records are useful
implementation evidence for that bounded subset, but it does not establish a
general HorizonMath/MathMemory integration.

## Bounded integration direction

For the current HorizonMath work, reuse the existing task-owned
`proposed_solution()` contract and official verifier on every attempt. Add only
task-owned selection and configuration needed for a bounded multi-round run.
Shared session/history/checkpoint support remains owned by
[PR #479](https://github.com/tmlr-group/AlphaApollo/pull/479), rather than
a second HorizonMath-specific runtime loop:

1. Select a task and evaluation budget through HorizonMath configuration.
2. Generate a complete candidate, verify it through the existing verifier, and
   preserve candidate source, hash, official result, error, and parent round.
3. Feed a compact, mode-aware summary of the latest failure and verified
   incumbent into the next solver call.
4. Apply validity-first comparison and the official canonical score. For binary
   tasks, use diagnostics for repair without inventing a ranked benchmark score.
5. Return the original verified incumbent and retain enough provenance to replay
   it independently.

This direction does not require expanding the current issue into a new generic
MathMemory framework or porting a third-party evolution engine. A later generic
adapter should be considered only after the representative valid, invalid,
non-improving, missing-dependency, and execution-failure cases are covered by
tests.

The reported HorizonMath 15, 16, and 33 runs are observational case studies, not
a matched comparison between search methods. Task 33 also requires the recorded
best-versus-retained-witness replay caveat. See the
[#472 result comment](https://github.com/tmlr-group/AlphaApollo/issues/472#issuecomment-5595419860); it must not be used to claim that evolution or tool use caused an improvement.
