# ALE-Bench Evaluation Settings

Use the [Math evaluation settings](eval_setting.md) for the shared agent and
model profile. This page defines the ALE-Bench protocol for comparing Direct,
Apollo and Pi.

## Benchmark

| Setting | Full set |
| --- | --- |
| Task catalog | 40 tasks in official catalog order, including 12 interactive tasks |
| Official public pool | 50 cases per task, 2,000 total |
| Official private pool | 45,600 cases total, with counts defined per task |
| Objective direction | 10 minimization tasks and 30 maximization tasks |
| Official judge | ALE-Bench v1.6.1, revision `f7d927906dc1dcd860ee086e4560d576438b1354` |
| Submission and execution | C++20, judge version `202301`, with time, memory and interaction constraints set per task |
| Judge execution | 8 workers per evaluation, with container reuse |

For a single-task validation, use `ahc002` to check the submission and public
scoring path. For a subset, pin the same task IDs for all methods. For the
full comparison, use the full catalog and the official judge.
See the [adapter and official input setup](../../../examples/math/ale_bench/README.md).

## Methods and feedback

The round and tool budgets carry forward from the previous comparison.

| Setting | Direct | Apollo | Pi |
| --- | --- | --- | --- |
| Rounds per task | 1 | 5 (1 initial proposal + 4 revisions) | 5 (1 initial proposal + 4 revisions) |
| Max model turns per round | 1 | 128 | 128 |
| Max environment steps per round | — | 128 | — |
| Max tool calls per round | 0 | 256 | No separate cap |
| Tool timeout per call | — | 600 s | 600 s for Bash |
| Tool output limit | — | 8,192 bytes per stream | Pi tool defaults |
| Public cases per proposal | All 50 official public cases | Seeds `0–4`, fixed across rounds | Seeds `0–4`, fixed across rounds |
| Conversation per round | — | Fresh conversation, same task workspace | Fresh conversation, same task workspace |
| Revision input | — | Latest source and full public feedback history | Latest source and most recent public feedback |
| Agent tools | — | 12 tools for files, shell, Python, CGAL, SageMath and Regina | Pi file and shell tools |
| Final candidate | The single submission | Best eligible public candidate | Best eligible public candidate |
| Private evaluation | One pass over all official private cases | Same | Same |

A model turn can issue multiple tool calls. Each iterative method schedules
25 public case evaluations per task across five proposals, using five distinct
cases. The solver can continue editing the latest source while final selection
considers all saved eligible candidates.
Score maximization and minimization tasks in their official directions and
retain the earliest candidate on a tie. Keep private inputs, results and
diagnostics outside the solver workspace and revision prompts.

Freeze the submitted source and its SHA-256 before evaluation. The file-based
workflow evaluates the saved `solution.cpp` snapshot. Use the official judge
image, compiler flags and libraries when checking compilation compatibility.
Report a missing source as a submission outcome, and classify judge or
container errors separately from candidate verdicts. If an infrastructure
failure needs a retry, re-evaluate the same frozen source and record the retry.

## Results

Report private Performance and rank per task, alongside the overall verdict
and per-case counts. Compare methods on the same tasks and give the denominator
for any aggregate, including how missing submissions are counted. Use
Performance for cross-task summaries because raw scores have task-specific
scales and directions. Retain each round's source digest, public scores, selected
round, tool and model usage, and the final private evaluation record.

## Recipe and run history

The checked-in [iterative example](../../../examples/math/ale_bench/config_iterative.yaml)
uses external Codex, four total proposals, five public cases and
`private_final: false`. The comparison above calls for five proposals and
a terminal private verifier. For the native workflow, prepare with `--rounds 5`
and enable `private_final` in the comparison recipe.

The November Pi run used Pi 1.3.0, a 262,144-token context, and disabled
compaction. It had no round wall-clock limit and disabled HTTP idle timeout.
The [Math settings](eval_setting.md) give the model and context profile for
future aligned runs.
