# Domain results

Collect domain results here before preparing a combined report. Each domain
maintains one results page alongside its protocols and runnable recipes.

| Domain | Result record | Scope |
| --- | --- | --- |
| Math | [Math results](math/results.md) | ALE-Bench, Circle Packing and mathematical workflows |
| Software | [Software results](software/results.md) | GPU kernel optimization and software task evaluation |
| Robotics | [Robotics results](robotics/results.md) | RoboDojo tasks, simulator episodes and task/layout splits |
| Biology | [Biology results](bio/results.md) | PerturbHD, Mini_Cell and biological workflow evaluation |

Apollo records agent methods and their reported outcomes. Diana records
evaluation protocols, scored coverage and source evidence. Link the same run ID
across repositories, keep one canonical table for each run, and use evidence
links accessible to the intended readers.

The [shared evaluation settings](shared_setting.md) describe current defaults.
Each historical result retains its own recorded settings and comparison scope.

## Add or update a result

Append a dated run section to the relevant `results.md`. Keep failed and partial
runs visible. An ongoing run may update its coverage; a completed run keeps its
original scope and links later corrections or replacements.

Use this format for new entries:

```markdown
## YYYY-MM-DD — Run ID

- Owner and status: contributor; planned / running / completed / blocked.
- Question and scope: benchmark revision, split, task/layout IDs, samples and seeds.
- Recipe and versions: config link, exact Diana/Apollo/Core commits, evaluator version.
- Runtime: model ID/revision, harness, hardware, tools, context and generation budgets.
- Coverage: planned, attempted, valid scored, invalid, failed and pending counts.

| Method | Metric (unit and direction) | Value | Valid / planned | Evidence |
| --- | --- | --- | --- | --- |

- Findings: observed differences and the matched comparison that supports them.
- Failures and limits: missing coverage, infrastructure errors and protocol differences.
- Reproduce: command/config plus manifest, scored records, verifier logs and figure links.
```

Define each metric and its denominator. Record whether an aggregate is a mean,
median, maximum or best accepted candidate; include seeds and uncertainty when
available. Missing measurements use `not measured`, never a synthetic zero.

Compare runs only after checking their inputs, splits, scoring rules, budgets,
models and hardware. Report known differences alongside the table. Functional
checks, development results and held-out benchmark results remain distinct.

## Prepare the combined report

Use completed, evidence-backed entries as source material. Retain their run IDs,
check protocol compatibility and link detailed domain tables. Keep incomplete
coverage and unsuccessful results visible in the domain record.

Store raw trajectories, datasets and large figures outside Git. Link accessible,
redacted evidence without credentials, private endpoints or protected answers.
Review new prose and evidence links against the repository's publication rules.

Parent guide: [Documentation index](../README.md#domain-guides).
