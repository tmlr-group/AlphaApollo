# Issue writing

Draft an issue that lets a teammate understand the proposed work in about five minutes and start implementation without guessing the contract. The issue is a proposal, not a project diary or an AI-generated design essay.

## Before writing

1. Search open and closed issues and PRs for the component, intended outcome, and distinctive terms. Link overlapping work instead of inventing a duplicate.
2. Inspect the current code or documentation enough to state what exists, what is missing, and what is only a hypothesis.
3. Decide whether the issue is primarily implementation, design/specification, or research. Do not include sections that do not apply.

## Required content

Use the repository's issue template when one applies. Keep the following information explicit and concise:

- **Ownership:** actual owner or `Unassigned`, dependencies and related work; name a reviewer only when relevant, and distinguish a suggested owner from one who has accepted.
- **Goal:** one or two sentences describing the problem and the observable outcome. Start with the conclusion or decision the issue must produce.
- **Current state:** concrete files, APIs, external sources, or observed behavior. Distinguish implemented facts from unresolved questions.
- **Scope and non-goals:** what this issue will change, and what it deliberately leaves to another issue or PR.
- **Contract and boundaries:** the public inputs/outputs, canonical authority for result-affecting values, and which layer owns each decision. State data flow in a small diagram or table only when it removes ambiguity.
- **Correctness evidence:** concrete cases, expected results, conformance checks, or an end-to-end run that can show the contract is followed. Do not substitute “tests pass” for correctness evidence.
- **Acceptance criteria:** a short checklist of closure conditions. Each item must be observable and traceable to the scope.
- **References:** official documentation or pinned source revisions first; then relevant implementation references. Explain what each link is evidence for.

For an experiment, separate engineering correctness from effectiveness measurement. State only settings that differ from the shared defaults, the changed variable, metrics, and result location. For an engineering-only issue, omit experiment details, or write `Not applicable` if the template requires a field. Scale the body to the work: a small bug needs reproduction and acceptance, not a full design contract.

## Rewrite an existing issue

Treat earlier drafts and reviewer discussion as evidence about what was unclear, not as prose to preserve. Make the rewrite in deliberate passes:

1. **Frame the proposal:** lock ownership, goal, deliverable, scope, and non-goals before adding implementation detail.
2. **Convert feedback into requirements:** turn each substantive question or objection into an explicit contract, boundary, field, workflow step, evidence item, or acceptance criterion. Do not answer it with a longer paragraph alone.
3. **Make the contract executable:** define vocabulary, inputs/outputs, result-affecting settings, lifecycle, and failure semantics so that a teammate can implement or validate the proposal without guessing.
4. **Separate kinds of truth:** label repository facts, normative decisions, implementation notes, and historical context separately. Move detailed schemas or provider-specific material to references when it is not needed to understand the decision.
5. **Name variants and authorities:** when evaluators, datasets, or implementations differ, give each supported profile a stable name and state its authority, parameters, and applicability. Avoid an unnamed “official” setting when more than one valid profile exists.
6. **Split neighboring work:** keep protocol/design decisions separate from correctness validation, experiments, or implementation follow-ups; link the adjacent issue and state the hand-off boundary.
7. **Compress and audit:** reorder the final body into a short overview. For every major rewrite, be able to state the ambiguity removed, the decision made, and the evidence or acceptance check added. Keep unresolved conflicts as explicit open questions.

## Make the issue readable

- Prefer concrete nouns and verbs over phrases such as “build a robust, scalable framework.”
- Put the main decision and ownership near the top; use tables for repeated fields and bullets for short lists.
- Define terms that can be confused (for example, Task, Initial State, Demonstration, Episode, Simulator, and Backend).
- Separate current findings, target behavior, and implementation notes. Do not present a proposed design as an existing fact.
- Give every requirement one owner and one source of truth. If two documents or implementations can define the same behavior, resolve that authority in the issue.
- Name the boundary with neighboring work: say what this issue consumes and what it provides, rather than listing every possible future feature.
- Keep the main path short. Move detailed schemas, long examples, and provider-specific notes to a linked document when they are necessary.
- Remove generic motivation, repeated summaries, speculative edge cases, roadmap items without an owner, and prose that only restates headings.
- Do not claim that code, a run, or a review exists unless there is evidence. Mark assumptions and unknowns explicitly.

## Review gate

Before handing the issue to an RA, check:

- Can a new reader state the intended outcome after reading the first section?
- Is it clear what is in scope, out of scope, and owned by adjacent issues?
- Can every result-affecting setting be traced to one authority?
- Are external references pinned or versioned when they affect behavior?
- Does each acceptance criterion have a concrete artifact or observation?
- Is the issue short enough to scan, with detail included only when it prevents a wrong implementation?
- Does the issue accurately distinguish confirmed decisions from owner input still needed? Do not invent an owner sign-off or require another sign-off for an already authorized publication.
- If this is a rewrite, can the important changes be explained as resolved ambiguities or stronger checks rather than stylistic edits?
- Does the final version preserve accepted decisions while moving nonessential detail into references?

Return a concise title and Markdown body, followed by `Missing information` and `Readiness`. Draft by default; create or edit a GitHub issue only when the user explicitly asks for publication. A request to create or update the issue supplies publication authorization; preserve the author's intent and verify the resulting URL and fields. Do not add a second confirmation step.

For the rationale distilled from the LIBERO proposal issues, read [issue-evolution.md](issue-evolution.md).
