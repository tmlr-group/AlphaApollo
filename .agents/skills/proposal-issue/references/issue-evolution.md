# What made the LIBERO issues clearer

This note distills the rewrite path, final versions, review comments, and timeline of four AlphaApollo issues. It is a writing reference, not a second issue template. Use the evolution to understand which decisions made an issue actionable; do not copy every draft or turn the history into a required output section.

## The #293 rewrite arc

Issue [#293 Evaluation protocol](https://github.com/tmlr-group/AlphaApollo/issues/293) shows a useful progression from a broad design draft to a short, executable overview:

| Rewrite stage | What changed | Why it helped |
| --- | --- | --- |
| Frame the proposal | Ownership, the policy-agnostic goal, deliverable, scope, and non-goals moved to the top. | A reader could identify the decision and responsibility before reading the design. |
| Turn feedback into a contract | Review questions became explicit rollout steps, vocabulary, action/terminal semantics, evidence, and closure criteria. | Ambiguity was converted into behavior that can be implemented or checked. |
| Resolve authority and boundaries | “Official LIBERO setting” was replaced by named profiles (`libero_lifelong_v1` and `openpi_pi05_libero_v1`) with pinned authorities and profile-specific parameters. Protocol definition was separated from the #300 correctness gate. | Different evaluators could not be silently mixed, and adjacent work had a clear hand-off. |
| Separate overview from detail | Large RFC-style and bilingual drafts were condensed into a five-minute English overview; profile tables and linked YAML documents retained the detail needed for execution. | The main issue became scannable without discarding implementation-relevant information. |
| Audit what remains open | Reproducibility fingerprints and later source-of-truth conflicts were surfaced as explicit follow-ups rather than implied resolutions. | The issue did not claim more certainty than the repository supported. |

For each substantial edit, ask: **Which ambiguity did this remove? Which decision or boundary did it make explicit? What evidence or acceptance check now proves it?** If an edit answers none of these, it is probably only stylistic and should not make the issue longer.

- [#289 Robotics Development Issue Template](https://github.com/tmlr-group/AlphaApollo/issues/289) turned a broad request for “better issues” into a small set of optional sections: ownership, goal, community references, scope/plan, correctness validation, and experiments. The useful constraint is to remove sections that do not apply.
- [#293 Evaluation protocol](https://github.com/tmlr-group/AlphaApollo/issues/293) became actionable by putting the policy-agnostic goal first, defining the evaluation flow step by step, listing profile-affecting values in a table, naming the official authorities and revisions, and ending with closure criteria. Review comments exposed missing reproducibility fingerprints, an ambiguous Simulator/Backend conformance boundary, and the undefined phrase “official LIBERO setting.”
- [#301 Dataset](https://github.com/tmlr-group/AlphaApollo/issues/301) replaced a vague “prepare LIBERO data” task with a conclusion about the official dataset authority, precise dataset units, a distinction between training demonstrations and evaluation episodes, current AlphaApollo findings, and explicit non-goals. A review comment also corrected the seed semantics against the pinned OpenPI evaluator; this shows why external references must be tied to a concrete behavior, not just linked.
- [#302 Backend](https://github.com/tmlr-group/AlphaApollo/issues/302) starts with two questions and immediate conclusions, then defines the evaluator/backend responsibility boundary, typed data exchanged, operation mapping to official LIBERO, and a conformance method. This is clearer than beginning with a large implementation plan because the contract is decided before files are chosen.

## Reusable lessons

1. Lead with a decision or observable outcome, not a list of aspirations.
2. State authority and ownership before implementation details.
3. Define vocabulary and boundaries where neighboring components could make different assumptions.
4. Separate “what the repository currently does” from “what the proposal requires.”
5. Turn review questions into explicit contract or acceptance-criteria items.
6. Link official, pinned sources and explain the behavior each source establishes.
7. Keep evidence and closure conditions concrete; do not use a long checklist to hide an unclear goal.
8. When several valid implementations or evaluators exist, name the profiles and prohibit silent cross-profile comparisons.
9. Treat a final concise overview and detailed reference documents as complementary, not competing, deliverables.
10. Preserve unresolved conflicts as open questions with an owner and next step.
