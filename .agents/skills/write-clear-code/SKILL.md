---
name: write-clear-code
description: Guides AlphaApollo implementation and refactoring toward code, files, directories, configuration, and control flow that are simple, cohesive, consistent, and easy for both humans and coding agents to navigate. Use when creating or reorganizing modules, centralizing shared configuration or resources, extracting or reusing logic, reducing duplication, choosing file or directory boundaries, or simplifying an existing implementation without changing its contract.
---

# Write Clear Code

Implement the requested behavior with the smallest design that explains the current requirements. Optimize for correctness first, then for a reader's ability to locate ownership, follow data flow, and change the code safely.

## 1. Establish the contract

1. Read `AGENTS.md` and any nearer guidance.
2. Identify the public APIs, schemas, configuration sources, side effects, producers, consumers, subclasses, and tests that constrain the change.
3. State the requested outcome and explicit non-goals. Preserve behavior that is outside the request.
4. Search for the canonical owner of the concept before adding a new implementation.

Do not treat similar spelling as equivalent behavior. Reuse code only when inputs, outputs, failure behavior, lifecycle, and ownership match.

Before moving shared behavior or resources, inventory every producer and consumer. Centralization is incomplete while a consumer retains a parallel implementation or override path.

## 2. Apply Occam's razor

Choose the least powerful structure that keeps the behavior clear. Escalate only when the simpler level creates concrete duplication, coupling, or test difficulty:

1. edit existing straight-line code;
2. extract a local private helper;
3. reuse an existing canonical abstraction;
4. add a shared abstraction;
5. add a file, directory, registry, configuration layer, or framework.

For every escalation, identify the present requirement it solves. Do not add extension points, wrappers, factories, aliases, generic utilities, or configuration for hypothetical future use.

Prefer a little obvious repetition over an abstraction that merges different concepts. Remove repetition when one implementation can remain the clear canonical owner without mode flags, branching adapters, or leaky parameters.

Judge simplicity by the number of concepts, authorities, and navigation hops a reader must hold in mind, not by line count alone.

## 3. Shape files and directories

- Give each concept one discoverable owner. Place code beside the data or lifecycle it governs.
- Use concrete, domain-specific names. Avoid vague buckets such as `utils`, `helpers`, `misc`, `base`, or `manager` unless the repository already gives that name one precise meaning.
- Keep directory depth proportional to real domain boundaries. Do not create a package for one small implementation or mirror a hierarchy without adding ownership value.
- Do not split a file because of line count alone. Split only when parts have independent responsibilities, change for different reasons, and can expose a smaller stable boundary.
- Preserve established import paths unless the task explicitly permits migration. Treat re-exports as compatibility conveniences, not competing ownership declarations.
- When a public domain identity must remain, keep a thin subclass or adapter over the canonical core. Do not copy its validation, defaults, or state transitions into the compatibility surface.
- Keep related implementation, tests, schemas, and resource files predictably adjacent according to repository convention.

Make large files navigable in place when splitting would add indirection: document why related responsibilities remain together, use a precise module docstring, keep a consistent declaration order, and add sparse section markers for stable boundaries.

## 4. Keep logic direct

- Put validation before side effects and keep the happy path visible.
- Prefer explicit data flow and ordinary control flow over hidden mutation, callbacks, registries, metaprogramming, or boolean mode switches.
- Keep functions focused on one level of abstraction. Extract a helper only when it names a complete decision, lifecycle, transformation, or invariant—not merely several lines.
- Centralize lifecycle and cleanup rules with the resource owner. Make failure paths and state transitions as deliberate as the success path.
- Use existing domain types and contracts instead of parallel dictionaries, strings, or near-duplicate models.
- Delete dead branches, stale compatibility code, historical labels, and comments that only restate syntax when the contract allows it.
- Write comments for constraints, invariants, security boundaries, and non-obvious reasons. Do not narrate edit history.

Keep subclasses and test seams in mind: moving logic across methods can change override dispatch, monkeypatch targets, exception timing, or cleanup order even when outputs look identical. Keep lower layers independent of higher-level domain semantics.

## 5. Centralize configuration and resources

- Give each semantic unit one authoritative source. If two inputs can define the same behavior, define an explicit precedence or reject the combination before side effects; never rely on silent override order.
- Move the complete unit of behavior. Do not centralize stored text or data while leaving rendering, defaults, validation, or override semantics duplicated across consumers.
- Route every consumer through the same resolver or contract while allowing the consumer to retain its domain-specific orchestration.
- Preserve enough provenance to identify the resolved resource and verify result-affecting content. State explicitly what a version, digest, or reference does and does not cover.
- Validate packaged, generated, or embedded artifacts at their representation boundary: load resources, render declared variants, compile embedded code, and reject unsupported variables or shapes early.
- Test registry completeness in both directions: every packaged entry has a consumer contract, and every declared consumer reference resolves to an entry.

## 6. Reuse without obscuring ownership

Before deduplicating:

1. compare the complete semantics of both paths;
2. select the smallest existing contract that is genuinely canonical;
3. delegate directly, retaining a thin domain type or adapter only when its public identity matters;
4. preserve exception types, ordering, defaults, and observable hooks;
5. delete the superseded implementation and replace tests that encode only its removed internals;
6. retain or add contract tests at the shared boundary and regression tests for each caller's distinct behavior.

Do not create a third abstraction merely to connect two small implementations. If reuse requires many flags or conditionals, keep the paths separate and share only the genuinely identical primitive.

## 7. Verify the result

Review the diff as a new reader before running checks:

- Can a human or agent find the canonical owner from names and imports?
- Can the main execution path be followed without jumping through unnecessary layers?
- Does every new file, abstraction, option, and comment earn its cost now?
- Is the implementation smaller in concepts, not merely fewer lines?
- Does each behavior have one authority, with conflicting override paths removed or rejected?
- Do shared resources have complete consumer coverage and useful provenance?
- Did simplification preserve public behavior, subclass behavior, failure timing, and cleanup?
- Are naming, layout, and patterns consistent with neighboring code?

Run the narrowest relevant tests and static checks first, then broader repository checks in proportion to the affected boundaries. Report what changed, what passed, and any remaining risk.
