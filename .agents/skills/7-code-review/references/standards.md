# Standards heuristics

Use these prompts only when a structural problem affects the reviewed change. Verify concrete impact and respect the repository's standards. A heuristic alone is not a defect.

- Mysterious names: does a name obscure the actual behavior or contract?
- Duplicated logic: is the same rule maintained in multiple places that can diverge?
- Feature envy: does behavior repeatedly reach through another object's internals?
- Data clumps: do coupled values travel together without a clear owner?
- Primitive obsession: can invalid domain values reach behavior unchecked?
- Repeated switches: does repeated dispatch logic drift between callers?
- Shotgun surgery: does one behavior change require many synchronized edits?
- Divergent change: are unrelated responsibilities forced to change together?
- Speculative generality: are unused abstractions, hooks, or parameters expanding the requested change?
- Message chains: do callers depend on an unnecessary internal navigation path?
- Middle men: does a layer only forward calls without a useful responsibility?
- Refused bequest: does an implementation violate the contract its callers rely on?

Recommend the smallest correction that addresses the observed impact, rather than mechanically extracting classes, types, or frameworks.
