# Target Tree

This is the Architecture proposal. A directory becomes frozen only after its
owner reviews the path and contract.

```text
alphaapollo/
├── common/                    # policy-free shared infrastructure
│   ├── environment/          # Group 0: minimal Env contract
│   ├── execution/            # ArtifactStore implemented; remaining areas owner review required
│   │   ├── tools/
│   │   ├── sandbox/
│   │   └── workspace/
│   ├── generation/           # Group 0 API; Learning owns GPU rollout
│   └── trajectory/           # Group 0 mechanism implemented; event semantics stay with emitters
├── reasoning/                # Solver, Verifier semantics, loop policy
├── schema/                   # minimum compatible records implemented; human freeze review pending
├── workflows/                # composition roots and user entry points
├── learning/                 # DataProto, rollout, reward, trainer
└── evolving/                 # evolution, memory, skills, agent policy

third_party/                  # owner-reviewed external dependencies only
```

Unimplemented owner areas contain README migration anchors only—no placeholder
Python package or copied legacy implementation. Each owner adds real contracts,
adapters, tests, and an approved migration-map row in its own PR.

## Rules

1. Common cannot import product-line implementations.
2. Product lines cannot import one another's concrete policy.
3. Schema contains only stable cross-boundary/persistent contracts.
4. Workflows selects and composes implementations.
5. Registries are per extension point, never universal.
