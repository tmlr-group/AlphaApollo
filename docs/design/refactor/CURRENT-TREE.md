# Current Clean Foundation Tree

This is the implemented branch tree, not a future-state illustration.

```text
alphaapollo/
├── __init__.py
├── common/
│   ├── README.md
│   ├── __init__.py
│   ├── environment/
│   │   ├── __init__.py
│   │   └── base.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── api.py
│   │   ├── protocol.py
│   │   └── types.py
│   ├── execution/             # README-only migration anchors
│   │   ├── README.md
│   │   ├── tools/README.md
│   │   ├── sandbox/README.md
│   │   └── workspace/README.md
│   └── trajectory/README.md   # README-only migration anchor
├── reasoning/README.md
├── workflows/README.md
├── learning/README.md
├── evolving/README.md
└── schema/README.md

docs/design/refactor/
├── BASELINE.md
├── CURRENT-TREE.md
├── DEFERRED.md
├── MIGRATION-GUIDE.md
├── MIGRATION-MAP.md
├── OWNERSHIP.md
├── README.md
├── TARGET-TREE.md
└── VALIDATION.md

tests/
├── __init__.py
└── common/
    ├── __init__.py
    ├── test_environment.py
    ├── test_generation.py
    └── test_import_boundaries.py

third_party/README.md
```

The branch does not contain legacy `core`, trainer, rollout, reasoning,
execution, trajectory, verifier, schema implementation, examples, datasets, or
vendored verl. Those remain recoverable from their source refs and are ported by
owners rather than inherited silently.
