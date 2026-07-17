# Current Implemented Foundation Tree

This file records what the branch actually implements, distinct from the
proposal in `TARGET-TREE.md`.

```text
alphaapollo/common/
├── README.md
├── __init__.py
├── environment/
│   ├── __init__.py
│   └── base.py
└── generation/
    ├── __init__.py
    ├── api.py
    ├── protocol.py
    └── types.py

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

tests/common/
├── __init__.py
├── test_environment.py
├── test_generation.py
├── test_generation_facades.py
└── test_import_boundaries.py
```

Compatibility facades currently modified in place:

```text
alphaapollo/core/environments/informal_math_training/core.py
alphaapollo/core/environments/informal_math_evolving/core.py
alphaapollo/core/generation/api_generation.py
alphaapollo/reasoning/session_llm.py
```

No `common/execution`, `common/trajectory`, `learning`, or `evolving` package is
created by Group 0. Their target locations remain proposals until owner review.
