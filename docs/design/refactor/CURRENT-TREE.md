# Current Implemented Foundation Tree

This is the implemented branch tree, not a future-state illustration.

```text
alphaapollo/
├── __init__.py
├── schema/
│   ├── __init__.py
│   ├── enums.py
│   ├── refs.py
│   ├── models.py
│   ├── inference.py                # persistent inference manifest contracts
│   ├── export.py
│   ├── json/                       # eight generated compatibility snapshots
│   └── README.md
├── common/
│   ├── README.md
│   ├── environment/                # v2-compatible lifecycle
│   ├── generation/                 # API transport + safe inference capture
│   ├── execution/
│   │   ├── __init__.py
│   │   ├── artifact_store.py       # implemented large-object plane
│   │   ├── tools/README.md         # owner migration anchor
│   │   ├── sandbox/README.md       # owner migration anchor
│   │   └── workspace/README.md     # owner migration anchor
│   └── trajectory/
│       ├── __init__.py
│       ├── protocol.py             # sink/reader/query interfaces
│       └── store.py                # implemented JSONL audit plane
├── reasoning/README.md
├── workflows/README.md
├── learning/
│   ├── README.md
│   └── adapters/dataproto.py       # lazy restore into installed verl runtime
└── evolving/README.md

tests/
├── schema/                         # compatibility, round-trip, drift tests
└── common/
    ├── generation/                 # capture, policy, safe round-trip tests
    ├── execution/                  # ArtifactStore tests
    ├── trajectory/                 # append/replay/export tests
    ├── test_environment.py
    ├── test_generation.py
    └── test_import_boundaries.py

third_party/README.md

docs/design/refactor/                 # canonical RFC, ownership, migration, validation
```

The branch still contains no legacy `core`, trainer, GPU rollout, reasoning loop,
tool registry, sandbox/workspace implementation, examples, datasets, or vendored
verl. Product owners port those capabilities from pinned source revisions and
consume the implemented contracts rather than introducing parallel formats.
