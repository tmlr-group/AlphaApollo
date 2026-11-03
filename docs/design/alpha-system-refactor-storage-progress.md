# Shared storage consumer acceptance

Apollo keeps its two-MiB evidence-read ceiling, 128-record limit, registry/access
policy, JSON readers and recovery authority. Bounded descriptor reads and atomic
JSON writes now delegate to Core. This also fixes the inherited predictable
`.tmp` symlink issue reproduced against the prior writer, without changing JSON
serialization or persisted record schemas.

The frozen Core `3bedeaa6` wheel passed 43 storage and memory tests independently
on Python 3.12.14; the same source passed on Python 3.13.18. All 41 package files
match the Git archive. Wheel SHA-256:
`066ebe19dec6c6689f698c0bb5d8bde255f9b0d120d43d3ea0dfe9cd81c3e54b`.

Against that installed provider, all 280 Apollo workbench and lexical-memory
consumer tests passed on Python 3.13.18 in 80.29 seconds, with no skips. This
covers real child cleanup, conversation persistence, permission/admission,
read-only evidence, interrupted execution and recovery. Evidence label:
`core-storage-workbench`. Source bytes were unchanged throughout the run.

The writer opens only an already authorized parent without following substituted
ancestor links, uses a unique exclusive private temporary file, and syncs before
and after atomic replacement. Concurrent complete writes are safe; no application
transaction or lost-update protection is implied. If directory sync fails after
replacement, an exception remains visible and callers must inspect/reconcile
state rather than assuming no write occurred.
