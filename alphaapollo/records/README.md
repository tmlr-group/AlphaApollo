# Records module map

Versioned trajectory logs, environment captures, workflow results, checkpoints, and run summaries.

| Owner | Responsibility |
| --- | --- |
| [trajectory/episode.py](trajectory/episode.py), [events.py](trajectory/events.py) | Episode records, versioned trajectory events, and persistence contracts. |
| [trajectory/store.py](trajectory/store.py) | Append-only JSONL trajectory log with `ArtifactStore`-backed blob offload. |
| [trajectory/recorder/](trajectory/recorder/) | Episode recording, capture sanitization, sinks, and typed replay read-back. |
| [trajectory/metrics.py](trajectory/metrics.py) | Evaluation and cost metrics rebuilt from durable trajectory evidence. |
| [trajectory/schemas/](trajectory/schemas/) | Packaged JSON schemas and compatibility imports for trajectory events. |
| [workflow/models.py](workflow/models.py), [summary.py](workflow/summary.py) | Workflow inputs, step/selected outputs, `RunRecord`, and summary rows. |
| [workflow/storage.py](workflow/storage.py), [checkpoints.py](workflow/checkpoints.py) | Durable workflow persistence, historical read-back, and atomic step checkpoints. |
| [_json.py](_json.py) | Immutable JSON value helpers shared across configuration and durable records. |

Execution orchestration lives in [workflows/](../workflows/README.md); this package defines only data contracts and persistence.
See [implementation ownership](../../docs/architecture/layout.md).
