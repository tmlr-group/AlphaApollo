# LIBERO upstream and provenance boundary

`prepare_libero.py` has two explicit source modes. The metadata compatibility
path normalizes caller-supplied rows; the canonical checkout path generates
rows from the selected official `get_benchmark_dict()` API. Neither mode
vendors LIBERO source code, BDDL assets, initial-state files, or demonstration
HDF5 files, and neither downloads or starts the simulator.

Upstream surfaces describe different artifacts under different licenses:

- Official project: https://github.com/Lifelong-Robot-Learning/LIBERO
- The repository `LICENSE` covers the LIBERO code under MIT.
- The repository README states that the released LIBERO datasets use
  CC BY 4.0.
- The Hugging Face card at
  https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets declares
  Apache-2.0 in its metadata.

Those statements do not establish the license of every local or Hub metadata
export accepted by this preparer, nor do they establish that one license applies
equally to code, task descriptions, demonstrations, and a downstream metadata
table. The preparer therefore records `unverified` for dataset and original
content provenance by default. Callers may set explicit values only when their
selected source supplies the corresponding evidence.

`environment_version` is separate from source provenance. It is a required
build-time identity for the official LIBERO checkout or release used to execute
the prepared tasks. `source_revision` instead identifies the metadata source:
the resolved Hub revision for a Hub dataset, `local` for a local metadata file,
or the explicit/resolved Git revision for a canonical checkout. Row-level
provenance claims are retained in private `source_metadata` but cannot override
those build-level identities. Canonical rows do not accept caller-supplied task
fields, and checkout validation is mandatory for that path.

The official benchmark `Task` record uses `language` for the natural-language
instruction and a separate constant `problem="Libero"` field. The preparer
therefore preserves that official `problem` value as source metadata instead of
treating it as an instruction alias. For compatibility with older exports, a
non-`Libero` `problem` value is accepted as a fallback instruction only when no
higher-confidence instruction field is present. `get_task_demonstration()`
exposes a relative path rather than a distinct demonstration id; path-only rows
keep that path private and use a tagged opaque identity component without
fabricating provenance.
