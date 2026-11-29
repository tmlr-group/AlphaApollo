# Small test subset for Agent-only and Agent+STATE

This entry point prepares real data and a paired task list for a small Agent-only
versus Agent+STATE test. It does not run agents and makes no model calls.

- Start with **K562: 100 genes × 5 Hallmarks × 1 repeat × 2 methods = 10 tasks**.
- Then use the same split for all four contexts: **40 tasks**.
- Only `agent_only` and `agent_state` appear in the prepared task list.

Use these exports when binding a two-arm runner, prompt builder and grader. The
[Mini_Cell allocation runner](../minicell/allocation/README.md) has no Agent-only arm,
and its historical bank, 1,353-gene prompt and grading hashes cannot accept this
split.

## Fixed split

Selection never reads effects. For each context:

1. The packaged, digest-verified **few-shot** STATE mapping defines TRAIN membership.
2. Remove `non-targeting` from candidate genes.
3. Exclude the 100 historical Mini_Cell K562 candidates from DEV and TEST.
4. Rank the remaining held-out genes by SHA-256 of `42:<cell>:<gene>`, with gene ID
   as a tie breaker.
5. Assign the first `floor(N / 7)` to DEV and the next 100 to small TEST. Reserve the
   remainder for later TEST expansion.

All cells and guides for a gene inherit that gene's partition in the same context.
STATE may have seen the gene in other contexts during few-shot training.
This design evaluates held-out perturbations within a known cell context.

| Context | STATE TRAIN genes | DEV genes | Small TEST genes | Reserved TEST genes | Excluded historical genes | TEST / all mapped genes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K562 | 415 | 124 | 100 | 644 | 100 | 7.23% of 1,383 |
| RPE1 | 438 | 151 | 100 | 810 | 0 | 6.67% of 1,499 |
| HepG2 | 395 | 135 | 100 | 710 | 0 | 7.46% of 1,340 |
| Jurkat | 453 | 154 | 100 | 830 | 0 | 6.51% of 1,537 |
| Total | 1,701 | 564 | 400 | 2,994 | 100 | 6.95% of 5,759 gene/context pairs |

These denominators count the STATE mapping after removing controls. They differ
from the official PerturbHD split. This subset has its own split identity.
DEV is used for configuration choices. TEST and reserved TEST remain grader-only.
Keep each gene's partition fixed when adding Hallmarks or repeats.

The five Hallmarks cover inflammation (`TNFA_SIGNALING_VIA_NFKB`), stress
(`HYPOXIA`), metabolism (`CHOLESTEROL_HOMEOSTASIS`), cell cycle (`G2M_CHECKPOINT`),
and protein folding (`UNFOLDED_PROTEIN_RESPONSE`). Each ID starts with `HALLMARK_`.
They are selected by biological topic, without using measured TEST performance.

## Settings and entry point

- [K562 first-pass YAML](../configs/test-subset-k562.yaml): 10 planned tasks.
- [Four-context YAML](../configs/test-subset.yaml): 40 planned tasks.
- [Frozen four-context manifest](state-fewshot-small.json): actual gene lists,
  source revisions, mapping digests, DEV, TEST reserve and paired task index.
- [Preparation implementation](../prepare_test_subset.py): consumes both YAMLs.

The small study uses five of 50 Hallmarks and one repeat. A four-context study
with 50 Hallmarks, three repeats and two methods has 1,200 tasks.
The 40-task subset is 1/30 of that planned task count.
Keep 100 candidates so a top-2% hit set contains two genes. At a 5% experimental
selection budget, each method selects five genes per Hallmark.
The runner must enforce identical candidate order, evidence and selection budget.
LLM token limits and STATE inference budgets belong to the execution config;
these preparation YAMLs do not allocate tokens or perform inference.

Run from the checkout root with Python, PyYAML, Pydantic, pandas and pyarrow.

- Set `BIO_K562_EFFECTS` to the real K562 measured Hallmark table. The source needs
  `pert`, `pheno`, `mean_diff`, and complete selected pairs.
- Use a new output root. The commands reject existing output files/directories.
- On a shared Slurm cluster, execute data preparation in a compute job, not on the
  login node.

```bash
set -euo pipefail
: "${BIO_SUBSET_ROOT:?Set a new output root}"
: "${BIO_K562_EFFECTS:?Set the K562 measured effect Parquet}"
mkdir -p "$BIO_SUBSET_ROOT"
python -m examples.bio.prepare_test_subset prepare \
  --config examples/bio/configs/test-subset-k562.yaml \
  --output "$BIO_SUBSET_ROOT/manifest.json"
python -m examples.bio.prepare_test_subset export \
  --manifest "$BIO_SUBSET_ROOT/manifest.json" --cell k562 \
  --source "$BIO_K562_EFFECTS" --output "$BIO_SUBSET_ROOT/k562"
python -m pytest -q tests/integration/examples/bio/test_test_subset.py
```

For four contexts, prepare with `test-subset.yaml` instead. Export each context
with its own measured source and a distinct output directory.

## Acceptance

Preparation must reproduce the committed gene lists. The tests also verify that
the K562-only YAML produces exactly the same K562 partition and ten paired tasks.
TRAIN, DEV, TEST, historical exclusions and reserves must be disjoint per context.

Each successful export ends with `receipt.json`. It records source filename/hash,
the full split manifest, output hashes and row counts. Missing pairs, duplicate
pairs, nonfinite effects and edited manifests fail before publishing output.
The exporter creates these files:

| File | Consumer | Expected K562 rows |
| --- | --- | ---: |
| `public/candidates.json` | Both methods: same ordered TEST genes and Hallmarks | 100 genes |
| `public/train.parquet` | Both methods: measured TRAIN evidence | 2,075 |
| `private/dev.parquet` | DEV grader | 620 |
| `private/test.parquet` | TEST grader after predictions are frozen | 500 |
| `receipt.json` | Operator: data provenance and completeness | N/A |

- Give agents only the `public/` directory. The `private/` directory is created
  with mode `0700`; filesystem permissions still allow its owner to read it.
- Run the grader separately, and exclude private tables from agent mounts and tools.
- Exports carry `subset_split`; the source `split-1`, `split-2`, `split-3` columns
  are omitted to prevent downstream code from silently applying a different split.
- These files contain Hallmark effects, not raw single-cell expression matrices.

Accept the later experiment when all 10 K562 tasks, or all 40 four-context tasks,
return valid predictions for the complete candidate axis:

1. Archive predictions and their hashes before grading.
2. Grade top-2% hits within these 100 candidates, with a five-gene selection budget.
3. Report paired method scores for the same tasks.

One repeat serves a quick test; use additional repeats for variability estimates.
