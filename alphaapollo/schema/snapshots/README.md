# Schema ingest snapshots — provenance manifest

These committed `.jsonl` files are the **vendored, offline, reproducible** source for
`alphaapollo/schema/ingest.py` (`load_aime2024()` / `load_minif2f_lean4()`). They were
generated **once** by pulling the pinned HuggingFace datasets below; ingest reads them
offline so eval never hits the network at load/test time (XCUT-04, D-11/D-12).

This manifest resolves **OQ-1** (pin exact HF dataset ids + revisions + licenses) and
records the **OQ-2** standard-Budget mapping rationale.

## Pinned HuggingFace datasets (OQ-1)

| Snapshot file | HF dataset id | Split | Slice | Revision (commit sha) | Columns used | License |
|---|---|---|---|---|---|---|
| `aime2024_30.jsonl` | `HuggingFaceH4/aime_2024` | `train` | all 30 rows | `2fe88a2f1091` | `id, problem, answer, url, year` | Not declared on the HF card. AIME competition problems are © MAA (Mathematical Association of America); recorded here as **research / fair-use**. This is the canonical cached AIME-2024 slice (30 items). |
| `minif2f_lean4_10.jsonl` | `cat-searcher/minif2f-lean4` | `test` | first 10 rows in dataset order (deterministic) | `70a1249ce240` | `id, formal_statement, header, informal_stmt` | **MIT** |

Notes:
- The AIME id used here is `HuggingFaceH4/aime_2024` (the canonical cached 30-item set),
  **not** the `math-ai/aime24` example default that appears in
  `alphaapollo/data_preprocess/prepare_rl_training_data.py`.
- The miniF2F slice is the **first 10 rows of the `test` split in dataset order** — a
  stable, deterministic slice (no shuffling), so regeneration reproduces the same 10 items.

## Dependency legitimacy (T-04-02 / T-04-SC)

The HuggingFace `datasets` library is a **pre-existing repo dependency** — already declared
in `pyproject.toml` and imported in
`alphaapollo/data_preprocess/prepare_rl_training_data.py` (installed v4.5.0). No new or
typosquatted package was introduced for this ingest (Task 1 package-legitimacy gate cleared).

## Regenerating the snapshots

The snapshots are vendored and should change only with explicit review. To regenerate
from the pinned ids/revisions above:

```python
from datasets import load_dataset
import json
from pathlib import Path

snap = Path("alphaapollo/schema/snapshots")

aime = load_dataset("HuggingFaceH4/aime_2024", split="train", revision="2fe88a2f1091")
with (snap / "aime2024_30.jsonl").open("w", encoding="utf-8") as f:
    for ex in aime:
        f.write(json.dumps({
            "id": str(ex["id"]), "problem": ex["problem"],
            "answer": str(ex["answer"]), "url": ex.get("url", ""),
            "year": str(ex.get("year", "")),
        }, ensure_ascii=False) + "\n")

mf = load_dataset("cat-searcher/minif2f-lean4", split="test", revision="70a1249ce240")
with (snap / "minif2f_lean4_10.jsonl").open("w", encoding="utf-8") as f:
    for ex in mf.select(range(10)):
        f.write(json.dumps({
            "id": str(ex["id"]), "formal_statement": ex["formal_statement"],
            "header": ex.get("header", ""), "informal_stmt": ex.get("informal_stmt", ""),
        }, ensure_ascii=False) + "\n")
```

The optional `@pytest.mark.network` test in `tests/schema/test_ingest.py` re-pulls the live
datasets and diffs against these snapshots — upstream-drift detection for OQ-1 (skipped by
default; run with `pytest -m network`).

## OQ-2 — standard Budget B mapping (FROZEN §3.8 fields, no field added)

The ROADMAP standard budget **B** is *"up to 8 branches × 4k tokens + ≤8 tool/verifier calls
per problem."* The frozen §3.8 `Budget` contract is
`{max_dollars, max_wall_clock, max_gpu_s, max_tool_calls, per_branch_caps}` — it has **no**
direct token-count or branch-count field. Adding one would mutate the frozen cross-module bus
(forbidden). The mapping therefore uses only existing fields:

| Half of B | Frozen Budget field | Value |
|---|---|---|
| "≤8 tool/verifier calls" | `max_tool_calls` | `8` |
| "8 branches × 4k tokens" | `per_branch_caps` (flexible `dict`) | `{"branch_count": 8, "max_tokens_per_branch": 4000}` |

`per_branch_caps` is explicitly documented on the `Budget` model as the flexible carrier for
exactly this branch/token shape. No top-level Budget field is added; the contract is unchanged
(`git diff alphaapollo/schema/models.py` shows no Budget edit). This is the
`_standard_budget()` factory attached to every ingested `ProblemSpec` (and matches the
`tests/schema/conftest.py` standard-budget builder).
