# Drug perturbation task

## Task

Given one cell context and a frozen library of Tahoe compound-dose conditions, rank every condition
by how urgently its virtual-cell prediction should be verified. A hidden positive is a condition
where released `ST-HVG-Tahoe` predictions are no better than the no-change baseline on measured
differential expression.

In ML terms, this is **budgeted model-failure retrieval**:

| Biology | ML contract |
| --- | --- |
| cell context | query |
| compound + dose | gallery item |
| STATE predicted response | public candidate feature |
| measured Tahoe differential expression | evaluator-only target |
| STATE MSE ≥ no-change MSE | hidden positive |
| verification budget | top-k retrieval budget |

The application value is experimental triage. Wet-lab validation or a second specialist model is
spent first on compound-dose conditions where the virtual cell is most likely to be misleading,
without exposing measured response labels to the Agent.

This is not yet the formal D1 drug-hit benchmark in `design.md` §5.2. It evaluates reliability of a
real perturbation model, not therapeutic activity, and must not be described as hit discovery.

## Data and model

- Data: public Tahoe-100M drug metadata plus released per-condition measured/predicted DE summaries.
- Model: Arc Institute `ST-HVG-Tahoe`; task preparation records the model revision, model-artifact
  digest, result-table digest, and metadata digest.
- Public task: candidate identity, compound, dose, canonical SMILES/PubChem ID, and STATE prediction
  summaries.
- Private evaluator: STATE loss, no-change loss, and the derived failure label.

The preparer never places the three private fields in `DrugPerturbationTask`. Candidate coverage and
order are frozen before labels are attached.

## Tools

Two label-free tools are available through the canonical `BioToolSandbox`:

- `compound_profile`: canonical SMILES, molecular formula, a bounded RDKit 2D SVG, molecular
  weight, LogP, TPSA, hydrogen-bond counts, rotatable bonds, rings, fraction Csp3, and Morgan
  fingerprint bit count.
- `compound_similarity`: Morgan radius-2, 2,048-bit Tanimoto similarity between task-visible
  candidates.

The composition root binds the chemical catalog and digest-pinned RDKit image. The Agent can name
only frozen candidate IDs; it cannot supply SMILES, paths, code, image, RDKit options, or labels.
Missing and invalid structures are explicit dispositions. Every successful call returns the normal
Bio sandbox receipt and evidence artifact.

## Real smoke test

Build the fixed RDKit image with `examples/bio/build_chemistry_image.sh`, then run
`examples/bio/drug_perturbation_smoke.py` with paths to the public STATE summary, Tahoe drug
metadata, released model artifact, and the digest-pinned image printed by the build. The smoke test
fails unless task preparation and both sandboxed RDKit operations succeed.

## Recorded evolution run

`examples/bio/drug_evolution.py` runs the frozen task through the repository's external-Agent
ranking loop. The recorded `apollo-bio-drug-gpt56-high-15r-20260822` bundle used
`gpt-5.6-sol`, high reasoning, and 15 proposal rounds. The Agent received public STATE summaries,
task-bound RDKit tools, and aggregate Recall@5% feedback; candidate-level failure labels remained
inside a digest-pinned, network-disabled evaluator.

Under the same top-37 budget, the VC-only effect-RMS ranking recovered 3 of 11 hidden failures
(Recall@5% 0.273). The accepted AlphaApollo head recovered 6 of 11 (0.545): +0.273 absolute and
+100% relative. Rejected rounds were rolled back. This is measured model-failure retrieval, not a
claim about therapeutic activity.

## Acceptance

1. The public task contains the complete selected context and no measured losses or labels.
2. Model/data/artifact digests are stable and recorded.
3. Unknown, duplicate, malformed, missing-structure, and non-finite inputs fail or disposition
   explicitly.
4. RDKit runs in a network-disabled, read-only, non-root canonical sandbox and returns receipts.
5. The real-data smoke reports candidate/compound/failure counts and a reproducible baseline.
6. A claimed AlphaApollo lift requires a complete recorded trajectory whose accepted score is
   strictly greater than the matched VC-only baseline.
