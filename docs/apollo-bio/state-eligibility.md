# STATE checkpoint × PerturbHD eligibility

Issue #415 is an offline compatibility audit. It does not run STATE, score a
model, read protected PerturbHD outcomes, or modify a frozen candidate index.

The formal report covers the reviewed eight-model STATE inventory against the
twelve tasks from one PerturbHDFreezeDecision v1 with status Ready. The
coordinator consumes PerturbHD only through its public high-level loaders:

~~~python
dataset_config = load_perturbhd_dataset_config(path)
tasks = load_perturbhd_tasks(dataset_config)
~~~

It then loads all eight packaged STATE bindings and their digest-verified public
mappings. The output is one StateEligibilityReport v1 containing exactly 96
ordered model/task rows.

## Row decisions

Each row records:

- complete perturbation coverage without filtering or reordering;
- train/validation overlap and reviewed test membership;
- cell-context and fixed X_hvg input compatibility;
- ordered STATE gene and PerturbHD phenotype identities;
- code, model-weight, input-data, and output license dispositions;
- immutable evidence identities and one explicit reason.

Statuses are exactly:

- eligible: every check passed;
- ineligible: at least one reviewed incompatibility exists;
- unresolved: no incompatibility is established, but required evidence is
  missing.

Ineligible takes precedence over unresolved. Structural failures such as a
non-Ready freeze, an incomplete model inventory, digest drift, or fewer than
twelve tasks stop generation before any report is written.

Axis compatibility is intentionally fail-closed. A reviewed
`phenotype_projection_digest` must link the ordered STATE gene axis to the
ordered PerturbHD phenotype axis. Without that separate evidence, an otherwise
compatible row is `unresolved`; matching dimensions or names are never treated
as proof of compatibility.

## Command

~~~bash
python scripts/run_state_eligibility.py \
  --dataset-config /path/to/perturbhd.yaml \
  --review-inventory /path/to/state-eligibility-reviews.json \
  --output-dir /path/to/evidence
~~~

The review inventory binds each model to a `model_spec_digest`, one optional
`phenotype_projection_digest`, and four independent license reviews: `code`,
`model_weights`, `input_data`, and `output`. Omitting the inventory leaves the
projection and all four license checks `unresolved`.

The dataset YAML contains only:

~~~yaml
type: perturbhd
freeze_root: /path/to/ready-freeze
~~~

The command writes state-eligibility-report.json atomically. It uses no GPU and
launches no inference process.

## Current external gate

The merged PerturbHD implementation intentionally refuses formal consumption
until its real freeze decision is Ready and names exactly twelve verified
units. Old manifests with machine-local paths, protected-label references, or
no matching Ready decision are not valid #415 evidence.
