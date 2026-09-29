# STATE readout validation

Related work: [mapper audit #587](https://github.com/tmlr-group/AlphaApollo/issues/587)
and [experiment tracker #530](https://github.com/tmlr-group/AlphaApollo/issues/530).
Mini_Cell and the K562 single-phenotype development task have different populations
and fitting recipes. Do not pool their results.

## Workflow

1. Freeze candidates and the hit definition.
2. Verify matrix identity and numerical space before inference.
3. Select the readout on TRAIN and retain outer-fold predictions.
4. Compare prediction error, readout error and sampling precision separately.
5. Freeze the environment before comparing Agent policies at equal budgets.
6. Grade once on an evaluation population not used to choose the changes.

## Candidates

`inputs.candidate_scope: model_test` is the new default. It intersects the benchmark
validation population with the checkpoint's declared test membership **in the task
cell context**. `all_supported` explicitly reproduces the broader model-axis slice.
Both modes write `private-preparation/candidate-audit.json`, including excluded
candidates and reasons. Model TRAIN membership and mapper TRAIN labels are separate
concepts. A model-test perturbation may have been seen in another cell context.

Labels retain the full benchmark validation population's signed top-2% definition,
including ties. The compatibility slice must retain its official hits or preparation
fails. Budget size uses the selected population. Neither slice is a leaderboard
result. Selection does not optimize against which genes are known positives.

## Matrix identity

A release now needs `expression-manifest.json` beside `eval_best.ckpt`. It binds both
real and predicted matrix hashes, named ordered features, cell context, control,
checkpoint/public-source identity, and the declared numerical space. The associated
`expression-source-evidence` file is also hashed and checked.

After verifying the source space, create the declaration:

```bash
python -m alphaapollo.data_preprocess.bio.expression_identity \
  --model-dir "$BIO_STATE_MODEL_DIR" \
  --binding "$BIO_STATE_MODEL_BINDING" \
  --expression-space checkpoint_native_X_hvg \
  --source-evidence source-audit.json
```

This command checks the files and records an operator declaration. It does **not**
prove normalization history from values or gene names. Evidence must state what
was independently verified and what was only sampled. Never guess a space or
apply another normalization just to pass the check.

Legacy numeric axes are refused. Migrate a copy only after verifying the ordered
source/checkpoint axis; preserve the original digest and the migration evidence.
Image builds patch cell_load to read the declared AnnData index, including named
and categorical indices. Missing declarations fail instead of producing fake
barcodes. This fixes future reads; it cannot recover old aliases without their
source data. Keep source row aliases separate from true cell barcodes. Generated repetitions
may share a source alias; the STATE adapter gives them unique prediction-row IDs
and retains `source_obs_name`. These IDs are not biological replicates.

The current container operation checks basal identity before STATE and writes the
same expression contract into output `uns['apollo_expression']`. Production
readouts require it. Rebuild the STATE image and pin its new digest before using
this contract; an old image is not upgraded by changing a host file. Existing
output directories must not be silently reused after changing the candidate set.

## Readout fitting

`target_scoring` keeps `method: train_ridge` and the alpha grid. It adds:

```yaml
cv_folds: 5
cv_seed: 42
standardize: true
```

Each inner fold fits its own scaler and Ridge. Outer folds assess that entire
selection procedure. The final model is refitted on all available TRAIN rows;
only numeric coefficients are frozen. `standardize: false` is a deliberate
unscaled-Ridge control, not an automatic response to a disappointing TEST score.

Reports retain training R² for compatibility, label it in-sample, and add OOF R²,
MSE, Spearman correlation, a fold-wise TRAIN-mean baseline, prediction dispersion
and whether alpha reaches a grid boundary. Full OOF labels/predictions are private
coordinator artifacts and are not included in tool replies. Choosing between
recipes using their OOF results still needs independent evaluation afterward.

Scores are predicted mean differences, **not hit probabilities**. Dispersion
between STATE calls is **not** a calibrated biological confidence interval.

## Experiments and stop conditions

Freeze a small recipe comparison on TRAIN. Then cross predicted/measured feature
sources with predicted/measured TRAIN heads. Hold candidates, basal cells,
checkpoint, control subtraction and inference window fixed. Report ranking and
numeric error separately. Subsampling a saved 64-cell output measures sampling
precision; it does not simulate a native 8-cell forward pass.

A stable wrong response direction requires input/checkpoint investigation. More
samples or a larger score cannot repair it. Readout calibration must be learned
from TRAIN holdout predictions, never from named missed evaluation hits.

Only after this diagnosis compare fixed allocation, dynamic greedy allocation,
Agent and Agent+tools. Use one frozen scorer for the allocation comparison; study
Agent reranking separately. Count malformed final answers as failures and denied
STATE calls separately from completed GPU work. Never silently fill an incomplete
ranking to manufacture a successful Agent result.

The revised prompt states the exact output count and string type for scratchpad.
This is a contract clarification, not evidence that model-side output failures
have disappeared. A new live run is required to measure that rate.
