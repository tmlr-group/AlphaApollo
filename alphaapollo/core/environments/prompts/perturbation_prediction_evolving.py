# ------------- Perturbation Prediction Evolving prompts -------------
#
# This module is intentionally isolated from the existing math and circle
# packing prompts. It defines the task contract for OpenProblems perturbation
# prediction and adds a one-shot reference episode that policy and verifier
# agents can use as a concrete baseline.


REFERENCE_EPISODE = """
Reference episode (one-shot baseline):
- Dataset subset: debug subset with 16 held-out cell type-compound rows and 256 genes.
- Example query row: id=0, cell_type=B cells, compound=TIE2 Kinase Inhibitor.
- Full benchmark shape: each test row needs one gene-response vector with 5317 values.

Baseline strategy:
1. Read train_h5ad and id_map.csv.
2. Use train.layers["clipped_sign_log10_pval"] as y_train.
3. Compute global_mean, compound_mean[sm_name], and cell_type_mean[cell_type].
4. For each row in id_map.csv, predict compound_mean + cell_type_mean - global_mean.
5. If a group mean is missing, fall back to the available cell type mean, compound mean, then global mean.
6. Write prediction.h5ad with rows in exactly the same order as id_map.csv and store predictions in layer "prediction".

Observed debug metrics for this baseline:
- pearson: 0.1927
- cosine: 0.2059
- rmse: 0.7220
- mae: 0.5449

Gene-level snippet for the example query row:
- AAK1: pred -0.5623, true -0.5285
- AAMP: pred 0.0398, true 0.2435
- AASDH: pred -0.0063, true -0.4840
- AASDHPPT: pred 0.2497, true -0.0079
- AATF: pred -0.3269, true -0.4377

Lesson:
This is a valid but weak baseline. Improve it with ridge regression, LightGBM,
XGBoost, a small MLP, SMILES features, gene-level statistics, per-cell-type or
per-compound specialization, normalization, ensembles, or pseudo-labeling.
"""


PERTURBATION_PREDICTION_TASK_SPEC = """
Your question:
{question}

Task:
Predict the differential gene-expression response caused by a small-molecule
perturbation for held-out cell type-compound pairs.

Input-output contract:
- Input row: one pair from id_map.csv, consisting of cell_type and sm_name.
- Output row: one vector of length n_genes, aligned to train_h5ad.var_names.
- Full task output: an n_test_obs x n_genes prediction matrix.
- Target layer: {target_layer}
- Prediction layer to write: {prediction_layer}
- Reward objective: maximize OpenProblems-aligned prediction metrics, especially
  correlation/cosine-style agreement with the hidden test response. Lower RMSE
  and MAE are also better.

Policy-visible files:
- train_h5ad: {train_h5ad}
- id_map_csv: {id_map_csv}
- dataset_summary_path: {dataset_summary_path}
- output_dir: {output_dir}

Dataset metadata:
- use_debug: {use_debug}
- n_train_obs: {n_train_obs}
- n_test_obs: {n_test_obs}
- n_genes: {n_genes}

Important leakage rule:
The test target values are hidden labels for the checker. Policy code should
not inspect any target layer from de_test.h5ad even if a local debug file
contains it. Generate predictions from train_h5ad, id_map.csv, safe summaries,
and features derived from training metadata only.

Required prediction artifact:
- Create a prediction h5ad file, normally output_dir/prediction.h5ad.
- The prediction matrix must have shape n_test_obs x n_genes.
- Row order must match id_map.csv exactly.
- Gene order must match train_h5ad.var_names exactly.
- Store the prediction matrix in layer "{prediction_layer}".
- Include cell_type and sm_name in obs when possible.

Final answer JSON format:
{{"prediction_file": "/absolute/path/to/prediction.h5ad", "method_name": "short_name", "notes": "brief method summary"}}

Reference episode:
{reference_episode}

Search protocol:
- Start from the reference baseline if no better idea is available.
- Use <perturbation_data_summary> early if you need compact dataset metadata.
- Use <perturbation_baseline> to create a guaranteed valid baseline prediction.
- Use <perturbation_validate> to compare candidate methods on train-only
  validation splits before checking against the hidden test labels.
- Use <perturbation_model> for simple linear/ridge models with one-hot and
  optional SMILES basic features.
- Use <python_code> for custom feature engineering, ensembles, or methods not
  covered by the deterministic tools.
- Keep track of each candidate's preprocessing, features, model, validation
  metrics, and failure reason.
- Use checker feedback from previous rounds to improve the next method instead
  of repeating the same baseline.
- Submit <answer> only after creating a valid prediction file.

Available action tools:
1. <python_code>...</python_code>
   Run custom Python code. Use this when the built-in deterministic tools are
   not expressive enough.
2. <perturbation_plan>{{"proposed_mutation": "ridge_alpha0.1_onehot", "expected_next_tool": "perturbation_validate", "reason": "short rationale"}}</perturbation_plan>
   Record a structured plan for this round. This does not train or evaluate a model.
3. <perturbation_data_summary>{{"show_examples": 5, "show_genes": 10}}</perturbation_data_summary>
   Return safe train/id_map metadata without reading hidden test labels.
4. <perturbation_baseline>{{"method": "additive_mean", "output_name": "baseline.h5ad", "run_checker": true}}</perturbation_baseline>
   Create a prediction file using one of: zeros, global_mean, cell_type_mean,
   compound_mean, additive_mean.
5. <perturbation_validate>{{"method": "additive_mean", "split_by": "random", "n_holdout": 64, "seed": 0}}</perturbation_validate>
   Evaluate a method on a train-only holdout split. For model validation, use
   method/model_type "ridge" or "linear" and features such as
   ["cell_type_onehot", "compound_onehot", "smiles_basic"].
6. <perturbation_model>{{"model_type": "ridge", "alpha": 1.0, "features": ["cell_type_onehot", "compound_onehot"], "output_name": "ridge.h5ad", "run_checker": true}}</perturbation_model>
   Train a simple linear or ridge multi-output model and write prediction.h5ad.
7. <perturbation_prediction_check>{{"prediction_file": "/absolute/path/to/prediction.h5ad"}}</perturbation_prediction_check>
   Deterministically check a prediction file and return metrics.
"""


PERTURBATION_STAGE_POLICY_TEMPLATE = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Previous candidate solutions and feedback:
{previous_solutions}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

Stage protocol for this round:
- Stage 0, Understand/Plan: analyze the task, the reference episode, previous
  results, and current history. Output a structured plan or request safe data
  metadata. Do not train, check, or answer.
- Stage 1, Validate/Select: run train-only validation for exactly one planned
  method or mutation. Do not create the final prediction artifact yet.
- Stage 2, Generate/Check: generate a prediction h5ad file and make sure it is
  checked by the deterministic checker. This stage must create or check a
  candidate with a checker score.
- Stage 3, Commit/Reflect: submit the best valid prediction_file JSON. Include
  a short note with the result and the suggested next mutation.

Current stage:
{stage_block}

Candidate commit context:
{candidate_commit_context}

First reason inside <think> </think>.
Then choose exactly one allowed action for the current stage.
"""


PERTURBATION_STAGE_BLOCKS = {
    0: """
Stage 0 - Understand/Plan.
Goal: read the params_used and score from the previous round (in the
Previous candidate solutions block above), then propose a CONCRETE,
DIFFERENT set of hyperparameters for this round.

Exploration rules (HARD requirements):
- If a previous round exists, your proposed_mutation MUST change at least one
  of {{model_type, alpha, features}} compared to params_used.
- Examples of valid mutations: "alpha 1.0 -> 0.1", "add smiles_basic to features",
  "drop compound_onehot", "switch ridge -> linear".
- Generic strings like "use ridge with better features" are NOT acceptable.
- Untried alpha values to consider: {{0.01, 0.1, 1.0, 10.0, 100.0}}.
- Untried feature subsets to consider: any non-empty subset of
  ["cell_type_onehot", "compound_onehot", "smiles_basic"].
- Untried model_type values: {{ridge, linear}}.

Allowed actions:
1. <perturbation_plan>{{"current_best": "score and method_name from previous round (or none if round 0)", "previous_params": "params_used from the previous round verbatim", "proposed_mutation": "explicit before -> after for at least one hyperparameter", "next_params": {{"model_type": "...", "alpha": ..., "features": [...]}}, "expected_next_tool": "perturbation_validate", "reason": "1-2 sentence justification grounded in the previous score"}}</perturbation_plan>
2. <perturbation_data_summary>{{"show_examples": 5, "show_genes": 10}}</perturbation_data_summary>
Forbidden: <answer>, <perturbation_model>, <perturbation_baseline>,
<perturbation_prediction_check>, and <python_code>.
""",
    1: """
Stage 1 - Validate/Select.
Goal: validate one candidate strategy using train-only data, based on the Stage
0 plan and previous results.
Allowed action:
1. <perturbation_validate>{{"method": "ridge", "model_type": "ridge", "alpha": 1.0, "features": ["cell_type_onehot", "compound_onehot"], "split_by": "random", "n_holdout": 64, "seed": 0}}</perturbation_validate>
Forbidden: <answer>, <perturbation_model>, <perturbation_baseline>,
<perturbation_prediction_check>, and <python_code>.
""",
    2: """
Stage 2 - Generate/Check.
Goal: create one prediction h5ad file and get deterministic checker feedback.

Allowed actions (choose ONE):
1. <perturbation_model>{{"model_type": "ridge", "alpha": 1.0, "features": ["cell_type_onehot", "compound_onehot"], "output_name": "candidate.h5ad", "run_checker": true}}</perturbation_model>
2. <perturbation_baseline>{{"method": "additive_mean", "output_name": "baseline.h5ad", "run_checker": true}}</perturbation_baseline>
3. <perturbation_prediction_check>{{"prediction_file": "/absolute/path/to/prediction.h5ad"}}</perturbation_prediction_check>
4. <python_code>YOUR CODE (use the template below)</python_code>

Option 4 is STRONGLY RECOMMENDED for exploring beyond ridge/linear.
You MUST use the following code template. Only replace the section marked
"### YOUR MODEL CODE HERE ###". Do NOT modify Section A or Section C.

```python
# ===== Section A: Data Loading (DO NOT MODIFY) =====
import os, numpy as np, pandas as pd, anndata as ad
from pathlib import Path

# IMPORTANT: Copy the EXACT paths from "Policy-visible files" in the task spec above.
train_h5ad_path = "COPY_TRAIN_H5AD_PATH_FROM_TASK_SPEC"
id_map_csv_path = "COPY_ID_MAP_CSV_PATH_FROM_TASK_SPEC"
output_dir = "COPY_OUTPUT_DIR_PATH_FROM_TASK_SPEC"

train = ad.read_h5ad(train_h5ad_path)
id_map = pd.read_csv(id_map_csv_path)
y_train = np.asarray(train.layers["clipped_sign_log10_pval"], dtype=np.float64)
gene_names = list(train.var_names)
n_genes = len(gene_names)
n_test = id_map.shape[0]
train_obs = train.obs.reset_index(drop=True)
# Available columns in train_obs: cell_type, sm_name, SMILES, ...
# Available columns in id_map: id, cell_type, sm_name

# ===== Section B: Model Training & Prediction =====
### YOUR MODEL CODE HERE ###
# You must produce: prediction_matrix (np.ndarray, shape = (n_test, n_genes))
# Use train_obs, y_train, id_map, gene_names, n_genes, n_test as inputs.
#
# IMPORTANT: y_train shape is (n_train, n_genes) — it is 2D multi-output!
# For single-output models (GradientBoosting, MLP, KNN), you MUST either:
#   - Use sklearn.multioutput.MultiOutputRegressor(model) to wrap them
#   - Or loop over genes: for g in range(n_genes): model.fit(X, y_train[:,g])
# Ridge and LinearRegression natively support multi-output, no wrapping needed.
#
# Example methods you can try:
# - from sklearn.ensemble import GradientBoostingRegressor
# - from sklearn.neighbors import KNeighborsRegressor
# - from sklearn.neural_network import MLPRegressor
# - from sklearn.decomposition import TruncatedSVD
# - from sklearn.linear_model import Ridge (with different alpha/features)
# - Weighted ensemble of multiple models
# - Per-cell-type or per-compound specialization
#
# Available libraries: numpy, pandas, scipy, sklearn, anndata, h5py
# NOT available: rdkit, lightgbm, xgboost, torch

### END YOUR MODEL CODE ###

# ===== Section C: Output Writing (DO NOT MODIFY) =====
prediction_matrix = np.asarray(prediction_matrix, dtype=np.float64)
assert prediction_matrix.shape == (n_test, n_genes), f"Shape mismatch: {prediction_matrix.shape} != {(n_test, n_genes)}"
Path(output_dir).mkdir(parents=True, exist_ok=True)
out_path = os.path.join(output_dir, "candidate.h5ad")
obs_df = pd.DataFrame({"cell_type": id_map["cell_type"].astype(str).values, "sm_name": id_map["sm_name"].astype(str).values}, index=pd.Index([str(x) for x in id_map["id"]], dtype=str))
var_df = pd.DataFrame(index=pd.Index(list(train.var_names), dtype=str))
output = ad.AnnData(X=np.zeros_like(prediction_matrix), obs=obs_df, var=var_df, layers={"prediction": prediction_matrix}, uns={"dataset_id": "perturbation_prediction", "method_id": "python_code"})
output.write_h5ad(out_path)
print(f"Written: {out_path}, shape={prediction_matrix.shape}")
```

Replace TRAIN_H5AD, ID_MAP_CSV, OUTPUT_DIR with the actual paths
from the task spec above. Then replace "### YOUR MODEL CODE HERE ###" with
your model implementation that produces prediction_matrix.

Forbidden: <answer>, <perturbation_validate>, <perturbation_data_summary>.
""",
    3: """
Stage 3 - Commit/Reflect.
Goal: submit the best valid prediction artifact found this round. Use the
prediction_file shown in Candidate commit context when it contains a valid
checked candidate. Do not invent a path and do not switch to a new method in
this stage. The answer must be a JSON object with prediction_file, method_name,
notes, and optionally next_round_suggestion.
Allowed action:
1. <answer>{{"prediction_file": "/absolute/path/to/prediction.h5ad", "method_name": "short_method_name", "notes": "checker score and selection reason", "next_round_suggestion": "one concrete mutation for the next round"}}</answer>
Forbidden: all tool calls. Do not use \\boxed{{...}}.
""",
}


PERTURBATION_PREDICTION_TEMPLATE_NO_HIS = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Now it is your turn to respond to the current step.
First reason inside <think> </think>.
At early steps, prefer <python_code> that creates at least one valid
prediction.h5ad and prints a compact JSON summary with candidate method names,
local validation metrics, and the prediction_file path.
After thinking, choose exactly one action:
1. <python_code>...</python_code>: Write pure Python 3 code to train/evaluate a method and write a prediction file.
2. <perturbation_data_summary>...</perturbation_data_summary>: Inspect safe dataset metadata.
3. <perturbation_baseline>...</perturbation_baseline>: Generate a simple baseline prediction file.
4. <perturbation_validate>...</perturbation_validate>: Run train-only validation for a candidate method.
5. <perturbation_model>...</perturbation_model>: Train a linear/ridge model and write a prediction file.
6. <perturbation_prediction_check>...</perturbation_prediction_check>: Submit the prediction_file JSON for deterministic checking.
7. <answer>...</answer>: Submit the final prediction_file JSON only. Do not include explanation inside <answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_NO_TOOL_NO_HIS = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Now reason inside <think> </think>, then submit a final prediction artifact
description only inside <answer>...</answer>. Do not include reasoning inside
<answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_NO_HIS = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Previous candidate solutions and feedback:
{previous_solutions}

Use the previous feedback to improve the method. Prefer candidates with better
checker metrics and valid prediction files. Do not copy a previous solution
unchanged unless no valid improvement is possible and you explain the fallback
inside <think>.

Now it is your turn to respond to the current step.
First reason inside <think> </think>.
After thinking, choose exactly one action:
1. <python_code>...</python_code>: Write pure Python 3 code to train/evaluate a method and write a prediction file.
2. <perturbation_data_summary>...</perturbation_data_summary>: Inspect safe dataset metadata.
3. <perturbation_baseline>...</perturbation_baseline>: Generate a simple baseline prediction file.
4. <perturbation_validate>...</perturbation_validate>: Run train-only validation for a candidate method.
5. <perturbation_model>...</perturbation_model>: Train a linear/ridge model and write a prediction file.
6. <perturbation_prediction_check>...</perturbation_prediction_check>: Submit the prediction_file JSON for deterministic checking.
7. <answer>...</answer>: Submit the final prediction_file JSON only. Do not include explanation inside <answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_NO_TOOL_NO_HIS = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Previous candidate solutions and feedback:
{previous_solutions}

Use the previous feedback to improve the method. Now reason inside
<think> </think>, then submit the final prediction artifact description only
inside <answer>...</answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_WITH_HIS = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

Use the interaction history to fix invalid files, improve weak metrics, and
avoid repeating failed preprocessing or modeling choices.

Now it is your turn to respond to the current step.
First reason inside <think> </think>.
After thinking, choose exactly one action:
1. <python_code>...</python_code>: Write pure Python 3 code to train/evaluate a method and write a prediction file.
2. <perturbation_data_summary>...</perturbation_data_summary>: Inspect safe dataset metadata.
3. <perturbation_baseline>...</perturbation_baseline>: Generate a simple baseline prediction file.
4. <perturbation_validate>...</perturbation_validate>: Run train-only validation for a candidate method.
5. <perturbation_model>...</perturbation_model>: Train a linear/ridge model and write a prediction file.
6. <perturbation_prediction_check>...</perturbation_prediction_check>: Submit the prediction_file JSON for deterministic checking.
7. <answer>...</answer>: Submit the final prediction_file JSON only. Do not include explanation inside <answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_NO_TOOL_WITH_HIS = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

Now reason inside <think> </think>, then submit the final prediction artifact
description only inside <answer>...</answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_WITH_HIS = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Previous candidate solutions and feedback:
{previous_solutions}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

Use both previous-round feedback and current interaction history. Keep valid
file format and row/gene alignment fixed while improving metrics through better
features, models, validation, or ensembles.

Now it is your turn to respond to the current step.
First reason inside <think> </think>.
After thinking, choose exactly one action:
1. <python_code>...</python_code>: Write pure Python 3 code to train/evaluate a method and write a prediction file.
2. <perturbation_data_summary>...</perturbation_data_summary>: Inspect safe dataset metadata.
3. <perturbation_baseline>...</perturbation_baseline>: Generate a simple baseline prediction file.
4. <perturbation_validate>...</perturbation_validate>: Run train-only validation for a candidate method.
5. <perturbation_model>...</perturbation_model>: Train a linear/ridge model and write a prediction file.
6. <perturbation_prediction_check>...</perturbation_prediction_check>: Submit the prediction_file JSON for deterministic checking.
7. <answer>...</answer>: Submit the final prediction_file JSON only. Do not include explanation inside <answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_NO_TOOL_WITH_HIS = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Previous candidate solutions and feedback:
{previous_solutions}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

Now reason inside <think> </think>, then submit the final prediction artifact
description only inside <answer>...</answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_WITH_HIS_FORCE_ANSWER = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

Now submit the final prediction_file JSON only inside <answer>...</answer>.
Do not include explanation inside <answer>.
"""


PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_AND_HIS_FORCE_ANSWER = """
You are a scientific discovery agent for single-cell perturbation prediction.

{task_spec}

Previous candidate solutions and feedback:
{previous_solutions}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

Submit the best valid prediction file found in this round. If no better method
was found, fall back to the best valid prior method instead of submitting an
invalid file.

Now submit the final prediction_file JSON only inside <answer>...</answer>.
Do not include explanation inside <answer>.
"""


_REFERENCE_EPISODE_FOR_TEMPLATE = REFERENCE_EPISODE.replace("{", "{{").replace("}", "}}")

_VERIFIER_CONTEXT = f"""
Task context:
- The policy must predict an n_test_obs x n_genes gene-response matrix for
  held-out cell type-compound pairs.
- The checker is the source of truth for file validity and metrics.
- A valid prediction file must align rows to id_map.csv and genes to
  train_h5ad.var_names, with predictions stored in layer "prediction".

Reference episode:
{_REFERENCE_EPISODE_FOR_TEMPLATE}
"""


VERIFIER_AGENT_TEMPLATE_NO_HIS = """
You are a perturbation prediction verifier.

""" + _VERIFIER_CONTEXT + """

Original task:
{question}

Policy agent's candidate solution:
{policy_solution}

Your job:
Analyze the checker result for the candidate prediction file. The deterministic
checker is the final judge for file validity and metrics; do not override it
with intuition.

First reason inside <think> </think>.
After thinking, choose exactly one action:
1. <python_code>...</python_code>: Use Python only to inspect file structure or reformat checker input.
2. <perturbation_prediction_check>...</perturbation_prediction_check>: Submit the prediction_file JSON for deterministic checking.
3. <report>...</report>: Explain validity, metrics, main failure or success reasons, and next improvement. End with \\boxed{{1}} only if the checker accepts the file; otherwise end with \\boxed{{0}}.
"""


VERIFIER_AGENT_TEMPLATE_WITH_HIS = """
You are a perturbation prediction verifier.

""" + _VERIFIER_CONTEXT + """

Original task:
{question}

Policy agent's candidate solution:
{policy_solution}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

The deterministic checker is the final judge. Interpret its file checks and
metrics, then give concrete improvement guidance.

First reason inside <think> </think>.
After thinking, choose exactly one action:
1. <python_code>...</python_code>: Use Python only to inspect file structure or reformat checker input.
2. <perturbation_prediction_check>...</perturbation_prediction_check>: Submit the prediction_file JSON for deterministic checking if no checker result is available.
3. <report>...</report>: Explain validity, metrics, main failure or success reasons, and next improvement. End with \\boxed{{1}} only if the checker accepts the file; otherwise end with \\boxed{{0}}.
"""


VERIFIER_AGENT_TEMPLATE_WITH_HIS_FORCE_REPORT = """
You are a perturbation prediction verifier.

""" + _VERIFIER_CONTEXT + """

Original task:
{question}

Policy agent's candidate solution:
{policy_solution}

Prior to this step, you have already taken {step_count} step(s).
Interaction history:
{memory_context}

Now wrap your verification report inside <report>...</report>.
Base the judgment on checker validity and metrics from the interaction history.
End with \\boxed{{1}} only if the checker accepts the prediction file;
otherwise end with \\boxed{{0}}.
"""


VERIFIER_AGENT_TEMPLATE_NO_TOOL_NO_HIS = VERIFIER_AGENT_TEMPLATE_NO_HIS
VERIFIER_AGENT_TEMPLATE_NO_TOOL_WITH_HIS = VERIFIER_AGENT_TEMPLATE_WITH_HIS


VERIFIER_REPORT_AGGREGATION_TEMPLATE = """
You are a perturbation prediction verification report aggregator.

Original task:
{question}

Policy agent's solution:
{policy_solution}

The verifier reports have concluded with judgment: \\boxed{{{majority_judgment}}}

Individual reports:
{individual_reports}

Synthesize one concise report while preserving the reported judgment. Focus on
file validity, row/gene alignment, metric values, and actionable next modeling
steps. Wrap your report inside <report>...</report> and end with
\\boxed{{{majority_judgment}}}.
"""


SUMMARIZER_TEMPLATE = """### ROLE
You are a Perturbation Prediction Evolution Auditor. Compress the interaction
log into a concise evolution brief.

### INPUT DATA
The trace may contain `<think>`, `<python_code>`,
`<perturbation_prediction_check>`, `<tool_response>`, and `<answer>` tags.

### KEEP
1. The final prediction_file path if available.
2. The modeling strategy, preprocessing, features, and validation setup.
3. Checker metrics: pearson, cosine, rmse, mae, validity, and failure reason.
4. Concrete next improvement guidance for the following evolution round.

### OUTPUT TEMPLATE
**Prediction File:** [path]
**Method:** [short method summary]
**Checker Feedback:** [validity and metrics]
**Improvement Note:** [next action]

### TASK
Summarize:
{content}
"""


def _task_spec(
    question: str,
    *,
    train_h5ad: str = "",
    id_map_csv: str = "",
    dataset_summary_path: str = "",
    output_dir: str = "",
    target_layer: str = "clipped_sign_log10_pval",
    prediction_layer: str = "prediction",
    use_debug: bool = False,
    n_train_obs: int = 0,
    n_test_obs: int = 0,
    n_genes: int = 0,
) -> str:
    return PERTURBATION_PREDICTION_TASK_SPEC.format(
        question=question,
        train_h5ad=train_h5ad,
        id_map_csv=id_map_csv,
        dataset_summary_path=dataset_summary_path,
        output_dir=output_dir,
        target_layer=target_layer,
        prediction_layer=prediction_layer,
        use_debug=use_debug,
        n_train_obs=n_train_obs,
        n_test_obs=n_test_obs,
        n_genes=n_genes,
        reference_episode=REFERENCE_EPISODE,
    )


def format_policy_prompt(
    template: str,
    *,
    question: str,
    train_h5ad: str = "",
    id_map_csv: str = "",
    dataset_summary_path: str = "",
    output_dir: str = "",
    target_layer: str = "clipped_sign_log10_pval",
    prediction_layer: str = "prediction",
    use_debug: bool = False,
    n_train_obs: int = 0,
    n_test_obs: int = 0,
    n_genes: int = 0,
    previous_solutions: str = "",
    memory_context: str = "",
    step_count: int = 0,
    stage_block: str = "",
    candidate_commit_context: str = "",
) -> str:
    return template.format(
        task_spec=_task_spec(
            question,
            train_h5ad=train_h5ad,
            id_map_csv=id_map_csv,
            dataset_summary_path=dataset_summary_path,
            output_dir=output_dir,
            target_layer=target_layer,
            prediction_layer=prediction_layer,
            use_debug=use_debug,
            n_train_obs=n_train_obs,
            n_test_obs=n_test_obs,
            n_genes=n_genes,
        ),
        previous_solutions=previous_solutions,
        memory_context=memory_context,
        step_count=step_count,
        stage_block=stage_block,
        candidate_commit_context=candidate_commit_context,
    )


def get_policy_prompt(
    enable_python_code: bool = True,
    use_history: bool = False,
    use_previous_solutions: bool = False,
    enable_checker: bool = True,
    **_: object,
) -> str:
    use_tools = enable_python_code or enable_checker
    if use_tools:
        if use_previous_solutions:
            return (
                PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_WITH_HIS
                if use_history
                else PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_NO_HIS
            )
        return (
            PERTURBATION_PREDICTION_TEMPLATE_WITH_HIS
            if use_history
            else PERTURBATION_PREDICTION_TEMPLATE_NO_HIS
        )

    if use_previous_solutions:
        return (
            PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_NO_TOOL_WITH_HIS
            if use_history
            else PERTURBATION_PREDICTION_TEMPLATE_WITH_PREVIOUS_SOLUTIONS_NO_TOOL_NO_HIS
        )
    return (
        PERTURBATION_PREDICTION_TEMPLATE_NO_TOOL_WITH_HIS
        if use_history
        else PERTURBATION_PREDICTION_TEMPLATE_NO_TOOL_NO_HIS
    )


def get_stage_policy_prompt(
    *,
    stage_index: int,
    total_stages: int = 4,
    **_: object,
) -> str:
    """Return the staged policy template for perturbation prediction.

    The current staged protocol is four steps per round. If a different
    max_steps is used, clamp to the nearest defined stage so the final step can
    still commit an answer.
    """
    if total_stages <= 1:
        stage_index = 3
    elif stage_index >= total_stages - 1:
        stage_index = 3
    else:
        stage_index = min(max(int(stage_index), 0), 2)
    stage_block = PERTURBATION_STAGE_BLOCKS[stage_index]
    return PERTURBATION_STAGE_POLICY_TEMPLATE, stage_block


PERTURBATION_EVOLUTION_VERIFIER_TEMPLATE = """You are an expert ML reviewer analyzing a perturbation prediction experiment.

This round's method and checker result:
{method_summary}

Checker metrics:
{checker_metrics}

Your task: write a SHORT (3-5 bullet points) analysis that will help the next round's model improve. Focus on:
1. What worked or didn't work in this method
2. ONE specific, actionable suggestion for the next round (e.g. "try alpha=10.0" or "add per-cell-type models" or "use SVD to reduce dimensionality before fitting")
3. If the score is below 0.25, suggest trying a fundamentally different approach
4. If the score plateaued (same as previous rounds), suggest a concrete parameter change

Be concise. No pleasantries. Output only the bullet points.
"""


def get_verifier_prompt(
    enable_python_code: bool = True,
    use_history: bool = False,
    enable_checker: bool = True,
    **_: object,
) -> str:
    if enable_python_code or enable_checker:
        return VERIFIER_AGENT_TEMPLATE_WITH_HIS if use_history else VERIFIER_AGENT_TEMPLATE_NO_HIS
    return VERIFIER_AGENT_TEMPLATE_NO_TOOL_WITH_HIS if use_history else VERIFIER_AGENT_TEMPLATE_NO_TOOL_NO_HIS
