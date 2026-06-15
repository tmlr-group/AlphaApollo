# Phase 3 Human Verification Guide — Medical RL Environment

**Date:** 2026-03-18
**Phase:** 03-medical-rl-environment
**Requirements covered:** ENV-01, ENV-02, ENV-03, ENV-04, ENV-05
**Runtime environment:** alphaapollo conda (Python 3.12)

All commands below must be run from the repo root:

```
cd /home/xiaofeng/workspace/AlphaApollo
```

**One-shot check (run all 20 tests at once):**
```bash
conda run -n alphaapollo python -m pytest tests/environments/ -v --tb=short 2>&1 | tail -30
```
Expected: `20 passed` with no failures.

---

## Section 0: Environment Setup (Start Here)

This section walks through creating a fresh `alphaapollo` conda environment from scratch. If you already have the environment, skip to Section 0.5 to verify it works.

### 0.1 Create the conda environment

```bash
conda create -n alphaapollo python==3.12 -y
```

Expected: conda creates the environment and prints `done`.

### 0.2 Clone the repo (if not already done)

```bash
git clone https://github.com/tmlr-group/AlphaApollo.git
cd /home/xiaofeng/workspace/AlphaApollo
```

If you already have the repo, just make sure you are in the repo root:

```bash
cd /home/xiaofeng/workspace/AlphaApollo
```

### 0.3 Install all dependencies via installation.sh

The `installation.sh` script installs all required packages in the correct order. Run it inside the activated environment:

```bash
conda activate alphaapollo
bash installation.sh
```

`installation.sh` installs, in order:

1. `torch==2.6.0` (CUDA 12.4 wheel)
2. `psutil`
3. `flash-attn==2.7.4.post1`
4. The package itself via `pip install -e .`
5. `vllm==0.8.5`
6. `peft==0.15.2`
7. `ray==2.47.1`
8. `multiprocess==0.70.16 fire gymnasium gym rdkit colorlog`
9. `botocore`

If you prefer to run individual steps or the script fails partway through, you can run the commands manually:

```bash
conda run -n alphaapollo pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
conda run -n alphaapollo pip install psutil
conda run -n alphaapollo pip install flash-attn==2.7.4.post1 --no-build-isolation --use-pep517
conda run -n alphaapollo pip install -e .
conda run -n alphaapollo pip install vllm==0.8.5
conda run -n alphaapollo pip install peft==0.15.2
conda run -n alphaapollo pip install ray==2.47.1
conda run -n alphaapollo pip install multiprocess==0.70.16 fire gymnasium gym rdkit colorlog
conda run -n alphaapollo pip install botocore
```

### 0.4 Install additional deps for medical tools (if running Sections A and B)

The medical retriever tools require additional packages for BM25, dense embeddings, and FAISS:

```bash
conda run -n alphaapollo pip install rank-bm25 sentence-transformers faiss-cpu
```

If you have a GPU and want FAISS GPU acceleration:

```bash
conda run -n alphaapollo pip install faiss-gpu
```

### 0.5 Verify the environment works

Confirm Python version:

```bash
conda run -n alphaapollo python --version
```

Expected output:
```
Python 3.12.x
```

Confirm the package is importable:

```bash
conda run -n alphaapollo python -c "
import alphaapollo
print('PASS: alphaapollo importable')
from alphaapollo.core.environments.medical_training import (
    build_medical_training_envs,
    medical_training_projection,
)
print('PASS: medical_training package importable')
"
```

Expected output:
```
PASS: alphaapollo importable
PASS: medical_training package importable
```

### 0.6 Verify package files exist

```bash
ls alphaapollo/core/environments/medical_training/
```

Expected output (order may vary):
```
__init__.py  env.py  envs.py  projection.py  verifier.py
```

```bash
ls alphaapollo/core/environments/prompts/medical_training.py
```

Expected output:
```
alphaapollo/core/environments/prompts/medical_training.py
```

---

## Section 1: Prerequisites

The `alphaapollo` conda environment must be set up before running any tests. If you have not done this yet, complete **Section 0** first.

### 1.1 Verify conda env is available

```bash
conda run -n alphaapollo python --version
```

Expected output:
```
Python 3.12.x
```

### 1.2 Verify package files exist

```bash
ls alphaapollo/core/environments/medical_training/
```

Expected output (order may vary):
```
__init__.py  env.py  envs.py  projection.py  verifier.py
```

```bash
ls alphaapollo/core/environments/prompts/medical_training.py
```

Expected output:
```
alphaapollo/core/environments/prompts/medical_training.py
```

---

## Section 2: ENV-03 / ENV-04 / ENV-05 — MedicalAnswerVerifier

**Requirements covered:**
- ENV-03: Three-tier reward scheme (1.0 / 0.0 / -0.1)
- ENV-04: LLM-as-judge fallback for open-ended synonyms
- ENV-05: Format dispatch (MCQ vs Open-Ended — paths never cross)

**Source file:** `alphaapollo/core/environments/medical_training/verifier.py`

**Exact class and method signatures (from the implementation):**
```python
class MedicalAnswerVerifier:
    def __init__(
        self,
        fmt: str,                        # "mcq" or "open_ended"
        alias_table_path: str,           # path to alias_table.json
        enable_llm_judge: bool = False,  # default OFF — no HTTP call
        vllm_cfg: Optional[Any] = None,  # OmegaConf DictConfig with .host, .port, .model
    ) -> None: ...

    def score(self, solution_str: str, ground_truth: str) -> float:
        # Extracts last <answer>...</answer> tag from solution_str
        # Returns:
        #   1.0  — correct answer (exact/alias match for OE, letter match for MCQ)
        #   0.0  — wrong answer (tag present, content wrong)
        #  -0.1  — malformed (no <answer> tag found in solution_str)

    def _score_mcq(self, answer: str, ground_truth: str) -> float:
        # Normalizes answer letter via _extract_answer_letter()
        # Compares case-insensitively: "b" == "B"

    def _score_oe(self, answer: str, ground_truth: str) -> float:
        # Step 1: exact match (case-insensitive, stripped)
        # Step 2: alias table match via MedicalAliasTable.is_equivalent()
        # Step 3: LLM-judge (only if enable_llm_judge=True AND vllm_cfg is not None)

    def _llm_judge(self, model_answer: str, ground_truth: str) -> float:
        # HTTP POST to http://{vllm_cfg.host}:{vllm_cfg.port}/v1/completions
        # Returns 1.0 if response starts with "yes", 0.0 otherwise
        # Returns 0.0 on any exception (network error, timeout, etc.)
```

### 2.1 Run the verifier unit tests (ENV-03, ENV-04, ENV-05)

```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_verifier.py -v --tb=short 2>&1 | tail -15
```

Expected: all 9 tests PASSED, 0 failed, 0 errors.

```
PASSED tests/environments/test_medical_verifier.py::test_mcq_correct_returns_1
PASSED tests/environments/test_medical_verifier.py::test_mcq_wrong_returns_0
PASSED tests/environments/test_medical_verifier.py::test_malformed_missing_answer_tag_returns_neg01
PASSED tests/environments/test_medical_verifier.py::test_oe_exact_match_returns_1
PASSED tests/environments/test_medical_verifier.py::test_oe_alias_match_returns_1
PASSED tests/environments/test_medical_verifier.py::test_oe_wrong_returns_0
PASSED tests/environments/test_medical_verifier.py::test_llm_judge_fires_for_oe_synonym
PASSED tests/environments/test_medical_verifier.py::test_llm_judge_disabled_by_default
PASSED tests/environments/test_medical_verifier.py::test_format_dispatch_mcq_never_calls_judge
9 passed in X.XXs
```

### 2.2 Inline smoke test — three reward values (ENV-03)

```bash
conda run -n alphaapollo python -c "
import json, tempfile, os
data = {'Acetaminophen': ['Paracetamol', 'Tylenol', 'paracetamol']}
with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
    json.dump(data, f); alias_path = f.name

from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier
v = MedicalAnswerVerifier(fmt='mcq', alias_table_path=alias_path)

r1 = v.score('<answer>A</answer>', 'A')
r2 = v.score('<answer>B</answer>', 'A')
r3 = v.score('no answer tag here', 'A')

print(f'Correct MCQ  -> {r1}  (expected 1.0)')
print(f'Wrong MCQ    -> {r2}  (expected 0.0)')
print(f'Malformed    -> {r3}  (expected -0.1)')

assert r1 == 1.0 and r2 == 0.0 and r3 == -0.1, 'FAIL: reward values wrong'
print('PASS: all three reward values correct')
os.unlink(alias_path)
"
```

Expected output:
```
Correct MCQ  -> 1.0  (expected 1.0)
Wrong MCQ    -> 0.0  (expected 0.0)
Malformed    -> -0.1  (expected -0.1)
PASS: all three reward values correct
```

### 2.3 Alias matching — OE format (ENV-03)

```bash
conda run -n alphaapollo python -c "
import json, tempfile, os
data = {
    'Acetaminophen': ['Paracetamol', 'Tylenol', 'paracetamol'],
    'Myocardial Infarction': ['Heart Attack', 'MI', 'heart attack'],
}
with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
    json.dump(data, f); alias_path = f.name

from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier
v = MedicalAnswerVerifier(fmt='open_ended', alias_table_path=alias_path)

r1 = v.score('<answer>Paracetamol</answer>', 'Acetaminophen')
r2 = v.score('<answer>Heart Attack</answer>', 'Myocardial Infarction')
r3 = v.score('<answer>ace inhibitor</answer>', 'ACE inhibitor')  # case-insensitive exact
r4 = v.score('<answer>Warfarin</answer>', 'ACE inhibitor')       # wrong — should be 0.0

print(f'Paracetamol == Acetaminophen  -> {r1}  (expected 1.0)')
print(f'Heart Attack == MI            -> {r2}  (expected 1.0)')
print(f'Case-insensitive exact match  -> {r3}  (expected 1.0)')
print(f'Wrong answer (no alias)       -> {r4}  (expected 0.0)')

assert r1 == 1.0 and r2 == 1.0 and r3 == 1.0 and r4 == 0.0, 'FAIL'
print('PASS: alias matching correct')
os.unlink(alias_path)
"
```

Expected output:
```
Paracetamol == Acetaminophen  -> 1.0  (expected 1.0)
Heart Attack == MI            -> 1.0  (expected 1.0)
Case-insensitive exact match  -> 1.0  (expected 1.0)
Wrong answer (no alias)       -> 0.0  (expected 0.0)
PASS: alias matching correct
```

### 2.4 LLM-judge fires for OE synonym (ENV-04) — mocked HTTP

```bash
conda run -n alphaapollo python -c "
import json, tempfile, os
from unittest.mock import patch, MagicMock
from omegaconf import OmegaConf

# alias table has Myocardial Infarction aliases but NOT 'Cardiac Infarction'
data = {'Myocardial Infarction': ['Heart Attack', 'MI', 'heart attack']}
with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
    json.dump(data, f); alias_path = f.name

from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

vllm_cfg = OmegaConf.create({'host': 'localhost', 'port': 8000, 'model': 'test-model'})
v = MedicalAnswerVerifier(
    fmt='open_ended',
    alias_table_path=alias_path,
    enable_llm_judge=True,
    vllm_cfg=vllm_cfg,
)
mock_resp = MagicMock()
mock_resp.json.return_value = {'choices': [{'text': 'yes'}]}
with patch('requests.post', return_value=mock_resp) as mock_post:
    # 'Cardiac Infarction' not in alias table -> LLM-judge fires
    result = v.score('<answer>Cardiac Infarction</answer>', 'Myocardial Infarction')
assert result == 1.0, f'Expected 1.0 from mocked judge, got {result}'
assert mock_post.called, 'Expected requests.post to be called'
print(f'LLM-judge (mocked yes): {result}  PASS')
print(f'requests.post call count: {mock_post.call_count}  (expected 1)')
os.unlink(alias_path)
"
```

Expected output:
```
LLM-judge (mocked yes): 1.0  PASS
requests.post call count: 1  (expected 1)
```

### 2.5 LLM-judge disabled by default — no HTTP call (ENV-04)

```bash
conda run -n alphaapollo python -c "
import json, tempfile, os
from unittest.mock import patch

data = {}
with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
    json.dump(data, f); alias_path = f.name

from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier

# enable_llm_judge defaults to False
v = MedicalAnswerVerifier(fmt='open_ended', alias_table_path=alias_path)
with patch('requests.post') as mock_post:
    result = v.score('<answer>Cardiac Event</answer>', 'Myocardial Infarction')
assert result == 0.0, f'Expected 0.0, got {result}'
mock_post.assert_not_called()
print(f'LLM-judge disabled: {result}  (expected 0.0)  PASS')
print('requests.post: NOT called  PASS')
os.unlink(alias_path)
"
```

Expected output:
```
LLM-judge disabled: 0.0  (expected 0.0)  PASS
requests.post: NOT called  PASS
```

### 2.6 MCQ format never calls LLM-judge even when enabled (ENV-05)

```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_verifier.py::test_format_dispatch_mcq_never_calls_judge -v --tb=short 2>&1 | tail -5
```

Expected output:
```
PASSED tests/environments/test_medical_verifier.py::test_format_dispatch_mcq_never_calls_judge
1 passed in X.XXs
```

---

## Section 3: ENV-01 / ENV-02 — MedicalTrainingEnv (env.py)

**Requirements covered:**
- ENV-01: Multi-turn tool dispatch; episode termination at max_steps or no-tool action
- ENV-02: Tool observations injected as `role="user"` messages (not `"assistant"`)

**Source file:** `alphaapollo/core/environments/medical_training/env.py`

**Exact constants and method signatures (from the implementation):**
```python
TOOL_PATTERNS = [
    ("med_search",       r"<med_search>(.*?)</med_search>"),
    ("drug_kb",          r"<drug_kb>(.*?)</drug_kb>"),
    ("guideline_search", r"<guideline_search>(.*?)</guideline_search>"),
]

TOOL_GROUP_NAME = "MedicalToolGroup"

class MedicalTrainingEnv(BaseTextEnv):
    def __init__(self, env_config: DictConfig) -> None:
        # Lazy-imports MedicalToolGroup to avoid ray/verl at module import time
        # Calls self.init_tool_groups([self.tool_group])

    def reset(self, extras: Optional[Dict[str, Any]] = None) -> None:
        # Required extras keys: "question", "ground_truth"
        # Optional keys (with defaults):
        #   "format"      -> self.fmt       (default "mcq")
        #   "max_steps"   -> self.max_steps (default 5)
        #   "data_source" -> self.data_source (default "unknown")

    def step(self, action: Any, text_actions: Any = None) -> BaseTextEnvStepOutput:
        # Returns TypedDict with keys:
        #   observations: List[Dict]   — role="user" messages from tool calls
        #   reward: float              — 0.0 unless done; then from MedicalAnswerVerifier
        #   done: bool
        #   metadata: Dict or List[Dict]
        #   postprocessed_action: str
```

**Episode termination rules (ENV-01):**
- `done=True` when `self.turns >= self.max_steps`
- `done=True` when action contains no recognized tool tags and no `<answer>` tag
- `done=False` while valid tool calls are being made within max_steps

**Tool observation rule (ENV-02):**
- After a tool call, the tool response is appended to `self.chat_history` as:
  `{"role": "user", "content": "<tool_response>...</tool_response>", "text_actions": ...}`

### 3.1 Run all env unit tests (6 tests)

```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_env.py -v --tb=short 2>&1 | tail -12
```

Expected: all 6 tests PASSED.

```
PASSED tests/environments/test_medical_env.py::test_tool_dispatch_med_search
PASSED tests/environments/test_medical_env.py::test_tool_dispatch_drug_kb
PASSED tests/environments/test_medical_env.py::test_tool_dispatch_guideline_search
PASSED tests/environments/test_medical_env.py::test_max_steps_terminates_episode
PASSED tests/environments/test_medical_env.py::test_tool_obs_role
PASSED tests/environments/test_medical_env.py::test_no_tool_call_terminates
6 passed in X.XXs
```

### 3.2 Tool dispatch — run each individually

**med_search dispatched (ENV-01):**
```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_env.py::test_tool_dispatch_med_search -v --tb=short 2>&1 | tail -5
```
Expected: `PASSED ... 1 passed`

**drug_kb dispatched (ENV-01):**
```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_env.py::test_tool_dispatch_drug_kb -v --tb=short 2>&1 | tail -5
```
Expected: `PASSED ... 1 passed`

**guideline_search dispatched (ENV-01):**
```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_env.py::test_tool_dispatch_guideline_search -v --tb=short 2>&1 | tail -5
```
Expected: `PASSED ... 1 passed`

### 3.3 max_steps=5 enforced (ENV-01)

```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_env.py::test_max_steps_terminates_episode -v --tb=short 2>&1 | tail -5
```
Expected: `PASSED ... 1 passed`

### 3.4 Tool observation has role="user" (ENV-02)

```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_env.py::test_tool_obs_role -v --tb=short 2>&1 | tail -5
```
Expected: `PASSED ... 1 passed`

### 3.5 Code-level role="user" verification

```bash
grep -n '"role".*"user"' alphaapollo/core/environments/medical_training/env.py
```

Expected: at least one line showing tool observation injected with `role="user"`:
```
180:                new_obs = {"role": "user", "content": observation, "text_actions": text_actions}
```

### 3.6 No-tool action terminates episode (ENV-01)

```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_env.py::test_no_tool_call_terminates -v --tb=short 2>&1 | tail -5
```
Expected: `PASSED ... 1 passed`

---

## Section 4: Projection Correctness

**Requirements covered:** ENV-01 (projection used by training loop to classify and validate actions)

**Source file:** `alphaapollo/core/environments/medical_training/projection.py`

**Exact constants and function signature (from the implementation):**
```python
TOOL_CALLING_TOKENS = [
    "med_search",
    "drug_kb",
    "guideline_search",
]

def medical_training_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """Project LLM actions to (results, valids) for medical tool tokens.

    Returns:
        results: List[str]  — extracted tags (cleaned content) or empty string ""
        valids:  List[int]  — 1 if action is well-formed, 0 if malformed/ambiguous

    Extraction priority:
        1. <answer>...</answer> — highest priority
        2. First matching <tool>...</tool> block
        3. "" (empty string) — if no tag found

    Validity rules (valid=0 when ANY of the following):
        - Action has both a tool tag AND an <answer> tag
        - Action has more than one tool tag (any type)
        - Action has no recognized tag at all
    """
```

### 4.1 Run projection unit tests (5 tests)

```bash
conda run -n alphaapollo python -m pytest tests/environments/test_medical_projection.py -v --tb=short 2>&1 | tail -10
```

Expected: all 5 tests PASSED.

```
PASSED tests/environments/test_medical_projection.py::test_med_search_extracted_correctly
PASSED tests/environments/test_medical_projection.py::test_drug_kb_extracted_correctly
PASSED tests/environments/test_medical_projection.py::test_answer_has_priority_over_tool_tag
PASSED tests/environments/test_medical_projection.py::test_no_tag_returns_empty_invalid
PASSED tests/environments/test_medical_projection.py::test_multiple_tool_tags_invalid
5 passed in X.XXs
```

### 4.2 Inline projection smoke test — all 7 cases

```bash
conda run -n alphaapollo python -c "
from alphaapollo.core.environments.medical_training.projection import (
    medical_training_projection, TOOL_CALLING_TOKENS
)

print('TOOL_CALLING_TOKENS:', TOOL_CALLING_TOKENS)

cases = [
    ('<med_search>myocardial infarction</med_search>', 1, '<med_search>myocardial infarction</med_search>'),
    ('<drug_kb>warfarin</drug_kb>',                    1, '<drug_kb>warfarin</drug_kb>'),
    ('<guideline_search>hypertension</guideline_search>', 1, '<guideline_search>hypertension</guideline_search>'),
    ('<answer>A</answer>',                             1, '<answer>A</answer>'),
    ('no tags at all',                                 0, ''),
    ('<med_search>q1</med_search><med_search>q2</med_search>', 0, None),  # two tool tags
    ('<med_search>q</med_search><answer>A</answer>',   0, '<answer>A</answer>'),  # tool + answer -> answer extracted
]

all_pass = True
for action, expected_valid, expected_result in cases:
    results, valids = medical_training_projection([action])
    valid_ok = valids[0] == expected_valid
    result_ok = expected_result is None or results[0] == expected_result
    status = 'PASS' if (valid_ok and result_ok) else 'FAIL'
    if status == 'FAIL': all_pass = False
    print(f'{status}: valid={valids[0]} (expected {expected_valid})  result={results[0]!r}')

print()
print('All projection cases: PASS' if all_pass else 'SOME FAILURES - see above')
"
```

Expected output:
```
TOOL_CALLING_TOKENS: ['med_search', 'drug_kb', 'guideline_search']
PASS: valid=1 (expected 1)  result='<med_search>myocardial infarction</med_search>'
PASS: valid=1 (expected 1)  result='<drug_kb>warfarin</drug_kb>'
PASS: valid=1 (expected 1)  result='<guideline_search>hypertension</guideline_search>'
PASS: valid=1 (expected 1)  result='<answer>A</answer>'
PASS: valid=0 (expected 0)  result=''
PASS: valid=0 (expected 0)  result='<med_search>q1</med_search>'
PASS: valid=0 (expected 0)  result='<answer>A</answer>'

All projection cases: PASS
```

---

## Section 5: Package Wiring — envs.py + __init__.py

**Requirements covered:** ENV-01 (env accessible via package import used by training loop)

**Files:**
- `alphaapollo/core/environments/medical_training/__init__.py` — two-line export
- `alphaapollo/core/environments/medical_training/envs.py` — vectorized wrapper

**`__init__.py` exact content:**
```python
from alphaapollo.core.environments.medical_training.projection import medical_training_projection
from alphaapollo.core.environments.medical_training.envs import build_medical_training_envs
```

**Key `envs.py` signatures:**
```python
class MedicalTrainingMultiProcessEnv(gym.Env):
    def __init__(
        self,
        seed: int = 0,
        env_num: int = 1,
        group_n: int = 1,
        is_train: bool = True,
        env_config: DictConfig | None = None,   # must have .max_steps and .medical_training
    ) -> None:
        # total_envs = env_num * group_n
        # Reads env_config.medical_training to build MedicalTrainingEnv instances
        # Reads env_config.max_steps for episode length

    def _sync_reset(self, env, kwargs) -> Tuple[str, Dict]:
        # kwargs must have: "question", "ground_truth"
        # kwargs may have: "format" (default "mcq"), "data_source"
        # CRITICAL: passes "format" field to env.reset(extras)

    def reset(self, kwargs: List[Dict]) -> Tuple[List[str], List[Dict]]: ...
    def step(self, actions: List[str], text_actions: List[str]) -> Tuple[List, List, List, List]: ...

def build_medical_training_envs(seed=0, env_num=1, group_n=1, is_train=True, env_config=None):
    return MedicalTrainingMultiProcessEnv(...)
```

### 5.1 Package import smoke test

```bash
conda run -n alphaapollo python -c "
from alphaapollo.core.environments.medical_training import (
    build_medical_training_envs,
    medical_training_projection,
)
print('PASS: medical_training package imports OK')

results, valids = medical_training_projection(['<med_search>test query</med_search>'])
assert results == ['<med_search>test query</med_search>']
assert valids == [1]
print('PASS: projection callable from package import')
"
```

Expected output:
```
PASS: medical_training package imports OK
PASS: projection callable from package import
```

### 5.2 Verify format field in _sync_reset (ENV-01 format correctness)

```bash
grep -n '"format"' alphaapollo/core/environments/medical_training/envs.py
```

Expected: at least two lines — one in `_sync_reset` and one in the `dummy_kw` dict:
```
71:            "format":       kwargs.get("format", "mcq"),   # CRITICAL: must pass format to select correct verifier
103:            "format":       "mcq",           # CRITICAL: dummy must include format key
```

### 5.3 Syntax check for envs.py

```bash
conda run -n alphaapollo python -c "
import ast
src = open('alphaapollo/core/environments/medical_training/envs.py').read()
ast.parse(src)
print('PASS: envs.py has valid Python syntax')
assert '\"format\"' in src or \"'format'\" in src, 'format field missing'
print('PASS: format field present in envs.py')
"
```

Expected output:
```
PASS: envs.py has valid Python syntax
PASS: format field present in envs.py
```

---

## Section 6: ENV-05 Continued — Prompt Module (prompts/medical_training.py)

**Requirements covered:** ENV-05 (format dispatch in prompts: MCQ uses `<answer>A</answer>`, OE uses `<answer>IgA Nephropathy</answer>`)

**Source file:** `alphaapollo/core/environments/prompts/medical_training.py`

**Exported names:**
- `MEDICAL_MCQ_TEMPLATE_NO_HIS` — MCQ, no interaction history
- `MEDICAL_MCQ_TEMPLATE_WITH_HIS` — MCQ, with prior turns
- `MEDICAL_OE_TEMPLATE_NO_HIS` — Open-Ended, no interaction history
- `MEDICAL_OE_TEMPLATE_WITH_HIS` — Open-Ended, with prior turns

**Exact function signature:**
```python
def get_medical_training_prompt(fmt: str, use_history: bool, max_steps: int) -> str:
    """Return the appropriate prompt template string.

    Args:
        fmt: "mcq" or "open_ended"  — raises ValueError for anything else
        use_history: True for turns after the first
        max_steps: Embedded in prompt text via str.replace("{max_steps}", str(max_steps))

    Returns:
        Template string.
        NO_HIS variants: only {question} placeholder remains after max_steps embedding
        WITH_HIS variants: {question}, {memory_context}, {step_count} placeholders remain
    """
```

### 6.1 Prompt format dispatch smoke test

```bash
conda run -n alphaapollo python -c "
from alphaapollo.core.environments.prompts.medical_training import get_medical_training_prompt

mcq_no_his   = get_medical_training_prompt('mcq',        use_history=False, max_steps=5)
mcq_with_his = get_medical_training_prompt('mcq',        use_history=True,  max_steps=5)
oe_no_his    = get_medical_training_prompt('open_ended', use_history=False, max_steps=5)
oe_with_his  = get_medical_training_prompt('open_ended', use_history=True,  max_steps=5)

# MCQ: answer format must say '<answer>A</answer>'
assert '<answer>A</answer>' in mcq_no_his,   'FAIL: MCQ no-his missing answer format'
assert '<answer>A</answer>' in mcq_with_his, 'FAIL: MCQ with-his missing answer format'

# OE: answer format must say '<answer>IgA Nephropathy</answer>'
assert '<answer>IgA Nephropathy</answer>' in oe_no_his,   'FAIL: OE no-his missing answer format'
assert '<answer>IgA Nephropathy</answer>' in oe_with_his, 'FAIL: OE with-his missing answer format'

# Both must contain all three tool syntax lines
for name, template in [('mcq_no_his', mcq_no_his), ('mcq_with_his', mcq_with_his),
                        ('oe_no_his', oe_no_his),   ('oe_with_his', oe_with_his)]:
    assert '<med_search>' in template,       f'FAIL: {name} missing med_search'
    assert '<drug_kb>' in template,          f'FAIL: {name} missing drug_kb'
    assert '<guideline_search>' in template, f'FAIL: {name} missing guideline_search'

# WITH_HIS variants must have {memory_context} and {step_count}
assert '{memory_context}' in mcq_with_his, 'FAIL: MCQ with-his missing memory_context'
assert '{step_count}'     in mcq_with_his, 'FAIL: MCQ with-his missing step_count'
assert '{memory_context}' in oe_with_his,  'FAIL: OE with-his missing memory_context'
assert '{step_count}'     in oe_with_his,  'FAIL: OE with-his missing step_count'

# NO_HIS variants must NOT have {memory_context}
assert '{memory_context}' not in mcq_no_his, 'FAIL: MCQ no-his should not have memory_context'
assert '{memory_context}' not in oe_no_his,  'FAIL: OE no-his should not have memory_context'

# max_steps must be embedded (not a placeholder)
assert '5' in mcq_no_his, 'FAIL: max_steps not embedded in MCQ'
assert '{max_steps}' not in mcq_no_his, 'FAIL: {max_steps} placeholder not replaced'

print('PASS: all prompt dispatch checks correct')
"
```

Expected output:
```
PASS: all prompt dispatch checks correct
```

### 6.2 ValueError on unknown format

```bash
conda run -n alphaapollo python -c "
from alphaapollo.core.environments.prompts.medical_training import get_medical_training_prompt
try:
    get_medical_training_prompt('unknown_format', False, 5)
    print('FAIL: should have raised ValueError')
except ValueError as e:
    print(f'PASS: ValueError raised: {e}')
"
```

Expected output:
```
PASS: ValueError raised: Unknown fmt 'unknown_format'; expected 'mcq' or 'open_ended'
```

---

## Section 7: env_manager.py Registration (ENV-01)

**Requirements covered:** ENV-01 (env accessible via `config.env.env_name: medical_training` in training YAMLs)

**File:** `alphaapollo/core/environments/env_manager.py`

**What was added:**
1. `class MedicalTrainingEnvironmentManager(EnvironmentManagerBase):` — manages per-episode format selection and prompt construction
2. `elif "medical_training" in config.env.env_name.lower():` — routing block in `make_envs()`

**Key signature of MedicalTrainingEnvironmentManager:**
```python
class MedicalTrainingEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        # Reads config.env.medical_training.memory_type ("simple" or "score")
        # Defaults to "simple" if key absent

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        # kwargs: list of per-episode dicts with "question", "ground_truth", "format"
        # Stores self.formats list for build_text_obs() prompt selection

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        # Calls get_medical_training_prompt(fmt=self.formats[i], use_history=..., max_steps=...)
        # init=True -> NO_HIS template; init=False -> WITH_HIS template
```

### 7.1 Structural check

```bash
conda run -n alphaapollo python -c "
import ast
with open('alphaapollo/core/environments/env_manager.py') as f:
    src = f.read()

checks = [
    ('MedicalTrainingEnvironmentManager class',   'class MedicalTrainingEnvironmentManager'),
    ('medical_training registration block',        'elif \"medical_training\" in config.env.env_name.lower()'),
    ('build_medical_training_envs import',         'build_medical_training_envs'),
    ('MedicalTrainingEnvironmentManager used',     'MedicalTrainingEnvironmentManager(_envs'),
]

all_ok = True
for label, pattern in checks:
    found = pattern in src
    status = 'PASS' if found else 'FAIL'
    if not found: all_ok = False
    print(f'{status}: {label}')

# Validate file still parses as valid Python
ast.parse(src)
print('PASS: env_manager.py has valid Python syntax')

if all_ok:
    print('ALL CHECKS PASSED')
"
```

Expected output:
```
PASS: MedicalTrainingEnvironmentManager class
PASS: medical_training registration block
PASS: build_medical_training_envs import
PASS: MedicalTrainingEnvironmentManager used
PASS: env_manager.py has valid Python syntax
ALL CHECKS PASSED
```

### 7.2 Verify InformalMathTrainingEnvironmentManager is unchanged (regression check)

```bash
grep -n "class InformalMathTrainingEnvironmentManager" alphaapollo/core/environments/env_manager.py
```

Expected: one line showing the original class definition intact, e.g.:
```
281:class InformalMathTrainingEnvironmentManager(EnvironmentManagerBase):
```
(exact line number may vary; the key is the class definition is present and unchanged)

---

## Section 8: Full Regression Suite

**What is tested:** All 20 environment tests pass together — no regressions between modules, and the overall test count matches.

### 8.1 Run full environments test suite

```bash
conda run -n alphaapollo python -m pytest tests/environments/ -v --tb=short 2>&1 | tail -30
```

Expected: all 20 tests PASSED.

```
tests/environments/test_medical_env.py::test_tool_dispatch_med_search PASSED
tests/environments/test_medical_env.py::test_tool_dispatch_drug_kb PASSED
tests/environments/test_medical_env.py::test_tool_dispatch_guideline_search PASSED
tests/environments/test_medical_env.py::test_max_steps_terminates_episode PASSED
tests/environments/test_medical_env.py::test_tool_obs_role PASSED
tests/environments/test_medical_env.py::test_no_tool_call_terminates PASSED
tests/environments/test_medical_projection.py::test_med_search_extracted_correctly PASSED
tests/environments/test_medical_projection.py::test_drug_kb_extracted_correctly PASSED
tests/environments/test_medical_projection.py::test_answer_has_priority_over_tool_tag PASSED
tests/environments/test_medical_projection.py::test_no_tag_returns_empty_invalid PASSED
tests/environments/test_medical_projection.py::test_multiple_tool_tags_invalid PASSED
tests/environments/test_medical_verifier.py::test_mcq_correct_returns_1 PASSED
tests/environments/test_medical_verifier.py::test_mcq_wrong_returns_0 PASSED
tests/environments/test_medical_verifier.py::test_malformed_missing_answer_tag_returns_neg01 PASSED
tests/environments/test_medical_verifier.py::test_oe_exact_match_returns_1 PASSED
tests/environments/test_medical_verifier.py::test_oe_alias_match_returns_1 PASSED
tests/environments/test_medical_verifier.py::test_oe_wrong_returns_0 PASSED
tests/environments/test_medical_verifier.py::test_llm_judge_fires_for_oe_synonym PASSED
tests/environments/test_medical_verifier.py::test_llm_judge_disabled_by_default PASSED
tests/environments/test_medical_verifier.py::test_format_dispatch_mcq_never_calls_judge PASSED

20 passed in X.XXs
```

### 8.2 Quick summary count

```bash
conda run -n alphaapollo python -m pytest tests/environments/ -q --no-header 2>&1
```

Expected last line:
```
20 passed in X.XXs
```

---

## Section A: Per-Tool Testing (med_search / drug_kb / guideline_search)

This section verifies each medical tool individually using self-contained Python scripts. No GPU required. Uses the pre-built sample indexes in `data/medical/indexes/` (already present) or builds them from sample JSONL files (~30s).

### A.0 Prerequisites: Verify index exists (or build it)

```bash
# Check if sample indexes exist
ls data/medical/indexes/ 2>/dev/null || echo "No indexes yet — build them"
```

Expected output:
```
guideline_search  med_search
```

If indexes are missing, build them:

```bash
# Build med_search index from sample_pubmed.jsonl (takes ~30s, uses all-MiniLM-L6-v2)
conda run -n alphaapollo python -m alphaapollo.tools.medical.build_medical_index \
  --source data/medical/sample_pubmed.jsonl \
  --output data/medical/indexes/med_search \
  --format pubmed

# Build guideline_search index from sample_statpearls.jsonl
conda run -n alphaapollo python -m alphaapollo.tools.medical.build_medical_index \
  --source data/medical/sample_statpearls.jsonl \
  --output data/medical/indexes/guideline_search \
  --format statpearls
```

Expected after build:
```
data/medical/indexes/med_search/faiss.index
data/medical/indexes/med_search/bm25_corpus.pkl
data/medical/indexes/med_search/embeddings_meta.pkl
data/medical/indexes/guideline_search/faiss.index
...
```

Also run the existing build index test to confirm the build machinery works:

```bash
conda run -n alphaapollo python -m pytest tests/tools/test_build_medical_index.py -v --tb=short 2>&1 | tail -10
```

Expected: all tests pass.

### A.1 med_search — self-contained test script

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""Self-contained med_search tool test.
Tests: returns text_result and score; result is non-empty for known medical queries.
"""
import sys, os
os.chdir("/home/xiaofeng/workspace/AlphaApollo")  # ensure repo root

def test_med_search():
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup

    group = MedicalToolGroup(tool_config={
        "enable_med_search": True,
        "enable_drug_kb": False,
        "enable_guideline_search": False,
        "med_search_index_path": "data/medical/indexes/med_search",
        "drug_kb_path": "data/medical/sample_drugbank.json",
        "alias_table_path": "data/medical/alias_table.json",
    })

    # Test 1: Known medical query returns a result
    result = group.execute_tool("med_search", {"query": "myocardial infarction treatment"})
    assert "text_result" in result, f"Missing text_result: {result}"
    assert "score" in result, f"Missing score: {result}"
    assert isinstance(result["text_result"], str), "text_result must be str"
    assert len(result["text_result"]) > 0, "text_result must be non-empty"
    print(f"PASS test 1: non-empty result for 'myocardial infarction'")
    print(f"  score={result['score']}, preview: {result['text_result'][:80]!r}...")

    # Test 2: Result contains medically relevant content
    text = result["text_result"].lower()
    assert any(kw in text for kw in ["infarction", "myocardial", "tpa", "treatment", "1."]), \
        f"Expected medical content in result, got: {result['text_result'][:200]!r}"
    print(f"PASS test 2: result contains relevant medical content")

    # Test 3: Another query — hypertension
    result2 = group.execute_tool("med_search", {"query": "hypertension ACE inhibitor"})
    assert "text_result" in result2
    print(f"PASS test 3: hypertension query returns result")
    print(f"  preview: {result2['text_result'][:80]!r}...")

    print("\nAll med_search tests PASSED")

test_med_search()
PYEOF
```

### A.2 drug_kb — self-contained test script

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""Self-contained drug_kb tool test.
Tests: Warfarin lookup returns formatted drug info; alias lookup works; unknown drug handled.
"""
import sys, os
os.chdir("/home/xiaofeng/workspace/AlphaApollo")

def test_drug_kb():
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup

    group = MedicalToolGroup(tool_config={
        "enable_med_search": False,
        "enable_drug_kb": True,
        "enable_guideline_search": False,
        "drug_kb_path": "data/medical/sample_drugbank.json",
        "alias_table_path": "data/medical/alias_table.json",
    })

    # Test 1: Known drug (Warfarin) returns drug info
    result = group.execute_tool("drug_kb", {"query": "warfarin"})
    assert "text_result" in result, f"Missing text_result: {result}"
    assert "score" in result
    text = result["text_result"]
    assert isinstance(text, str) and len(text) > 0, "text_result must be non-empty"
    print(f"PASS test 1: Warfarin lookup returns result")
    print(f"  preview: {text[:120]!r}...")

    # Test 2: Result contains expected drug fields
    text_lower = text.lower()
    assert any(kw in text_lower for kw in ["warfarin", "drug:", "interactions", "indications"]), \
        f"Expected drug info fields in result, got: {text[:200]!r}"
    print(f"PASS test 2: result contains drug info fields")

    # Test 3: Another drug — Metformin
    result2 = group.execute_tool("drug_kb", {"query": "metformin"})
    assert "text_result" in result2
    print(f"PASS test 3: Metformin query returns result")
    print(f"  preview: {result2['text_result'][:80]!r}...")

    # Test 4: Unknown drug returns a graceful response (not a crash)
    result3 = group.execute_tool("drug_kb", {"query": "XYZ_nonexistent_drug_12345"})
    assert "text_result" in result3, "Unknown drug must still return text_result key"
    print(f"PASS test 4: Unknown drug handled gracefully: {result3['text_result'][:60]!r}")

    print("\nAll drug_kb tests PASSED")

test_drug_kb()
PYEOF
```

### A.3 guideline_search — self-contained test script

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""Self-contained guideline_search tool test.
Tests: hypertension guideline retrieval; StatPearls content; multiple queries.
"""
import sys, os
os.chdir("/home/xiaofeng/workspace/AlphaApollo")

def test_guideline_search():
    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup

    group = MedicalToolGroup(tool_config={
        "enable_med_search": False,
        "enable_drug_kb": False,
        "enable_guideline_search": True,
        "guideline_search_index_path": "data/medical/indexes/guideline_search",
        "drug_kb_path": "data/medical/sample_drugbank.json",
        "alias_table_path": "data/medical/alias_table.json",
    })

    # Test 1: Hypertension guideline lookup
    result = group.execute_tool("guideline_search", {"query": "hypertension treatment"})
    assert "text_result" in result, f"Missing text_result: {result}"
    assert "score" in result
    text = result["text_result"]
    assert isinstance(text, str) and len(text) > 0, "text_result must be non-empty"
    print(f"PASS test 1: hypertension guideline returns result")
    print(f"  score={result['score']}, preview: {text[:100]!r}...")

    # Test 2: Result contains StatPearls-style content (disease/criteria/treatment)
    text_lower = text.lower()
    assert any(kw in text_lower for kw in ["hypertension", "criteria", "treatment", "blood pressure", "1."]), \
        f"Expected StatPearls content, got: {text[:200]!r}"
    print(f"PASS test 2: result contains guideline content")

    # Test 3: Diabetes query
    result2 = group.execute_tool("guideline_search", {"query": "type 2 diabetes management"})
    assert "text_result" in result2
    print(f"PASS test 3: diabetes guideline returns result")
    print(f"  preview: {result2['text_result'][:80]!r}...")

    print("\nAll guideline_search tests PASSED")

test_guideline_search()
PYEOF
```

### A.4 All three tools together — full MedicalToolGroup test

Run the existing pytest suite for the tool group (this covers TOOL-04 and TOOL-05):

```bash
conda run -n alphaapollo python -m pytest tests/tools/test_medical_tool_group.py tests/tools/test_drug_kb.py tests/tools/test_medical_retriever.py -v --tb=short 2>&1 | tail -20
```

Expected: all tests pass (count may vary — the full suite from Phase 2 plan execution).

---

## Section B: Dataset Prep Testing (Phase 1 Adapters)

This section verifies each Phase 1 data adapter works end-to-end. All tests use in-memory fixtures — no network access or HuggingFace downloads required.

### B.0 Run all data_preprocess tests at once

```bash
conda run -n alphaapollo python -m pytest tests/data_preprocess/ -v --tb=short 2>&1 | tail -30
```

Expected: all tests pass. Tests are fully in-memory — no network access needed.

### B.1 DATA-01: MedQA (USMLE) adapter — prepare_medical_medqa.py

```bash
conda run -n alphaapollo python -m pytest tests/data_preprocess/test_prepare_medqa.py -v --tb=short 2>&1 | tail -12
```

Expected tests pass:
```
test_process_example_schema        PASSED  (7 output columns present)
test_process_example_ability       PASSED  (ability == 'medical')
test_process_example_format_mcq    PASSED  (env_kwargs.format == 'mcq')
test_process_example_ground_truth_is_letter  PASSED  (single uppercase letter)
test_process_example_options_in_prompt       PASSED  (A. B. C. D. in prompt)
test_process_example_reward_model_style      PASSED  (style == 'rule')
test_ability_constant              PASSED
```

Inline smoke (copy-pasteable):

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""DATA-01 inline smoke: MedQA adapter."""
import os; os.chdir("/home/xiaofeng/workspace/AlphaApollo")

from alphaapollo.data_preprocess.prepare_medical_medqa import process_example, ABILITY

row = {
    "question": "Which drug is first-line for hypertension in a diabetic?",
    "options": {"A": "ACE inhibitor", "B": "Beta blocker", "C": "Thiazide", "D": "CCB"},
    "answer": "A",
    "metamap_phrases": [],
}
result = process_example(row, idx=0, split="test", data_source="GBaker/MedQA-USMLE-4-options")

COLS = ["data_source", "prompt", "ability", "reward_model", "extra_info", "metadata", "env_kwargs"]
for col in COLS:
    assert col in result, f"Missing column: {col}"
assert result["ability"] == "medical"
assert result["env_kwargs"]["format"] == "mcq"
assert result["reward_model"]["ground_truth"] == "A"
assert ABILITY == "medical"
print("PASS: DATA-01 MedQA adapter — all 7 columns, format=mcq, ground_truth=A")
PYEOF
```

### B.2 DATA-02: MedXpertQA-Text adapter — prepare_medical_medxpertqa.py

```bash
conda run -n alphaapollo python -m pytest tests/data_preprocess/test_prepare_medxpertqa.py -v --tb=short 2>&1 | tail -10
```

Expected: all tests PASSED.

Inline smoke:

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""DATA-02 inline smoke: MedXpertQA adapter."""
import os; os.chdir("/home/xiaofeng/workspace/AlphaApollo")

from alphaapollo.data_preprocess.prepare_medical_medxpertqa import process_example

row = {
    "question": "A 45-year-old presents with chest pain. What is the diagnosis?",
    "options": ["A. Angina", "B. MI", "C. GERD", "D. Costochondritis"],
    "answer": "B",
    "explanation": "Elevated troponin confirms MI.",
}
result = process_example(row, idx=0, split="test", data_source="TsinghuaC3I/MedXpertQA")

COLS = ["data_source", "prompt", "ability", "reward_model", "extra_info", "metadata", "env_kwargs"]
for col in COLS:
    assert col in result, f"Missing column: {col}"
assert result["ability"] == "medical"
assert result["env_kwargs"]["format"] == "mcq"
print(f"PASS: DATA-02 MedXpertQA adapter — all 7 columns, format=mcq, ground_truth={result['reward_model']['ground_truth']!r}")
PYEOF
```

### B.3 DATA-03: MedAgentsBench adapter — prepare_medical_medagentsbench.py

```bash
conda run -n alphaapollo python -m pytest tests/data_preprocess/test_prepare_medagentsbench.py -v --tb=short 2>&1 | tail -10
```

Expected: all tests PASSED.

Inline smoke:

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""DATA-03 inline smoke: MedAgentsBench adapter."""
import os; os.chdir("/home/xiaofeng/workspace/AlphaApollo")

from alphaapollo.data_preprocess.prepare_medical_medagentsbench import process_example

row = {
    "Question": "What drug is first-line for hypertension in a diabetic patient?",
    "options": {"A": "ACE inhibitor", "B": "Beta blocker", "C": "Thiazide", "D": "Calcium channel blocker"},
    "Answer": "A",
    "task_type": "pharmacology",
    "difficulty": "hard",
}
result = process_example(row, idx=0, split="test", data_source="wanglab-stanford/MedAgentsBench")

COLS = ["data_source", "prompt", "ability", "reward_model", "extra_info", "metadata", "env_kwargs"]
for col in COLS:
    assert col in result, f"Missing column: {col}"
assert result["ability"] == "medical"
assert result["env_kwargs"]["format"] == "mcq"
print(f"PASS: DATA-03 MedAgentsBench adapter — all 7 columns, format=mcq, ground_truth={result['reward_model']['ground_truth']!r}")
PYEOF
```

### B.4 DATA-04: medical-o1 adapter — prepare_medical_o1.py

```bash
conda run -n alphaapollo python -m pytest tests/data_preprocess/test_prepare_medical_o1.py -v --tb=short 2>&1 | tail -10
```

Expected: all tests PASSED.

Inline smoke:

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""DATA-04 inline smoke: medical-o1 open-ended adapter."""
import os; os.chdir("/home/xiaofeng/workspace/AlphaApollo")

from alphaapollo.data_preprocess.prepare_medical_o1 import process_example

row = {
    "question": "What is the most common cause of nephrotic syndrome in adults?",
    "response": "<think>Membranous nephropathy is the leading cause in adults...</think>",
    "final_answer": "Membranous nephropathy",
}
result = process_example(row, idx=0, split="test", data_source="UCSC-VLAA/medical-o1-verifiable-problem")

COLS = ["data_source", "prompt", "ability", "reward_model", "extra_info", "metadata", "env_kwargs"]
for col in COLS:
    assert col in result, f"Missing column: {col}"
assert result["ability"] == "medical"
# medical-o1 is open-ended format
assert result["env_kwargs"]["format"] == "open_ended", f"Expected open_ended, got {result['env_kwargs']['format']!r}"
gt = result["reward_model"]["ground_truth"]
assert "membranous" in gt.lower() or "nephropathy" in gt.lower(), f"Expected full answer text in ground_truth, got: {gt!r}"
print(f"PASS: DATA-04 medical-o1 adapter — format=open_ended, ground_truth={gt!r}")
PYEOF
```

### B.5 DATA-05: MCQ->OE conversion — convert_mcq_to_open_ended.py

```bash
conda run -n alphaapollo python -m pytest tests/data_preprocess/test_convert_mcq_to_oe.py -v --tb=short 2>&1 | tail -10
```

Expected: all tests PASSED (uses injected mock llm_call — no real LLM needed).

Inline smoke:

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""DATA-05 inline smoke: MCQ->OE conversion with mock LLM."""
import os; os.chdir("/home/xiaofeng/workspace/AlphaApollo")

from alphaapollo.data_preprocess.convert_mcq_to_open_ended import convert_row

# Minimal MCQ row
row = {
    "data_source": "GBaker/MedQA-USMLE-4-options",
    "prompt": [
        {"role": "system", "content": "You are a medical expert."},
        {"role": "user",   "content": "Which is first-line for hypertension in diabetics?\nA. ACE inhibitor\nB. Beta blocker\nC. Thiazide\nD. CCB"},
    ],
    "ability": "medical",
    "reward_model": {"style": "rule", "ground_truth": "A"},
    "extra_info": {},
    "metadata": {},
    "env_kwargs": {"format": "mcq"},
}

# Mock LLM call: returns the full answer text for option A
mock_llm_response = "ACE inhibitor"
result = convert_row(row, llm_call=lambda prompt: mock_llm_response)

assert result is not None, "convert_row returned None"
assert result["env_kwargs"]["format"] == "open_ended", f"Expected open_ended, got {result['env_kwargs']['format']!r}"
gt = result["reward_model"]["ground_truth"]
assert gt == "ACE inhibitor", f"Expected 'ACE inhibitor', got {gt!r}"

# Verify options stripped from user message
user_msg = result["prompt"][1]["content"]
assert "A." not in user_msg and "B." not in user_msg, f"MCQ options should be removed: {user_msg[:200]!r}"

print(f"PASS: DATA-05 MCQ->OE conversion — format=open_ended, ground_truth={gt!r}")
print(f"  Options removed from prompt: user msg starts with {user_msg[:60]!r}...")
PYEOF
```

### B.6 DATA-06: Medical alias table — medical_alias.py + alias_table.json

```bash
conda run -n alphaapollo python -m pytest tests/data_preprocess/test_alias_table.py -v --tb=short 2>&1 | tail -10
```

Expected: all tests PASSED.

Inline smoke:

```bash
conda run -n alphaapollo python - <<'PYEOF'
"""DATA-06 inline smoke: MedicalAliasTable with real alias_table.json."""
import os; os.chdir("/home/xiaofeng/workspace/AlphaApollo")

from alphaapollo.data.medical_alias import MedicalAliasTable

alias_path = "data/medical/alias_table.json"
assert os.path.exists(alias_path), f"alias_table.json not found at {alias_path}"

table = MedicalAliasTable(alias_path)

# Test 1: resolve() returns canonical form for known aliases
canonical = table.resolve("paracetamol")
assert canonical is not None, "Expected 'paracetamol' to resolve to canonical name"
print(f"PASS test 1: resolve('paracetamol') -> {canonical!r}")

# Test 2: is_equivalent() — Warfarin == Coumadin (both in alias_table.json)
equiv = table.is_equivalent("Warfarin", "Coumadin")
assert equiv, "Expected Warfarin == Coumadin (both in sample alias_table.json)"
print(f"PASS test 2: is_equivalent('Warfarin', 'Coumadin') -> True")

# Test 3: Non-equivalent terms return False
non_equiv = table.is_equivalent("Warfarin", "Metformin")
assert not non_equiv, "Expected Warfarin != Metformin"
print(f"PASS test 3: is_equivalent('Warfarin', 'Metformin') -> False")

# Test 4: Unknown term resolves to None
unknown = table.resolve("XYZ_unknown_drug_99999")
assert unknown is None, f"Expected None for unknown term, got {unknown!r}"
print(f"PASS test 4: resolve('XYZ_unknown_drug_99999') -> None")

print(f"\nPASS: DATA-06 alias table — all 4 checks passed (loaded from {alias_path})")
PYEOF
```

---

## Section 9: Overall Pass/Fail Checklist

Complete this table after running all sections above. The guide is satisfied when all items are PASS.

| # | Section | Requirement | Command / Test | Expected | Result |
|---|---------|-------------|----------------|----------|--------|
| 0 | 0.5 | Setup | `conda run -n alphaapollo python --version` | Python 3.12.x | |
| 1 | 1.1 | Setup | `conda run -n alphaapollo python --version` | Python 3.12.x | |
| 2 | 1.2 | Setup | `ls alphaapollo/core/environments/medical_training/` | 5 files listed | |
| 3 | 2.1 | ENV-03/04/05 | `pytest test_medical_verifier.py -v` | 9 passed | |
| 4 | 2.2 | ENV-03 | Inline MCQ rewards | 1.0, 0.0, -0.1 | |
| 5 | 2.3 | ENV-03 | Inline OE alias match | Paracetamol->1.0, wrong->0.0 | |
| 6 | 2.4 | ENV-04 | LLM-judge mocked HTTP yes | 1.0, HTTP called | |
| 7 | 2.5 | ENV-04 | LLM-judge disabled by default | 0.0, no HTTP call | |
| 8 | 2.6 | ENV-05 | MCQ never calls judge | 1 passed | |
| 9 | 3.1 | ENV-01/02 | `pytest test_medical_env.py -v` | 6 passed | |
| 10 | 3.3 | ENV-01 | max_steps test individually | 1 passed | |
| 11 | 3.4 | ENV-02 | test_tool_obs_role individually | 1 passed | |
| 12 | 3.5 | ENV-02 | grep for role="user" in env.py | line 180 shown | |
| 13 | 4.1 | ENV-01 | `pytest test_medical_projection.py -v` | 5 passed | |
| 14 | 4.2 | ENV-01 | Inline projection 7 cases | All PASS | |
| 15 | 5.1 | ENV-01 | Package import smoke test | 2 lines PASS | |
| 16 | 5.2 | ENV-01 | grep format field in envs.py | 2 lines shown | |
| 17 | 5.3 | ENV-01 | envs.py syntax check | PASS printed | |
| 18 | 6.1 | ENV-05 | Prompt dispatch smoke test | PASS printed | |
| 19 | 6.2 | ENV-05 | ValueError for unknown fmt | PASS printed | |
| 20 | 7.1 | ENV-01 | env_manager structural check | ALL CHECKS PASSED | |
| 21 | 7.2 | ENV-01 | InformalMath class still present | grep finds it | |
| 22 | 8.1 | All | Full suite verbose | 20 passed | |
| 23 | 8.2 | All | Full suite summary | 20 passed | |
| A0 | A.0 | Tools setup | `ls data/medical/indexes/` shows med_search/ and guideline_search/ | Directories exist | |
| A1 | A.1 | TOOL-04 | med_search script | All med_search tests PASSED | |
| A2 | A.2 | TOOL-04 | drug_kb script | All drug_kb tests PASSED | |
| A3 | A.3 | TOOL-04 | guideline_search script | All guideline_search tests PASSED | |
| A4 | A.4 | TOOL-04/05 | `pytest test_medical_tool_group.py ...` | All tests pass | |
| B0 | B.0 | DATA-01~06 | `pytest tests/data_preprocess/ -v` | All tests pass | |
| B1 | B.1 | DATA-01 | MedQA inline smoke | PASS: all 7 columns, format=mcq | |
| B2 | B.2 | DATA-02 | MedXpertQA inline smoke | PASS: all 7 columns, format=mcq | |
| B3 | B.3 | DATA-03 | MedAgentsBench inline smoke | PASS: all 7 columns, format=mcq | |
| B4 | B.4 | DATA-04 | medical-o1 inline smoke | PASS: format=open_ended | |
| B5 | B.5 | DATA-05 | MCQ->OE inline smoke | PASS: format=open_ended, options removed | |
| B6 | B.6 | DATA-06 | alias table inline smoke | PASS: 4 alias checks | |

**Phase 3 is approved when all 24 + 5 (A0-A4) + 7 (B0-B6) = 36 checklist items are PASS.**

---

## Approval signal

After completing the checklist, type one of:

- `approved` — all 36 items pass, Phase 3 complete
- `approved-phase3-only` — the original 23 items pass (use if tool/data tests are blocked by missing index)
- `issues: <describe failures>` — list which section/item failed and the output you saw
