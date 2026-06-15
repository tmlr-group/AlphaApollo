# Medical Tools — Input / Output Samples

**Date:** 2026-03-18
**Tools:** `med_search` · `drug_kb` · `guideline_search`
**Index:** `data/medical/indexes/` (pre-built)
**Runtime:** `alphadiana` conda env (Python 3.11.14)

---

## Tool 1: `med_search`

PubMed 风格文献检索工具。输入医学查询，返回最相关的论文摘要列表（BM25 + dense hybrid retrieval）。

**返回结构：**
```
{
  "text_result": str,   # 格式化的检索结果，编号列表
  "score": int          # 1 = 命中，0 = 未命中
}
```

---

### 查询 1：`"myocardial infarction treatment"`

**Input:**
```json
{ "query": "myocardial infarction treatment" }
```

**Output:**
```
score: 1

text_result:
1. Thrombolytic Therapy in Acute Myocardial Infarction
   Background: Early thrombolytic therapy reduces mortality in ST-elevation myocardial
   infarction (STEMI). Methods: Randomized trial of tPA vs placebo in 500 patients.
   Results: 30-day mortality reduced from 12% to 7% (p<0.001). Conclusion: tPA
   significantly improves outcomes in acute MI when given within 6 hours of symptom onset.

2. Dual Antiplatelet Therapy After Myocardial Infarction
   Aspirin plus clopidogrel reduces recurrent ischemic events following acute coronary
   syndrome. The CURE trial demonstrated a 20% relative risk reduction in cardiovascular
   death and myocardial infarction over 9 months. Duration of dual antiplatelet therapy
   should be individualized based on bleeding and ischemic risk.

3. Beta Blocker Therapy in Acute Myocardial Infarction
   Beta blockers reduce infarct size and ventricular arrhythmias when initiated early in
   STEMI. Oral metoprolol within 24 hours of MI onset reduces 28-day mortality. Long-term
   beta blocker therapy is recommended for all post-MI patients with reduced ejection fraction.

4. Percutaneous Coronary Intervention for Myocardial Infarction
   Primary PCI is the preferred reperfusion strategy for STEMI when available within 90
   minutes. This meta-analysis of 23 trials (n=7,739) showed PCI superior to thrombolysis
   for reducing death (7% vs 9%), reinfarction (3% vs 7%), and stroke (1% vs 2%).
   Door-to-balloon time under 90 minutes is the key quality metric.

5. Statin Therapy and Secondary Prevention After MI
   High-intensity statin therapy reduces major adverse cardiovascular events in post-MI
   patients. The PROVE-IT trial showed atorvastatin 80mg superior to pravastatin 40mg in
   reducing cardiovascular death and nonfatal myocardial infarction. Early initiation and
   sustained use are critical for optimal benefit.
```

---

### 查询 2：`"hypertension ACE inhibitor"`

**Input:**
```json
{ "query": "hypertension ACE inhibitor" }
```

**Output:**
```
score: 1

text_result:
1. ACE Inhibitors in Hypertension: Clinical Outcomes
   ACE inhibitors provide effective blood pressure lowering and organ protection in
   hypertensive patients. In the HOPE trial, ramipril 10mg reduced cardiovascular death,
   MI, and stroke by 22% in high-risk patients. ACE inhibitors are first-line for
   hypertension in patients with diabetes or chronic kidney disease.

2. Heart Failure with Reduced Ejection Fraction: Evidence-Based Management
   Guideline-directed medical therapy for HFrEF includes ACE inhibitor or ARB, beta
   blocker, mineralocorticoid receptor antagonist, and SGLT2 inhibitor. Sacubitril/valsartan
   (ARNI) reduces cardiovascular mortality compared to enalapril alone (PARADIGM-HF).
   Device therapy including ICD and CRT should be considered in eligible patients.

3. Lifestyle Modification for Hypertension Management
   Non-pharmacological interventions including DASH diet, sodium restriction, weight loss,
   and regular aerobic exercise can reduce systolic blood pressure by 5-15 mmHg. These
   lifestyle changes are recommended as first-line treatment for stage 1 hypertension and
   as adjuncts to pharmacotherapy for all hypertensive patients.

4. Calcium Channel Blockers in Hypertension Treatment
   Dihydropyridine calcium channel blockers (amlodipine, nifedipine) effectively reduce
   blood pressure and are particularly useful in isolated systolic hypertension. The ALLHAT
   trial showed amlodipine equivalent to chlorthalidone for primary prevention of
   cardiovascular events. They are preferred in elderly patients and those with angina.

5. Thiazide Diuretics as First-Line Antihypertensive Therapy
   Chlorthalidone and hydrochlorothiazide reduce blood pressure by promoting sodium and
   water excretion. ALLHAT demonstrated thiazide-type diuretics superior to other
   antihypertensive drug classes in preventing fatal coronary heart disease. Hypokalemia
   and hyperuricemia are common metabolic side effects requiring monitoring.
```

---

## Tool 2: `drug_kb`

药物知识库查询工具。输入药物名称（支持别名解析），返回结构化药物信息。

**返回结构：**
```
{
  "text_result": str,   # 格式化的药物信息（字段：Drug / Interactions / Indications / Contraindications / Dosage）
  "score": int          # 1 = 找到，0 = 未找到
}
```

---

### 查询 1：`"warfarin"`

**Input:**
```json
{ "query": "warfarin" }
```

**Output:**
```
score: 1

text_result:
Drug: warfarin
Interactions: Aspirin, NSAIDs (ibuprofen, naproxen), amiodarone, fluconazole,
              metronidazole, rifampin, vitamin K supplements
Indications: Atrial fibrillation (stroke prevention), venous thromboembolism (DVT, PE),
             mechanical prosthetic heart valves
Contraindications: Active major bleeding, pregnancy (first trimester — teratogenic),
                   severe hepatic insufficiency, recent neurosurgery or eye surgery
Dosage: Individualized per INR; typical starting dose 2-5 mg/day;
        target INR 2-3 for most indications, 2.5-3.5 for mechanical mitral valve
```

---

### 查询 2：`"metformin"`

**Input:**
```json
{ "query": "metformin" }
```

**Output:**
```
score: 1

text_result:
Drug: metformin
Interactions: IV contrast dye (hold 48h before/after), alcohol (lactic acidosis risk),
              cimetidine (increases metformin levels), vancomycin
Indications: Type 2 diabetes mellitus (first-line), polycystic ovary syndrome (PCOS),
             prevention of type 2 diabetes in high-risk patients
Contraindications: eGFR < 30 mL/min/1.73m2, acute kidney injury, metabolic acidosis
                   (including diabetic ketoacidosis), severe hepatic disease
Dosage: 500-850 mg twice daily with meals; maximum 2550 mg/day;
        titrate slowly to reduce GI side effects
```

---

### 查询 3：`"XYZ_nonexistent_drug"` — 未知药物降级处理

**Input:**
```json
{ "query": "XYZ_nonexistent_drug" }
```

**Output:**
```
score: 0

text_result:
Drug 'XYZ_nonexistent_drug' not found in the knowledge base.
```

---

## Tool 3: `guideline_search`

临床指南检索工具。输入临床问题，返回最相关的 StatPearls 风格指南条目（诊断标准 + 治疗方案）。

**返回结构：**
```
{
  "text_result": str,   # 格式化的指南条目，每条包含 Criteria + Treatment
  "score": int          # 1 = 命中，0 = 未命中
}
```

---

### 查询 1：`"hypertension treatment"`

**Input:**
```json
{ "query": "hypertension treatment" }
```

**Output:**
```
score: 1

text_result:
1. Hypertension — Secondary
   Criteria: Hypertension caused by identifiable underlying condition. Common causes:
   primary aldosteronism (elevated aldosterone-renin ratio), renovascular hypertension
   (renal artery stenosis on Doppler), obstructive sleep apnea (witnessed apneas,
   daytime somnolence), pheochromocytoma (episodic headache, palpitations, sweating),
   Cushing syndrome (moon facies, central obesity, striae). Suspect when hypertension
   onset < 30 years, sudden worsening, resistant to three agents, or associated clues.
   Treatment: Primary aldosteronism: adrenalectomy if unilateral adenoma, or
   spironolactone/eplerenone for bilateral hyperplasia. Renovascular: renal artery
   stenting if fibromuscular dysplasia, ACE inhibitor/ARB with caution. Obstructive
   sleep apnea: CPAP reduces blood pressure ~2-3 mmHg. Pheochromocytoma: surgical
   resection after alpha-blockade (phenoxybenzamine) then beta-blockade. Cushing:
   treat underlying cause (surgery, radiation, or adrenal enzyme inhibitors).

2. Hypertension
   Criteria: Sustained blood pressure >= 130/80 mmHg on two separate measurements.
   Stage 1: 130-139/80-89 mmHg. Stage 2: >= 140/90 mmHg. Hypertensive urgency:
   > 180/120 without end-organ damage. Hypertensive emergency: > 180/120 with
   end-organ damage (e.g., hypertensive encephalopathy, acute kidney injury).
   Treatment: Stage 1: Lifestyle modifications (DASH diet, aerobic exercise >= 150
   min/week, weight loss, sodium < 2.3 g/day, limit alcohol). Stage 2 or high-risk:
   Add pharmacotherapy — first-line agents include ACE inhibitors, ARBs, thiazide
   diuretics, or calcium channel blockers. Combination therapy (e.g., ACE inhibitor +
   CCB) preferred for BP > 20/10 above goal. Avoid beta-blockers as first-line unless
   compelling indication (heart failure, post-MI, tachyarrhythmia). Target BP < 130/80
   for most adults with hypertension.

3. Hypertension — Resistant
   Criteria: Blood pressure that remains above goal despite concurrent use of three
   antihypertensive agents of different classes at optimal doses, one of which is a
   diuretic. Pseudoresistance must be excluded (white coat effect, medication
   non-adherence, inaccurate measurement). True resistant hypertension affects
   approximately 10-15% of treated hypertensive patients.
   Treatment: Optimize existing three-drug regimen; ensure thiazide-like diuretic
   (chlorthalidone preferred over hydrochlorothiazide). Add mineralocorticoid receptor
   antagonist (spironolactone 25-50 mg/day) as fourth agent — strongest evidence for
   add-on therapy. Consider renal denervation for select patients. Evaluate for
   secondary causes: primary aldosteronism, renovascular hypertension, obstructive
   sleep apnea, pheochromocytoma, Cushing syndrome.

4. Heart Failure with Preserved Ejection Fraction (HFpEF)
   Criteria: Heart failure with LVEF >= 50%. Symptoms identical to HFrEF: dyspnea,
   orthopnea, fatigue. Diagnosis requires elevated filling pressures (E/e' ratio > 14
   on echo, elevated BNP/NT-proBNP) plus normal or near-normal LVEF. Often associated
   with hypertension, obesity, atrial fibrillation, type 2 diabetes, and older age.
   Treatment: Treat underlying comorbidities aggressively. SGLT2 inhibitors
   (empagliflozin, dapagliflozin) reduce HF hospitalizations — now recommended.
   Diuretics for volume overload. Spironolactone has modest evidence for reducing
   hospitalization. No mortality benefit shown for ACE inhibitors, ARBs, or
   beta-blockers in HFpEF.

5. Heart Failure with Reduced Ejection Fraction (HFrEF)
   Criteria: Heart failure with LVEF <= 40%. Symptoms: dyspnea on exertion or at rest,
   orthopnea, paroxysmal nocturnal dyspnea, fatigue. BNP > 100 pg/mL or NT-proBNP
   > 300 pg/mL supports diagnosis.
   Treatment: Guideline-directed medical therapy (GDMT): ACE inhibitor/ARB or
   sacubitril-valsartan (ARNI preferred), beta-blocker (carvedilol, metoprolol
   succinate, or bisoprolol), mineralocorticoid receptor antagonist, SGLT2 inhibitor
   (dapagliflozin or empagliflozin). ICD if LVEF <= 35% after 3+ months GDMT.
   CRT-D if LVEF <= 35% with LBBB and QRS >= 150 ms. Diuretics for symptom relief.
```

---

### 查询 2：`"type 2 diabetes management"`

**Input:**
```json
{ "query": "type 2 diabetes management" }
```

**Output:**
```
score: 1

text_result:
1. Type 2 Diabetes Mellitus — Complications
   Criteria: Microvascular: diabetic nephropathy (albuminuria > 30 mg/g creatinine or
   eGFR < 60 mL/min/1.73m2), retinopathy, peripheral neuropathy (symmetric distal
   sensory loss). Macrovascular: ASCVD is leading cause of mortality.
   Treatment: Nephropathy: ACE inhibitor or ARB first-line for albuminuria; SGLT2
   inhibitor reduces CKD progression. Retinopathy: laser photocoagulation for
   proliferative; anti-VEGF injections for DME. Neuropathy: pregabalin, duloxetine,
   or gabapentin for painful peripheral neuropathy. ASCVD prevention: high-intensity
   statin, aspirin if high CV risk, blood pressure < 130/80 mmHg.

2. Type 2 Diabetes Mellitus — Diagnosis
   Criteria: Fasting plasma glucose (FPG) >= 126 mg/dL on two occasions; 2-hour plasma
   glucose >= 200 mg/dL during 75 g OGTT; HbA1c >= 6.5% on two occasions; or random
   plasma glucose >= 200 mg/dL with classic hyperglycemic symptoms. Prediabetes:
   FPG 100-125 mg/dL, OGTT 2-hr 140-199 mg/dL, or HbA1c 5.7-6.4%.
   Treatment: Lifestyle intervention: weight loss 5-10%, Mediterranean or
   low-carbohydrate diet, aerobic exercise >= 150 min/week. First-line pharmacotherapy:
   metformin (if eGFR >= 30). Second-line based on comorbidities: SGLT2 inhibitor
   (with ASCVD, HF, or CKD), GLP-1 receptor agonist (with ASCVD or weight loss needed),
   DPP-4 inhibitor, sulfonylurea. HbA1c target: < 7% for most adults.

3. Heart Failure with Preserved Ejection Fraction (HFpEF)
   Criteria: LVEF >= 50%, often associated with hypertension, obesity, atrial
   fibrillation, type 2 diabetes, and older age.
   Treatment: SGLT2 inhibitors (empagliflozin, dapagliflozin) reduce HF
   hospitalizations. Diuretics for volume overload. Salt restriction and fluid
   management.

4. Hypertension
   Criteria: Sustained blood pressure >= 130/80 mmHg on two separate measurements.
   Treatment: First-line agents include ACE inhibitors, ARBs, thiazide diuretics, or
   calcium channel blockers. Target BP < 130/80 for most adults.

5. Atrial Fibrillation — Stroke Prevention
   Criteria: Stroke risk stratification using CHA2DS2-VASc score. Score >= 2 in men
   or >= 3 in women: OAC strongly recommended.
   Treatment: Preferred anticoagulants: direct oral anticoagulants (DOACs) —
   apixaban, rivaroxaban, dabigatran, edoxaban. Warfarin (INR 2.0-3.0) if valvular AF.
   Left atrial appendage occlusion (WATCHMAN device) for patients who cannot tolerate
   long-term anticoagulation. Aspirin alone is NOT adequate stroke prophylaxis in AF.
```

---

## 小结

| 工具 | 检索类型 | 数据来源 | 返回格式 | 未命中处理 |
|---|---|---|---|---|
| `med_search` | BM25 + dense hybrid | PubMed 风格论文摘要 | 编号列表，每条含标题+摘要 | — |
| `drug_kb` | 精确 + 别名匹配 | DrugBank 风格结构化药物库 | 字段化文本（5 个字段） | 明确提示 "not found", score=0 |
| `guideline_search` | BM25 + dense hybrid | StatPearls 风格临床指南 | 编号列表，每条含 Criteria + Treatment | — |


pytest tests/eval/test_eval_bench_mmlu_pro.py::test_benchmark_name_field \
         tests/eval/test_eval_bench_medmcqa.py::test_benchmark_name_field \
         tests/eval/test_eval_bench_pubmedqa.py::test_benchmark_name_field -v