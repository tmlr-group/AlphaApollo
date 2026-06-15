# Method Formalization: Self-Distillation Policy Optimization for Agentic RAG

---

## 1. Motivation

Standard agentic RL training over RAG trajectories optimizes only on a single outcome reward **R** per trajectory. The rich textual content in retrieved documents **d** is used as context for the next reasoning step but is entirely discarded as a training signal. This represents a significant information bottleneck: every rollout contains potentially valuable knowledge in its retrieved documents, yet none of this information is exploited to produce denser learning signals.

We propose augmenting standard agentic RL with a per-step self-distillation loss derived from retrieved documents. By using the same model with and without document context as teacher and student respectively, we convert each retrieved document into a dense, token-level training signal at zero additional rollout cost.

---

## 2. Problem Setup

### 2.1 Agentic RAG Trajectory

Consider an agentic RAG system where a model interacts with a knowledge base over multiple steps. A trajectory of **N** retrieval steps takes the form:

```
τ = (q, r₁, a₁, d₁, r₂, a₂, d₂, ..., rₙ, aₙ, dₙ, rₙ₊₁, y)
```

where:
- **q** — the input question
- **rᵢ** — the reasoning step before the i-th retrieval
- **aᵢ** — the retrieval query issued at step i
- **dᵢ** — the document returned by the retrieval tool at step i
- **y** — the final answer
- **R** — the outcome reward for the trajectory (e.g., answer correctness)

### 2.2 Standard Agentic RL Objective

Standard methods (e.g., GRPO, Search-R1) optimize only on **R**:

```
J_RL(θ) = E_τ [ R · Σᵢ log πθ(rᵢ, aᵢ | context_i) ]
```

The documents **dᵢ** appear in context at inference time but contribute **no gradient signal** during training. This is the information bottleneck we address.

---

## 3. Core Idea: Documents as Self-Distillation Signals

### 3.1 Teacher-Student Construction

At each step **i**, after retrieving **dᵢ**, we construct a teacher-student pair from the *same model*:

```
Teacher:  πθ( · | q, r₁, a₁, d₁, ..., rᵢ, aᵢ, dᵢ)    ← sees document dᵢ
Student:  πθ( · | q, r₁, a₁, d₁, ..., rᵢ, aᵢ)         ← does not see dᵢ
```

Both teacher and student are the *same model πθ* at the current training step. The only difference is that the teacher has **dᵢ** appended to its context. The teacher therefore exploits the model's in-context learning ability to produce document-informed predictions, while the student must reason without it.

**The key asymmetry:** at inference time, the student *will* see **dᵢ** (RAG is always online). But at the token positions corresponding to **rᵢ₊₁** in the *training objective*, we evaluate the student *without* **dᵢ**, creating a real information gap that drives the distillation signal.

### 3.2 Per-Step Distillation Loss

For each step **i**, we compute the KL divergence between teacher and student distributions over the tokens of the next reasoning step **rᵢ₊₁**:

```
L_distill_i(θ) = KL( πθ(rᵢ₊₁ | ... with dᵢ) ‖ πθ(rᵢ₊₁ | ... without dᵢ) )
```

This KL measures how much the document **dᵢ** changes the model's predictions for the subsequent reasoning. A large KL indicates the document contains information that is genuinely informative to the next step — and therefore worth learning from. A small KL indicates the document is noise or redundant with parametric knowledge, and the signal naturally attenuates.

**Key property:** KL acts as an automatic document value filter. No external relevance scorer is needed — the model's own distributional shift is the signal.

---

## 4. Full Training Objective

### 4.1 Per-Step Loss

The loss at step i combines the standard policy gradient term with the self-distillation term:

```
L_i(θ) = R · log πθ(rᵢ, aᵢ | context_i)
        + λ · R · KL( πθ(rᵢ₊₁ | with dᵢ) ‖ πθ(rᵢ₊₁ | without dᵢ) )
```

where λ is a scalar hyperparameter balancing the two objectives.

### 4.2 Full Trajectory Loss

The total loss aggregates over all N retrieval steps in the trajectory:

```
L(θ) = Σᵢ₌₁ᴺ L_i(θ)
     = R · Σᵢ log πθ(rᵢ, aᵢ | context_i)
       + λ · R · Σᵢ KL( πθ(rᵢ₊₁ | with dᵢ) ‖ πθ(rᵢ₊₁ | without dᵢ) )
```

### 4.3 Design Choices and Rationale

**Same R weights both terms.**
Both the RL term and the distillation term are weighted by the same outcome reward **R**. This ensures the distillation signal is only strengthened for trajectories that are globally correct. If the overall trajectory fails, distilling its intermediate documents is discouraged — we do not want to internalize knowledge from a trajectory that led to a wrong answer.

**No additional rollouts.**
Both teacher and student are evaluated on the *same trajectory* that was already sampled for the RL update. The student probability p(rᵢ₊₁ | without dᵢ) is computed as an additional forward pass with dᵢ masked from the context — there is no need to re-sample or run a separate inference step.

**No external teacher.**
Unlike KDRL or standard knowledge distillation, no stronger external model is required. The teacher is the model itself conditioned on the retrieved document. This is pure self-distillation — the only knowledge source is the document **dᵢ** returned by the retrieval tool.

**Uniform step weighting.**
All N retrieval steps are weighted equally by **R**. We do not apply step-specific decay (e.g., by position in trajectory) because there is no a priori reason to assume earlier retrievals are more valuable than later ones — in complex multi-hop reasoning, the final retrieval may contain the most critical evidence.

---

## 5. Why This Improves Training Efficiency

### 5.1 Dense vs. Sparse Signals

Standard agentic RL provides one scalar reward **R** per trajectory of potentially hundreds of tokens. This creates a severe credit assignment problem: the model receives no token-level guidance about which specific reasoning steps or retrieval decisions contributed to the outcome.

Our method adds **N** dense distillation terms per trajectory, each providing token-level supervision for the reasoning step following each retrieval. The total information content of the training signal scales with the number of retrieval steps, rather than being fixed at one scalar.

### 5.2 The Self-Adaptive Property

The KL-based distillation has a natural self-adaptive property:

| Document Quality | KL Magnitude | Training Effect |
|---|---|---|
| Highly relevant | Large | Strong distillation — knowledge internalised |
| Noise / irrelevant | Small | Weak signal — noise not amplified |
| Redundant with parametric knowledge | Near zero | No wasted gradient — already known |

### 5.3 Mutual Reinforcement with RL

The RL term and the distillation term reinforce each other through a positive feedback loop:

1. RL (via outcome reward) pushes the model to issue better retrieval queries, improving document relevance
2. Better documents produce larger KL signals, strengthening the distillation loss
3. Stronger distillation internalises more domain knowledge into parameters
4. Richer parametric knowledge enables better retrieval query formulation

Crucially, the RL signal *bootstraps* this loop from the start: even when distillation signals are weak early in training (due to noisy retrievals), outcome reward continues to improve retrieval quality. There is no cold-start problem.

---

## 6. Relation to Prior Work

| Method | Teacher source | Agentic multi-step | Doc as training signal |
|---|---|---|---|
| SDFT | Same model + demonstration | No | Offline, oracle retrieval |
| SDPO | Same model + env feedback | No | No |
| RLTF | Same model + text feedback | Partial | No |
| KDRL | Stronger external model | No | No |
| Knowledgeable-R1 | Two separate trajectories | Single-step | No |
| R3-RAG | External relevance score | Yes | As process reward only |
| **Ours** | **Same model + retrieved doc** | **Yes, multi-step** | **Yes — dense KL signal** |

**Key differentiator:** This is the only method that (1) operates in an online multi-step agentic RAG setting, (2) uses retrieved documents themselves as the distillation signal, (3) requires no external teacher model, no additional rollouts, and no human annotations, and (4) unifies the RL and distillation objectives under a single outcome reward weight.

---

## 7. Algorithm

```
Algorithm: Training Step

Input:  question q, knowledge base K, policy πθ, hyperparameter λ
Output: gradient update Δθ

1.  Sample trajectory τ using current policy πθ with RAG:
      τ = (q, r₁, a₁, d₁, r₂, a₂, d₂, ..., rₙ, aₙ, dₙ, rₙ₊₁, y)

2.  Compute outcome reward R = reward(y, q)

3.  L_total ← 0

4.  For i = 1 to N:

    a. Compute RL term:
         L_RL_i = log πθ(rᵢ, aᵢ | q, r₁, a₁, d₁, ..., rᵢ₋₁, aᵢ₋₁, dᵢ₋₁)

    b. Compute teacher distribution (forward pass WITH dᵢ):
         p_teacher = πθ( · | q, r₁, a₁, d₁, ..., rᵢ, aᵢ, dᵢ)

    c. Compute student distribution (forward pass WITHOUT dᵢ):
         p_student = πθ( · | q, r₁, a₁, d₁, ..., rᵢ, aᵢ)
         [same context as teacher but dᵢ is masked]

    d. Compute distillation term over tokens of rᵢ₊₁:
         L_distill_i = KL(p_teacher ‖ p_student)

    e. Accumulate:
         L_total += R · L_RL_i + λ · R · L_distill_i

5.  Backpropagate L_total and update θ
```

---

## 8. Computational Overhead

Our method requires two forward passes per retrieval step (teacher and student) instead of one:

- **Extra forward passes:** N additional forward passes per trajectory (one masked-context pass per retrieval step). No additional rollouts are needed.
- **Memory:** Minimal overhead — both passes use the same model weights. The masked context is slightly shorter than the full context, so the student pass is marginally cheaper than the teacher pass.
- **Overall:** Approximately 2× the forward-pass cost of standard agentic RL per trajectory. This is offset by improved sample efficiency — fewer trajectories are needed to reach the same performance level.

---

## 9. Novelty Summary

**1. Retrieved documents as online self-distillation signals.**
For the first time, retrieved documents are used not only as context but as *training signals* within an online RL loop. No prior agentic RL method exploits this information source.

**2. KL divergence as automatic document value filter.**
The magnitude of the per-step KL naturally reflects how much information the document adds beyond the model's parametric knowledge. Relevant documents produce strong signals; irrelevant documents attenuate automatically. No external relevance scorer is required.

**3. Unified objective under a single outcome reward.**
Both the RL term and the distillation term are weighted by the same **R**. This ensures the document knowledge internalized during training is always conditioned on trajectory-level correctness, avoiding distillation from incorrect reasoning chains.

**4. Zero additional rollout cost.**
The distillation signal is derived from a masked re-evaluation of an already-sampled trajectory. Unlike methods that require paired trajectories or additional rollouts, this method adds no sampling overhead.
