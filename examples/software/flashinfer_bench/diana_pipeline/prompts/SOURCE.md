# Prompt provenance

Adapted from [flashinfer-ai/mlsys26-agent-baseline](https://github.com/flashinfer-ai/mlsys26-agent-baseline/tree/780e8878661afd9b4e974c03882912d3041098c9),
commit `780e8878661afd9b4e974c03882912d3041098c9`, Apache-2.0 (see LICENSE).
The source files are `prompt/proposer_prompt.py` and `prompt/tuner_prompt.py`.

Only the proposer problem statement and Triton instruction, and the tuner problem
statement, hardware block and task instruction are used. Adaptations: write
`main.py` through Pi file tools instead of returning code or using str_replace;
state Triton 3.6.0; disclose five evaluation trials. Hardware placeholders are
filled with A100 PCIe 40GB / Ampere SM80. The tuner retains all prior candidate
sources and workload feedback. No optimized baseline code is added to prompts.

These templates describe the **explicit 3 warmups / 100 iterations / 5 trials
experiment**, not the upstream script defaults (3 / 5 / 1). The runner refuses
this prompt profile with another timing protocol. Prompt hashes are recorded
per round. Existing runs are not upgraded by changing these files.
