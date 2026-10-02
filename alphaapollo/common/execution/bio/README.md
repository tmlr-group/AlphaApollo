# Bio execution

This package owns reusable Bio execution contracts and state. Task and Agent
composition lives in `examples/bio/` and uses the shared Workflow runtime.

| Module | Responsibility |
| --- | --- |
| `schemas.py` | Candidate identity shared by preparation and grading |
| `state_binding.py` | Reviewed model bindings, public axes, and STATE control identity |
| `state_inference.py` | Sandboxed inference and receipt-backed output reuse |
| `state_parity.py` | Native/Apollo replay comparison |
| `state_eligibility.py` | Offline compatibility audit against frozen PerturbHD tasks |
| `inference_budget.py` | Candidate-cell reservations, settlement, and evidence ledger |
| `target_scoring.py` | TRAIN fitting, frozen coefficients, and matrix scoring |
| `evolution.py` | Accept/rollback evolution state |
| `strategy_evaluation.py` | Scientific-tool execution for ranking strategies |
| `vc_baseline.py` | Deterministic effect ranking |

Budget and readout implementations import shared execution contracts. They own
their validation and numerical behavior. The example and preparation exports
preserve object identity with these implementations.

`state_model.py` and `state.py` preserve established imports through re-exports.
Internal callers use `state_binding.py` and `state_inference.py` directly.
