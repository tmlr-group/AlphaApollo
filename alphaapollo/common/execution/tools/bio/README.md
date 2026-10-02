# Bio tools

This package owns model-visible tool contracts and scientific execution.
`common/environment/bio/` binds tool grants; `examples/bio/` assembles task inputs.

| Module family | Responsibility |
| --- | --- |
| `tool_executor.py` | Tool schemas, catalog, dispatch, grants, and result publication |
| `sandbox.py`, `container_entrypoint.py`, `evidence.py` | Isolation, fixed operations, and receipts |
| `vc.py`, `budgeted_state_predictor.py` | STATE prediction and budgeted response acquisition |
| `state_operation.py`, `state_image_identity.py`, `state_parity_operation.py` | In-container STATE execution, identity, and replay |
| `analysis*.py`, `response_matrix_inspection.py` | Matrix inspection and scientific analysis |
| `chemistry*.py` | Compound analysis |
| `retrieval*.py` | Evidence retrieval from a task-bound snapshot |
| `mcp.py` | External-agent transport adapter |

`budgeted_state_predictor.py` owns prediction, readout application, and budget settlement.
It consumes the ledger and readout from `common/execution/bio/`. The example
factory selects grants and constructs the task-bound executor.

`scientific.py`, `response_matrix.py`, and `adaptive_vc.py` preserve established
imports through re-exports. Internal callers use the implementation modules.
`AdaptiveVCPredictor` remains an alias of `BudgetedStatePredictor`.
