# Bounded AFlow Workflow Optimizer

## Ownership

The provider-neutral loader, source fingerprint, bounded regeneration policy,
official-controller construction, and `AFlowWorkflowOptimizer` live in
`alphahebe.optimizers.aflow`. They know nothing about AlphaApollo and depend on the
method-local `AFlowArtifactAdapter` protocol. A provider supplies serialization,
validation, digesting, candidate parsing, and representation-specific proposal
instructions through that port.

AlphaApollo's implementation is the Workflow artifact adapter under
`alphaapollo.applications.optimization.adapters.workflow`. It contains no AFlow
search or optimizer class. The sibling prompt adapter exposes only the prompt view
needed by prompt optimizers; AFlow does not get a special application-layer branch.

Together they preserve AFlow's parent selection, LLM expansion, experience updates,
repeated validation, and convergence behavior. AFlow owns only this method-local
search behavior and its diagnostic workspace.

AlphaApollo's immutable `RunConfig` remains the only executable Workflow
representation. AlphaHebe's `WorkflowOptimizationController` owns the trial budget,
allowed-field policy, materialization, lineage, execution identities, final matched
incumbent/candidate evaluation, and `gate_decision`. The optimizer cannot change the
dataset, runtimes, verifiers, Environment, output, execution, or scorer envelope, and
it cannot promote its internal winner.

## Data flow

```text
incumbent RunConfig
    -> AlphaApollo WorkflowArtifactAdapter
    -> AlphaHebe AFlowWorkflowOptimizer.optimize(...)
    -> official AFlow Optimizer.optimize("Graph")
    -> complete WorkflowConfig JSON child
    -> candidate RunConfig using the incumbent fixed envelope
    -> controller-owned WorkflowTrialEvaluator
    -> validated/materialized/executed trial evidence
    -> AFlow search ledger and next parent selection
    -> WorkflowCandidateProposal
    -> centralized validation and child materialization
    -> matched final incumbent/candidate execution
    -> gate_decision retain or rollback
```

AFlow supplies a human-readable label such as
`aflow-round-000002-repeat-001`. The metered evaluator assigns the authoritative
monotonic execution ID, for example
`trial-000002-aflow-round-000002-repeat-001`. Both values are stored, but artifacts
and execution evidence use the controller ID so a repeated method label cannot
collide with an earlier trial.

The search record fingerprints every Python source beneath the caller-supplied
AFlow checkout's `scripts/` directory. This content digest identifies the code that
was actually loaded even when the checkout is an archive without Git metadata.
Event loops created by the official optimizer are scoped to one search and closed
when that search returns; the caller's event-loop binding is left unchanged.

The budget includes AFlow's incumbent measurements and child measurements. One search
round with one validation therefore requires two trials. When the configured rounds
do not fit, the optimizer reduces the number of search rounds before starting. A
budget too small for one incumbent/child comparison fails explicitly.

## Failure behavior

Every AFlow validation crosses the same metered evaluator used by other iterative
optimizers. Invalid or unauthorized candidates fail before execution. Failed,
missing, mismatched, or non-finite execution evidence raises an optimizer error; it is
never converted to zero. A search that never produces a measured child also fails
explicitly instead of returning a normal-looking unchanged result. The shared
controller records that failure and retains the incumbent.

The AFlow workspace is new for each optimizer call. Resume from an existing AFlow
results ledger is intentionally unsupported because cached scores would bypass the
current controller budget and execution-evidence binding. AFlow's internal best score
is search evidence only; the normal final gate independently reruns the incumbent and
candidate before promotion.

## Artifact support

The AlphaApollo optimization application currently supports prompt and Workflow
artifacts. Tool optimization is intentionally absent: tool registration and Workflow
tool grants do not yet constitute a standalone versioned tool artifact that can be
materialized and evaluated safely. A future tool adapter should be added only after
those canonical lifecycle contracts exist.
