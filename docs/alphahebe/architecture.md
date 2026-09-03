# AlphaHebe artifact-search architecture

AlphaHebe and AlphaApollo are independent modules. AlphaHebe owns the
provider-neutral candidate lifecycle; AlphaApollo owns executable Workflow schemas,
environments, model calls, and execution. The only package allowed to import both is
`alphaapollo.applications.optimization`, a replaceable composition layer.

```text
alphahebe/
  artifacts/       provider-neutral artifact identity, lineage, and mutation records
  control/         bounded proposal, materialization, comparison, and promotion policy
  evidence/        immutable search feedback and execution evidence crossing control boundaries
  methods/         concrete search methods, capabilities, registry, and upstream bridges
  prompt_search/   shared compute, sampling, scoring, run identity, and recipe runner for one prompt

alphaapollo/
  learning/        model-weight learning only
  workflows/       executable Workflow schemas and validation
  applications/
    optimization/
      adapters/
        prompt.py   prompt projection plus Workflow-backed prompt sampling
        workflow/   Workflow codec, mutation policy, materialization, and evidence collection
      config.py     application bindings for public search and protected promotion
      main.py       composition root
```

No module under `alphahebe` imports AlphaApollo. AlphaApollo core does not import
AlphaHebe. Another agent system can integrate by implementing AlphaHebe's artifact
adapter and evidence-collector protocols without adopting AlphaApollo types.

## Vocabulary

`evidence` replaces the old `evaluation` package name. The records here describe what
an external run observed; they neither own an evaluator nor define a benchmark.
`assessment` would imply that AlphaHebe itself judges candidates, while `scoring`
would exclude status, cost, provenance, and trajectory references. Legitimate
provider concepts such as an `evaluator_id` keep their precise names.

`control` replaces the old `optimization` package because it owns the fixed candidate
lifecycle rather than an optimization algorithm. `methods` replaces `optimizers` so
`control` and concrete algorithms cannot be mistaken for parallel implementations of
the same responsibility.

The old `text_opt` bucket is split by responsibility. GEPA, TextGrad, SkillOpt,
OptimizeAnything, and AFlow live under `methods`. Only facilities shared by methods
that search a single prompt live under `prompt_search`. Workflow and future tool
search can reuse `artifacts`, `control`, `evidence`, and `methods` without depending on
a prompt-specific runtime.

## Authority boundary

Search methods see only `SearchTrialFeedback`: candidate identity, artifact digest,
score, bounded cost, and explicitly public diagnostics. Final comparison uses
`ExecutionEvidence` supplied by a separately injected `EvidenceCollector`. A method's
best candidate is a proposal, never a promotion decision.

The AlphaApollo application currently supports `prompt` and `workflow` artifacts.
AlphaApollo has tool specifications and grants, but no independent versioned tool
artifact with materialization semantics; a placeholder tool adapter would therefore
claim an unsupported lifecycle and is intentionally absent.

## Method placement

- GEPA, TextGrad, and SkillOpt use `prompt_search` contracts but remain concrete
  methods under `alphahebe.methods`.
- OptimizeAnything is a method-level, artifact-to-text frontend. It records both the
  frontend and selected engine and does not own a second candidate lifecycle.
- AFlow's provider-neutral source loading and search mechanics live under
  `alphahebe.methods.aflow`; AlphaApollo-specific Workflow conversion and execution
  remain in the application adapter.
- Optional dependencies are method-specific and loaded lazily after capability
  matching.

## Migration map

This PR is not yet released, so ambiguous AlphaHebe paths are removed rather than
kept as compatibility aliases:

| Old path | Canonical path |
| --- | --- |
| `alphahebe.evaluation` | `alphahebe.evidence` |
| `alphahebe.optimization` | `alphahebe.control` |
| `alphahebe.optimizers` | `alphahebe.methods` |
| `alphahebe.text_opt` | `alphahebe.prompt_search` for shared prompt runtime; `alphahebe.methods` for algorithms |
| `alphahebe.orchestration.budget` | `alphahebe.prompt_search.compute` |
| `alphahebe.orchestration.run_identity` | `alphahebe.prompt_search.run_identity` |
| `alphahebe.ports.sampling` | `alphahebe.prompt_search.sampling` |
| `alphaapollo.learning.text_opt.optimizers.*` | `alphahebe.methods.*` |
| `alphaapollo.learning.text_opt.*` runtime contracts | `alphahebe.prompt_search.*` |
| `CandidateProposal` | `PromptCandidateProposal` |
| `OptimizationResult` | `PromptOptimizationResult` |
| `PromptPatch.operator` | `PromptPatch.method_id` |
| `AlphaHebeConfig.run_config` | `AlphaHebeConfig.search.run_config` |

Persisted method runs use `alphahebe_run_manifest.json`. State produced under an old
identity fails closed and must be explicitly migrated or restarted. New audit records
identify their schemas as `alphahebe.prompt-control.v3` or
`alphahebe.workflow-control.v2`; records using the temporary reasoning-module
identifiers from earlier PR revisions are not silently treated as the new schema.
