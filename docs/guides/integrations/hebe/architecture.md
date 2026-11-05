# AlphaHebe artifact-search architecture

AlphaHebe and AlphaApollo are independent modules. AlphaHebe owns the
provider-neutral candidate lifecycle; AlphaApollo owns executable Workflow schemas,
environments, model calls, and execution. The only package allowed to import both is
`alphaapollo.integrations.hebe`, a replaceable composition layer.

```text
alphahebe/
  artifacts/
    version.py      artifact identity, lineage, and mutation records shared by kinds
    prompt/
      model.py       prompt-slot identity
      proposal.py    prompt patch and candidate proposal
      materialize.py provider-owned prompt materialization port
    workflow/
      proposal.py    provider-neutral Workflow candidate proposal
      materialize.py provider-owned Workflow validation and materialization port
    tool/             reserved owner; no Python API until a versioned tool lifecycle exists
  control/         bounded proposal, materialization, comparison, and promotion policy
  evidence/        immutable search feedback and execution evidence crossing control boundaries
  text_opt_methods/ concrete search methods, capabilities, registry, and upstream bridges
  model_opt/       model-weight optimization
  search/
    compute.py      artifact-neutral compute budgets and accounting
    trials.py       artifact-neutral bounded trial contract
    prompt/         prompt-specific metering, sampling, scoring, identity, and recipe runner
    workflow/       reserved owner for future shared Workflow-search runtime
    tool/           reserved owner for future shared tool-search runtime

alphaapollo/
  workflows/       executable Workflow schemas and validation
  integrations/
    hebe/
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
lifecycle rather than an optimization algorithm. `text_opt_methods` replaces the removed `methods` and `optimizers` names so
`control` and concrete algorithms cannot be mistaken for parallel implementations of
the same responsibility.

The old `text_opt` bucket is split by responsibility. GEPA, TextGrad, SkillOpt,
OptimizeAnything, and AFlow live under `text_opt_methods`. Artifact-neutral budgets and trial
contracts live under `search`; facilities whose signatures or persisted identity refer
to prompts live under `search.prompt`. Workflow and future tool search can reuse
`artifacts`, `search`, `control`, `evidence`, and compatible `text_opt_methods` without depending
on a prompt-specific runtime.

Artifact kinds group records by the question they answer: `model.py` defines what
identifies a target, `proposal.py` defines what a method wants to change, and
`materialize.py` defines how a provider validates and commits that proposal. Workflow
has no AlphaHebe-owned model because its executable representation remains provider-owned;
an empty model module would imply authority AlphaHebe does not have. Tool artifacts remain
represented only by a documented namespace until the repository defines an independently
versioned tool artifact and its materialization semantics.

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

- GEPA, TextGrad, and SkillOpt use artifact-neutral budgets from `search` and
  prompt-specific runtime contracts from `search.prompt`, while remaining concrete
  methods under `alphahebe.text_opt_methods`.
- AFlow remains under `text_opt_methods.aflow`: it is a Workflow search method that consumes
  `search.trials` and provider-owned materialization. `search.workflow` is reserved for
  shared Workflow-specific runtime behavior, not for concrete algorithms.
- OptimizeAnything lives under `text_opt_methods.frontends` as an artifact-to-text frontend. It
  records both the frontend and selected engine and does not own a second candidate
  lifecycle.
- AFlow's provider-neutral source loading and search mechanics live under
  `alphahebe.text_opt_methods.aflow`; AlphaApollo-specific Workflow conversion and execution
  remain in the application adapter.
- Concrete prompt-method dependencies are loaded lazily after capability matching.
  OptimizeAnything is selected through its explicit frontend request rather than the
  incompatible `optimize_text(...)` method registry contract.

## Migration map

The table below records earlier search API moves. The current 0.2 release also
removes `methods`, `improver`, `pipeline`, and legacy backend integration trees;
use the Hebe migration map supplied with the approved release. These old names
are not supported forwarding entry points:

| Old path | Canonical path |
| --- | --- |
| `alphahebe.evaluation` | `alphahebe.evidence` |
| `alphahebe.optimization` | `alphahebe.control` |
| `alphahebe.optimizers` | `alphahebe.text_opt_methods` |
| `alphahebe.text_opt` | `alphahebe.search.prompt` for prompt runtime; `alphahebe.text_opt_methods` for algorithms |
| `alphahebe.prompt_search.*` | `alphahebe.search.prompt.*` |
| `alphahebe.orchestration.budget` | `alphahebe.search.compute` |
| `alphahebe.prompt_search.compute` | `alphahebe.search.compute`; prompt metering wrappers move to `alphahebe.search.prompt.metering` |
| `alphahebe.artifacts.contracts` | `alphahebe.artifacts.version` |
| prompt artifact records in `alphahebe.control.contracts` | `alphahebe.artifacts.prompt` |
| Workflow artifact records in `alphahebe.control.contracts` | `alphahebe.artifacts.workflow` |
| bounded trial records in `alphahebe.control.contracts` | `alphahebe.search.trials` |
| `alphahebe.orchestration.run_identity` | `alphahebe.search.prompt.run_identity` |
| `alphahebe.ports.sampling` | `alphahebe.search.prompt.sampling` |
| `alphahebe.text_opt_methods.*` | `alphahebe.text_opt_methods.*` |
| `alphahebe.search.prompt.*` runtime contracts | `alphahebe.search.prompt.*` |
| `CandidateProposal` | `PromptCandidateProposal` |
| `OptimizationResult` | `PromptOptimizationResult` |
| `PromptPatch.operator` | `PromptPatch.method_id` |
| `AlphaHebeConfig.run_config` | `AlphaHebeConfig.search.run_config` |

Persisted method runs use `alphahebe_run_manifest.json`. State produced under an old
identity fails closed and must be explicitly migrated or restarted. New audit records
identify their schemas as `alphahebe.prompt-control.v3` or
`alphahebe.workflow-control.v2`; records using the temporary reasoning-module
identifiers from earlier PR revisions are not silently treated as the new schema.
