# Main-branch compatibility captures

Captured by executing commit `a3be42c14780a252b15e3eb492ad4f03c52eab6c`
(the base of PR #583), rather than changing the version on current output.

`config.json` and `cell/` were produced with that revision's
`tests.workflows.test_repeated_run._mapping`, `_problem`, and
`alphaapollo.workflows.run.run_batch`. The public problem is the helper's
synthetic arithmetic task; the real workflow uses its deterministic fake
backend. The gold answer 917 deliberately differs from its response 2.
The result records schema v4, measured token usage, and canonical trajectory
bytes. No model service was contacted. Only the config's dataset/output paths
and the result's trajectory location were made relative; the config identity,
problem fingerprint, trajectory digest and canonical evidence are unchanged.

`python-external.json` and `regina-external.json` were constructed using that
revision's `tests.workflows.test_external_runtime._run_mapping`, selecting
`claude_code` with `safe_mode: false`, granting the respective Math tools, and
setting `environment.type: default` (`tool_executor: regina` for Regina).
Both were parsed and composed through `compose_resources` on main. They cover
its supported Math environment-backed external runtime configuration, not a
captured paid model session or sandbox invocation. Tests also substitute the
native runtime and the new app-server transport to check the common catalog
boundary without starting a model, Regina process, or sandbox.
