# Common Execution

Implemented by Group 0: the policy-free, content-addressed `ArtifactStore` used
by trajectory, tool, verifier, and solution records.

Still owner-gated: tools, sandbox, and workspace. Their groups add code through
the RFC migration flow; ArtifactStore does not decide workspace visibility,
tool policy, or retention policy.
