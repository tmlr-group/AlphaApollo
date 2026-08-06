# Coding-agent tools

Apollo exposes the seven Pi-derived public tools `read`, `bash`, `edit`, `write`,
`grep`, `find`, and `ls`, plus the internal v2 `<python_code>` compatibility
adapter.

All adapters enter through `ToolGateway -> ExecutionRuntime`, execute in the
rootless-Podman `/workspace`, and return canonical `ToolCallRecord` evidence.
The six filesystem/search adapters share an in-container standard-library worker
that provides:

- resolved-path and symlink confinement beneath `/workspace`;
- atomic parent-creating writes and all-or-nothing multi-hunk edits;
- `.gitignore`-aware deterministic `grep`/`find` traversal;
- Pi-style bounded read/search/list output and artifact-compatible execution;
- stable attempted-call error metadata in `record.sandbox["tool_error"]`.

Model-facing schemas and ingress stay in `specs.py` and `ingress.py`; tool
selection and higher-level reasoning policy remain outside Common Execution.
