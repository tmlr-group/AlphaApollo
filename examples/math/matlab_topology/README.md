# MATLAB topology Workflow

Each Agent invocation edits `strategy.json` and directly calls the generic
`matlab_execute(code, timeout?)` tool. Task-local MATLAB functions read the
retained incumbent and write a complete 240 by 80 candidate density. After the
Agent finishes, the custom Verifier validates the candidate, uses trusted
task-local MATLAB code only to recompute its three-load metrics, and retains only
a strict weighted-compliance improvement through the existing Math Workflow.

A live run needs a licensed MATLAB installation and the matching MATLAB Engine
for Python package. MATLAB Runtime and a Wolfram account do not satisfy this
requirement. Use a lab machine or remote host where `import matlab.engine` works.
The engine process runs under that host account in the Agent workspace; it is
not inside AlphaApollo's Podman sandbox.
