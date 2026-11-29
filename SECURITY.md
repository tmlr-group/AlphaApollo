# Security policy

## Reporting a vulnerability

Please do not report security vulnerabilities in public issues, discussions,
or pull requests.

Report them privately through GitHub's
[private vulnerability reporting](https://github.com/tmlr-group/AlphaApollo/security/advisories/new)
(**Security → Report a vulnerability** on the repository page). Include:

- the affected component, file, or configuration;
- the AlphaApollo revision and the versions of related packages (AlphaCore,
  AlphaDiana, AlphaHebe);
- steps to reproduce, and the impact you observed or expect.

The maintainers will acknowledge the report, investigate, and coordinate a fix
and disclosure with you through the advisory.

## Supported versions

Security fixes are made on the `main` branch and included in the next release.

## Scope

AlphaApollo runs model-generated code and tool calls. Vulnerabilities that let a
task escape its configured tool grants, workspace, or sandbox are in scope.
Issues in AlphaCore, AlphaDiana, or AlphaHebe should be reported to the
corresponding repository under [tmlr-group](https://github.com/tmlr-group).
