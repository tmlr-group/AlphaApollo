# Safety

English | [中文](SAFETY_zh.md)

## Experimental status

AlphaApollo is experimental research and developer-preview software. It has not
undergone a formal security audit and must not be treated as secure or
production-ready.

The system can execute model-generated code and shell commands, invoke external
agents (such as Pi Coding Agent and Codex), run domain tools and skills, load
third-party packages or model weights, and access the network, processes,
accelerators, credentials, and files made available to it. Incorrect model
output, software defects, misconfiguration, malicious input, or untrusted tools
and dependencies may damage the host machine, modify or delete files, disclose
data or credentials, or cause other unintended effects.

## Sandbox limitations

Sandboxing (such as Docker or rootless Podman), tool grants, approval prompts,
and permission controls can reduce risk, but they do not guarantee complete
isolation or prevent damage. Even correctly enforced restrictions cannot protect
resources that AlphaApollo is explicitly permitted to access.

Do not rely on AlphaApollo as the sole security control for untrusted workloads.

## Domain-specific cautions

- **Biology:** Computational biology workflows (including perturbation modeling,
  virtual-cell simulation, and biological database queries) are intended solely
  for academic and computational research. Outputs are not medical, clinical,
  diagnostic, or wet-lab safety advice.
- **Robotics:** Simulation benchmarks (such as RoboDojo), perception modules,
  reusable skills, and VLA policies do not guarantee safe execution on physical
  robots. Before running any generated code or policy on real hardware, enforce
  independent hardware emergency stops, workspace barriers, kinematic and force
  limits, and direct human supervision.

## Responsible use

- Run AlphaApollo with the least privileges and resource access required.
- Prefer a disposable virtual machine, container, or dedicated environment.
- Keep backups of any files or data that the system can access.
- Do not expose sensitive credentials, tokens, or private data unless you accept
  the associated risk.
- Review configurations, tools, skills, third-party dependencies, and proposed
  commands before allowing them to run.

To report a security vulnerability privately, follow [SECURITY.md](SECURITY.md).

## No warranty or liability

Use AlphaApollo at your own risk. The software is provided "AS IS", without
warranty of any kind, under the [Apache 2.0 License](LICENSE). To the maximum
extent permitted by applicable law, the authors and copyright holders are not
responsible for damage to computers or physical equipment, loss or disclosure of
data or credentials, loss of files, or any other harm arising from use of the
project.
