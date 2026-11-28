# Installation

See the [installation guide](docs/INSTALL.md) for installing AlphaApollo and
its sibling packages (AlphaCore, AlphaDiana, AlphaHebe) from GitHub source, the
available profiles, local inference, the Workbench, and development setups.
Then run the [Quickstart](docs/guides/quickstart.md).

The offline Quickstart uses the profile below: the `alphacore` and
`alphacore-cli` distributions plus AlphaApollo with the `cli` extra. Automated
Quickstart checks read this block.

<!-- quickstart-check: apollo-profile -->
```bash
alpha_packages=alphacore,alphacore-cli,alphaapollo
alpha_requirements=('alphaapollo[cli]')
```
