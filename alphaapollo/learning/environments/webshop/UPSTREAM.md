# WebShop upstream snapshot

The simulator in `webshop/` was copied from:

- Repository: <https://github.com/langfengQ/verl-agent>
- Commit: `20bd331bdbc9026a5668e11362178e10ab7400c8`
- Source path: `agent_system/environments/env_package/webshop/webshop`
- Snapshot date: 2026-07-17

The upstream files in that directory were copied byte-for-byte except for the
platform-specific `web_agent_site/envs/chromedriver` binary. AlphaApollo's text
environment does not use that browser driver; users of the Selenium web-site
environment should install a ChromeDriver compatible with their local browser.
The original Ray wrapper at
`agent_system/environments/env_package/webshop/envs.py` is adapted in the
adjacent `local_envs.py` to match AlphaApollo's batched environment API.

The vendored WebShop simulator retains its MIT license in `webshop/LICENSE.md`.
The `verl-agent` adapter and AlphaApollo integration are Apache-2.0 licensed.
Downloaded datasets and generated Lucene indexes remain excluded by the
vendored `.gitignore`; run `webshop/setup.sh` to create them locally.
