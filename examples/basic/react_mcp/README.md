# ReAct agent with MCP tools

`run.py` is a minimal ReAct loop that discovers tools from a stdio MCP server
and calls an OpenAI-compatible model. Install the `mcp` extra
(`pip install -e ".[api,mcp]"`) and run from the repository root.

```bash
export ALPHAAPOLLO_BASE_URL=http://127.0.0.1:8000/v1   # your endpoint
export ALPHAAPOLLO_MODEL=your-model-id
export OPENAI_API_KEY=...                              # if the endpoint needs one
python -m examples.basic.react_mcp.run \
  --config examples/basic/react_mcp/config.yaml \
  --question 'Calculate (2 + 3) * 9.' --output-dir runs/react-mcp-001
```

- `config.yaml` starts the calculator server (`server.py`, tools `add` and `multiply`).
- `web.yaml` starts the web search/visit server (`web_server.py`); see
  [deep search](../deep_search/README.md) for its provider keys and
  `requirements-web.txt` for optional PDF support.

Use a new `--output-dir` for each run.
