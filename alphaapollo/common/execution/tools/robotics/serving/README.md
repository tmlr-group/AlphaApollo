# Robotics perception serving

`sam3.py` owns the Transformers-backed SAM3 MCP service. Its clients are the
`segment` and `detect_objects` tools in `robotics/perception.py`, connected
through `robotics/mcp.py`. It returns image-space detections and mask samples;
the tool layer owns depth grounding through the Episode. It does not generate
robot actions or depend on Workflow.

## Install and start

Select the approved Core and Core CLI wheels from the
[installation guide](../../../../../../INSTALL.md) and verify their SHA256
values before installing this profile. The service operation remains in Apollo;
its command parser is supplied by the independent Core CLI distribution.

```bash
python -m pip install --force-reinstall --no-deps "$CORE_WHEEL" "$CLI_WHEEL"
python -m pip install 'alphaapollo[robotics-services]'
alphaapollo-sam3 \
  --host 127.0.0.1 --port 8003 \
  --model-path /path/to/facebook/sam3 \
  --artifact-root /path/to/run/artifacts \
  --device cuda
```

For a source checkout, install with `python -m pip install -e '.[robotics-services]'`.
The module command `python -m alphaapollo.common.execution.tools.robotics.serving.sam3`
accepts the same flags. The original
`python examples/robotics/services/sam3_hf_server.py` command delegates to this
implementation, and its public `build_server` and `main` imports remain available.
The command defaults remain loopback host, port 8003 and CPU device; model path
and artifact root are required. Help and ordinary tool imports do not load
Torch, Transformers or the MCP SDK. Model weights are not bundled.

The operator starts and stops the service. Workflow only owns its MCP client;
there is no managed SAM3 deployment or automatic service startup. Set the
perception endpoint to this server's `/mcp` URL. The evaluator and service must
share the same artifact directory: `--artifact-root` must resolve to
`environment.options.artifact_root`, with read and write access for the service.
The current arrangement runs on the same host with a shared filesystem; the
protocol carries image references, not image bytes. Prefer absolute paths.

## Preserved contract

- Both MCP tools inspect a selected public camera (`fixed_camera` by default),
  using its image handle and declared orientation. Input images and returned
  pixel coordinates match the planner-visible frame.
- Text queries are supported; `segment` rejects point prompts. Detection labels
  echo the query, and do not independently establish an object category or task
  completion.
- At most ten instances and 64 mask-interior samples per instance are returned.
  Numbered overlays are written beside the source images without changing them.
  Mask samples are internal grounding inputs, removed from Agent text by the
  tool layer; three-dimensional estimates require Episode depth support.
- Provider identity remains `sam3-hf`; MCP tool names, arguments, result fields,
  defaults and existing perception configuration stay unchanged.
- Artifact identifiers are validated SHA-256 digests. The service has no caller
  authentication; retain the loopback binding.

`examples/robotics/services/sam3_server.py` remains a protocol-only fixture. It
does not load SAM3 or read frames and always returns an empty result. It is not
the fallback implementation for a missing model dependency.

Offline service contracts live under
`tests/common/execution/tools/robotics/serving/`; fixture and compatibility
command tests stay under `tests/examples/robotics/`. Model quality and actual
GPU inference require a separate real-model run.
