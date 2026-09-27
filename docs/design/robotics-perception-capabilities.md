# Robotics perception binding capabilities

The provider binding declares which prompts and public cameras `segment` and
`detect_objects` can use. Common owns the immutable `PerceptionCapabilities`
value, tool schemas, and request checks in
`alphaapollo/common/execution/tools/robotics/perception.py`. Workflow composition
resolves configuration into that value; the Agent runner does not infer service
capabilities from a provider name, model label, or the bundled SAM3 implementation.

## Configuration

Evaluation uses `driver.options.perception`; ordinary Workflow uses
`environment.options.providers.perception`. Both accept the same provider block:

```yaml
type: mcp
options:
  endpoint: http://127.0.0.1:8003/mcp
  provider: sam3-hf
  model: facebook/sam3
  capabilities:
    point_prompts: false
    cameras: null
    default_camera: fixed_camera
    metric_depth: true
    camera_calibration: true
```

The optional `capabilities` mapping has five fields:

| Field | Meaning |
| --- | --- |
| `point_prompts` | Whether `segment` accepts its optional normalized point. Text queries remain supported. |
| `cameras` | `null` permits selection among the existing public camera names. A non-empty list restricts the binding to those names. |
| `default_camera` | Camera selected when an invocation omits `camera`; defaults to `fixed_camera` and must belong to a finite `cameras` list. |
| `metric_depth` | Whether 2D segmentation may use live metric depth. When false, 2D results remain available and 3D fields carry an authorization error. |
| `camera_calibration` | Whether metric grounding may use public camera calibration. This never authorizes simulator object truth. |

For a service restricted to one wrist view, set `cameras: [wrist_camera]` and
`default_camera: wrist_camera`. Camera names refer to the public observation;
declaring a name does not create a view. Existing image orientation, response
frame acknowledgment, and depth-grounding validation still apply.

The bundled `sam3_hf_server.py` accepts text queries and camera selection, but
rejects point prompts. A different service that supports points may declare
`point_prompts: true`; no Agent runner changes are needed. The declaration is
an operator assertion, not remote capability discovery or proof of model identity.

## Compatibility and identity

Omitting `capabilities` preserves the existing entry-point defaults:

| Entry point | Point prompts | Cameras / default |
| --- | --- | --- |
| Ordinary Workflow and direct Common tool binding | Enabled | Existing public cameras / `fixed_camera` |
| Single-Agent and multi-stage Robotics evaluation | Disabled | Existing public cameras / `fixed_camera` |

An explicit partial mapping inherits the remaining defaults from its entry
point. Declare all five fields when sharing a provider block between routes
and identical behavior is required.

Evaluation identity includes the resolved `declared_capabilities` only when a
capabilities mapping was supplied. This distinguishes capability changes while
preserving the sparse identity and fingerprints of older configurations.
MCP `identity_verified` remains false; fixture identity verification does not
turn a declared capability into a verified remote-service claim. Ordinary
Workflow retains the declaration in its normal configuration record.

Each tool response identifies the source observation step and timestamp (when
the backend supplied one), selected public camera and image artifact, stored
orientation, locally declared stored-to-planner transform, provider-reported
input transform and pixel frame, and reported input frame size, plus the bound
provider/model and declared capabilities. An absent provider transform remains
unknown rather than being inferred from its declaration. A caller detects a stale result by
comparing `source.observation.episode_steps_used` with the latest episode state;
an action never silently relabels an earlier result as current.

## Enforcement and ownership

The native Runtime's tool definitions, Environment catalog, and Workflow stage
views use the same schema transformation. A text-only binding omits `point`;
a finite camera declaration narrows the `camera` enum. The bound
`PerceptionTools` also checks the declaration before observing the Episode or
invoking a provider, so direct executor callers cannot bypass it.

Programmatic consumers can pass `perception_capabilities` to
`build_robotics_tool_executors` or `RuntimeAgentEpisodeRunner`, or `capabilities`
to `PerceptionTools`. `perception_tool_spec` applies the same declaration to a
published ToolSpec. The `PerceptionProvider` protocol remains `inspect(request)`;
existing providers do not need a new attribute or discovery method.

This change does not start or stop model services, change model inputs, or
transfer provider ownership. Ordinary Workflow still owns its providers;
evaluation tools borrow the run-owned provider across Episodes.
