# Tool execution module map

Apollo tool grants, runtime sessions, isolated workspaces, and environment bindings over Core execution mechanisms.

| Owner | Responsibility |
| --- | --- |
| [session.py](session.py) | Stable facade over [_session/](_session/) for `ExecutionRuntime`, `ToolGateway`, and episode sessions. |
| [workspace.py](workspace.py) | Stable facade over [_workspace/](_workspace/) for workspace leases, exports, and verifier staging. |
| [control.py](control.py) | Cooperative dispatch cancellation and control hooks, separate from progress callbacks. |
| [environments/](environments/) | Environment registry, [default/](environments/default/) tool-capable environment, and [appworld.py](environments/appworld.py) sidecar adapter. |
| [sandbox/](sandbox/) | Named Apollo sandbox policies, backend [manager.py](sandbox/manager.py), and [approved_python.py](sandbox/approved_python.py). |
| [tools/](tools/) | Tool contracts, [registry.py](tools/registry.py), [gateway.py](tools/gateway.py), [mcp.py](tools/mcp.py), [builtins/](tools/builtins/), and [web/](tools/web/). |
| [tools/episode_workspace.py](tools/episode_workspace.py) | Stable facade over [tools/_episode_workspace/](tools/_episode_workspace/) (`guides`, `policy`, `mounts`, `shell_tools`, `executor`) for rootless Podman episode workspaces. |
| [tools/readonly.py](tools/readonly.py), [tools/bounded_workspace.py](tools/bounded_workspace.py) | Bounded read-only snapshots, [readonly_podman.py](tools/readonly_podman.py), [approved_python.py](tools/approved_python.py), and [scoped.py](tools/scoped.py) tools. |

Generic sandbox backends, tool contracts, and neutral transport live in Core; domain-specific scientific and robot tools live under [domains/](../domains/README.md).
See [implementation ownership](../../docs/architecture/layout.md) and [episode workspace](../../docs/domains/robotics/episode-workspace.md).
