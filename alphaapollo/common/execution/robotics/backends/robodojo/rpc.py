"""Pinned RoboDojo RPC wire contract, shared by the host adapter and worker."""

import hashlib
import types
from pathlib import Path

from .contracts import GPT_AS_POLICY_REVISION

_PROTOCOL_SHA256 = "815c2ee8b6a5086825b057ddeff3261c37411eabd6a2a5541e297307cf3c4942"


def connect_robodojo(
    *,
    source_checkout: str,
    host: str,
    port: int,
    timeout_s: float,
    connect_timeout_s: float | None = None,
):
    """Reuse the exact upstream wire codec without adding its tree to sys.path.

    The digest verifies the local codec only, not the remote simulator install.
    Source checkout is a trusted operator configuration, never a model input.
    """
    path = Path(source_checkout) / "hybrid_rollout/robodojo/robodojo_server/protocol.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != _PROTOCOL_SHA256:
        raise ValueError(f"RoboDojo RPC codec must match GPT-as-Policy {GPT_AS_POLICY_REVISION}")
    module = types.ModuleType("_apollo_robodojo_wire")
    exec(compile(source, str(path), "exec"), module.__dict__)
    client = module.RPCClient(
        host, port, timeout=timeout_s if connect_timeout_s is None else connect_timeout_s
    )
    try:
        # The native constructor keeps its connect timeout on the socket.
        # A nearly exhausted startup budget must not shorten later RPCs.
        client.sock.settimeout(timeout_s)
    except BaseException:
        client.close()
        raise
    return client
