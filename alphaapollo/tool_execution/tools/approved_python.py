"""Read-only workspace tools plus exact-program, one-time Python approval."""

import hashlib
import time
import uuid
from dataclasses import asdict

from alphaapollo.tool_execution.sandbox import approved_python as sandbox
from alphaapollo.tool_execution.tools.base import ToolResponse, ToolSpec
from alphaapollo.tool_execution.tools.readonly import READ_ONLY_SPECS, ReadOnlyWorkspaceExecutor
from alphaapollo.tool_execution.tools.registry import ToolCatalog

PYTHON_SPEC = ToolSpec(
    tool_id="run_python",
    description="Execute Python source after the user approves this exact program. "
    "Use this tool when asked to run Python code. A fresh networkless Docker container "
    "has Python standard library, no host files, and a disposable /workspace. "
    "Print the result. Report only observed stdout, stderr and exit status; "
    "a proposed program has not run. No packages can be installed during execution.",
    source="AlphaApollo approved container execution",
    parameters={
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
        "additionalProperties": False,
    },
)
PYTHON_SPECS = (*READ_ONLY_SPECS, PYTHON_SPEC)
PYTHON_TOOL_IDS = tuple(spec.tool_id for spec in PYTHON_SPECS)


class ApprovedPythonExecutor(ReadOnlyWorkspaceExecutor):
    def __init__(self, root, files, image, control=None):
        sandbox.validate_image(image)
        super().__init__(root, files, control)
        self.image = image
        self.catalog = ToolCatalog(PYTHON_SPECS)
        self.grants = {}

    def _proposal(self, request, context):
        code = request.arguments["code"]
        if not code.strip() or "\x00" in code or len(code.encode()) > 8192:
            raise ValueError(
                "Python source must contain 1–8192 UTF-8 bytes without NUL characters."
            )
        command, env = sandbox.runtime(self.image, control=self.control)
        return {
            "context": asdict(context),
            "call_id": request.call_id,
            "tool": request.tool_id,
            "arguments": dict(request.arguments),
            "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "image_id": self.image,
            "scope": dict(sandbox.LIMITS),
            "timeout_s": min(context.effective_timeout_s(10), 10),
            "execution": "Disposable Docker container; no host files or network access",
            "command": ["python", "-I", "-B", "-u", "-c", "approved source"],
            "engine": command,
        }, env

    def preflight(self, request, context):
        error = super().preflight(request, context)
        if error is not None or request.tool_id != "run_python":
            return error
        if self.control is None or not callable(getattr(self.control, "propose", None)):
            return self._error(
                request, "approval_required", "This exact program needs user approval."
            )
        try:
            proposal, env = self._proposal(request, context)
            prior = self.grants.get(request.call_id)
            if prior:
                if prior[0] != proposal:
                    raise ValueError("Code, runtime or limits changed; prior approval is stale.")
                return None
            self._session = context
            identity = self.control.propose(proposal)
            if identity is None:
                self._seen.add(request.call_id)
                return self._error(
                    request, "permission_denied", "Python execution denied; nothing ran."
                )
            self.grants[request.call_id] = (proposal, identity, env)
            if self._proposal(request, context)[0] != proposal:
                raise ValueError("Python execution identity changed during approval.")
            return None
        except (ValueError, OSError, TimeoutError) as exc:
            grant = self.grants.pop(request.call_id, None)
            if grant:
                self.control.receipt(grant[1], "stale", reason=str(exc))
            return self._error(request, "python_unavailable", str(exc))

    def execute(self, request, context):
        if request.tool_id != "run_python":
            return super().execute(request, context)
        error = self.preflight(request, context)
        if error is not None:
            return ToolResponse(request.call_id, request.tool_id, stderr=error.message, exit_code=1)
        proposal, identity, env = self.grants.pop(request.call_id)
        self.control.check()
        self._seen.add(request.call_id)
        container = "apollo-python-" + uuid.uuid4().hex
        self.control.receipt(identity, "started", container=container)
        settled = False
        try:
            timeout = min(proposal["timeout_s"], self.control.deadline - time.monotonic())
            if timeout <= 0:
                raise ValueError("Task deadline expired before Python dispatch.")
            result = sandbox.execute(
                request.arguments["code"],
                self.image,
                proposal["engine"],
                env,
                self.control,
                timeout,
                container,
            )
            self.control.receipt(
                identity, "completed" if result["exit_code"] == 0 else "failed", **result
            )
            settled = True
            self.control.check()
            return ToolResponse(
                request.call_id,
                request.tool_id,
                stdout=result["stdout"],
                stderr=result["stderr"],
                exit_code=result["exit_code"],
            )
        finally:
            if not settled:
                self.control.receipt(
                    identity,
                    "uncertain",
                    container=container,
                    reason="No settled Python receipt; do not automatically retry.",
                )
