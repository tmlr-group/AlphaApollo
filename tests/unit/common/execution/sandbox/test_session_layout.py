"""Compatibility tests for the split execution session implementation."""

from alphaapollo.tool_execution._session.gateway import ToolGateway as SplitGateway
from alphaapollo.tool_execution._session.legacy import SandboxSession as SplitSandboxSession
from alphaapollo.tool_execution._session.runtime import ExecutionRuntime as SplitRuntime
from alphaapollo.tool_execution.session import ExecutionRuntime, SandboxSession, ToolGateway


def test_session_facade_reexports_split_implementations() -> None:
    assert ExecutionRuntime is SplitRuntime
    assert ToolGateway is SplitGateway
    assert SandboxSession is SplitSandboxSession
