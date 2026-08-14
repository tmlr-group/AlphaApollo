"""The Apollo-Bio tool layer (v2).

Scaffold only -- every module here is a signature and a contract, no body. v1
deliberately has no tool layer: the loop calls the Virtual Cell directly through
``vc.py`` (plan.md 4.2). These exist so the shape of v2 is visible and reviewable
before anything is built into it.

The seven tools are dispatched by ``run_tool.py`` through the existing
``ToolBridge``; they are never imported by the loop directly.
"""
