# Copyright 2026 TMLR Group
# Apache License 2.0
"""SearchR1ToolGroup: ToolGroup wrapper for the single <search> retrieval tool.

Mirrors the Search-R1 protocol: a single natural-language search endpoint that
POSTs to an external retrieval service (E5 + FAISS over Wikipedia 2018).

Reuses the already-present ``search_r1_like_utils.perform_single_search_batch``
helper, so any retrieval server that speaks the Search-R1 wire protocol
(``POST /retrieve {"queries":[...], "topk":N, "return_scores":true}``)
works out of the box -- including the local ``retrieval_server.py`` provided
with this repository.

Usage::

    from alphaapollo.core.tools.search_r1 import SearchR1ToolGroup

    group = SearchR1ToolGroup(tool_config={
        "retrieval_service_url": "http://localhost:8000/retrieve",
        "topk": 3,
        "timeout": 30,
    })
    result = group.execute_tool("search", {"query": "Who wrote Hamlet?"})
    # -> {"text_result": "Doc 1 (Title: Hamlet)\\n...", "score": 1}
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from alphaapollo.core.tools.core import tool, ToolGroup

LOG = logging.getLogger(__name__)


def _format_passages(api_result_text: str) -> str:
    """Unwrap the ``{"result": "..."}`` envelope produced by
    ``perform_single_search_batch`` into plain passage text."""
    try:
        obj = json.loads(api_result_text)
        return str(obj.get("result", api_result_text))
    except (ValueError, TypeError):
        return api_result_text


class SearchR1ToolGroup(ToolGroup):
    """ToolGroup exposing the single ``<search>`` retrieval tool.

    Args:
        tool_config: Dict (or OmegaConf DictConfig) with:
            retrieval_service_url (str, required): The URL of the retrieval service
                (e.g. ``"http://localhost:8000/retrieve"``).
            topk (int, default 3): Number of passages to return per query.
            timeout (int, default 30): HTTP timeout in seconds.
        log_requests (bool, default True): Log tool invocations.

    IMPORTANT: ``super().__init__(name="SearchR1ToolGroup")`` MUST be the LAST
    statement in __init__ -- ToolGroup.__init__ triggers _register_tools()
    immediately, which walks ``dir(self)`` and binds every @tool descriptor.
    All ``self.*`` attributes must be assigned before that call.
    """

    def __init__(self, tool_config=None, log_requests: bool = True) -> None:
        cfg = self._to_dict(tool_config)

        self.log_requests = log_requests
        self._retrieval_service_url: Optional[str] = cfg.get("retrieval_service_url") or None
        self._topk: int = int(cfg.get("topk", 3))
        self._timeout: int = int(cfg.get("timeout", 30))

        if not self._retrieval_service_url:
            LOG.warning(
                "SearchR1ToolGroup initialised without a retrieval_service_url; "
                "search() will return an error string instead of retrieving documents."
            )

        # MUST be last -- ToolGroup.__init__ calls _register_tools() eagerly.
        super().__init__(name="SearchR1ToolGroup")

    # --------------------------------------------------------------
    # Helpers
    # --------------------------------------------------------------
    def _to_dict(self, cfg) -> dict:
        """Convert OmegaConf or dict config to plain dict."""
        if cfg is None:
            return {}
        try:
            from omegaconf import OmegaConf
            if OmegaConf.is_config(cfg):
                return OmegaConf.to_container(cfg, resolve=True)
        except ImportError:
            pass
        return dict(cfg) if cfg else {}

    # --------------------------------------------------------------
    # Tool entry point
    # --------------------------------------------------------------
    @tool
    def search(self, query: str) -> Dict[str, Any]:
        """Search Wikipedia passages for the given natural-language query.

        Returns up to ``topk`` passages as formatted text. Tag: ``<search>``.
        """
        if not query or not query.strip():
            return {"text_result": "search: No query provided.", "score": 0}

        if not self._retrieval_service_url:
            return {
                "text_result": "search: retrieval_service_url is not configured.",
                "score": 0,
            }

        # Import lazily so this module remains importable without verl in tests
        from verl.tools.utils.search_r1_like_utils import perform_single_search_batch

        try:
            result_text, metadata = perform_single_search_batch(
                retrieval_service_url=self._retrieval_service_url,
                query_list=[query],
                topk=self._topk,
                concurrent_semaphore=None,
                timeout=self._timeout,
            )
        except Exception as exc:  # pragma: no cover - network defensive path
            LOG.error(f"search tool HTTP error: {exc}")
            return {"text_result": f"search error: {exc}", "score": 0}

        status = metadata.get("status", "unknown") if isinstance(metadata, dict) else "unknown"
        text = _format_passages(result_text)

        if self.log_requests:
            LOG.info(
                f"search: '{query[:60]}' -> status={status}, "
                f"total_results={metadata.get('total_results', 0) if isinstance(metadata, dict) else 0}"
            )

        if status == "success":
            return {"text_result": text, "score": 1}
        # Surface the diagnostic text to the model (useful for debugging rollouts)
        return {"text_result": text, "score": 0}
