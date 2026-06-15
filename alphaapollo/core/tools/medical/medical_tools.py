# Copyright 2026 TMLR Group
# Apache License 2.0
"""MedicalToolGroup: ToolGroup wrapper for three medical retrieval tools.

Exposes med_search, drug_kb, and guideline_search as @tool-decorated methods.
Each tool is independently enable/disable via tool_config flags for ablation.

Usage::

    from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup

    group = MedicalToolGroup(tool_config={
        "enable_med_search": True,
        "enable_drug_kb": True,
        "enable_guideline_search": True,
        "med_search_index_path": "data/medical/indexes/med_search",
        "guideline_search_index_path": "data/medical/indexes/guideline_search",
        "drug_kb_path": "data/medical/sample_drugbank.json",
        # Full-scale index paths (opt-in; override defaults when set):
        # "med_search_index_path_full": "data/medical/indexes/med_search_full",
        # "guideline_search_index_path_full": "data/medical/indexes/guideline_search_full",
        # "drug_kb_index_path_full": "data/medical/indexes/drug_kb_full",
    })
    result = group.execute_tool("med_search", {"query": "myocardial infarction treatment"})
    # -> {"text_result": "1. ...", "score": 1}
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Any, Optional

from alphaapollo.core.tools.core import tool, ToolGroup

LOG = logging.getLogger(__name__)


def _load_drug_db(drug_kb_path: str):
    """Load drug KB JSON. Returns drug_db dict."""
    with open(drug_kb_path, encoding="utf-8") as f:
        drug_db: Dict[str, Dict[str, str]] = json.load(f)
    return drug_db


def _format_drug_result(drug_name: str, entry: Dict[str, str]) -> str:
    """Format a drug entry as human-readable text for the agent's context window."""
    return (
        f"Drug: {drug_name}\n"
        f"Interactions: {entry.get('interactions', 'N/A')}\n"
        f"Indications: {entry.get('indications', 'N/A')}\n"
        f"Contraindications: {entry.get('contraindications', 'N/A')}\n"
        f"Dosage: {entry.get('dosage', 'N/A')}"
    )


def _format_drug_retrieval_results(results) -> str:
    """Format drug retriever results (from full index) as text."""
    if not results:
        return "No drug information found."
    lines = []
    for i, r in enumerate(results, 1):
        drug_name = r.get("drug_name", "Unknown")
        lines.append(
            f"{i}. Drug: {drug_name}\n"
            f"   Indications: {r.get('indications', 'N/A')}\n"
            f"   Interactions: {r.get('interactions', 'N/A')}\n"
            f"   Contraindications: {r.get('contraindications', 'N/A')}\n"
            f"   Dosage: {r.get('dosage', 'N/A')}"
        )
    return "\n\n".join(lines)


def _format_retrieval_results(results, tool_name: str) -> str:
    """Format a list of retrieval result dicts as numbered text."""
    if not results:
        return f"No results found for {tool_name} query."
    lines = []
    for i, r in enumerate(results, 1):
        if "title" in r and "abstract" in r:
            lines.append(f"{i}. {r['title']}\n   {r['abstract']}")
        elif "disease" in r:
            criteria = r.get("criteria", "")
            treatment = r.get("treatment", "")
            lines.append(f"{i}. {r['disease']}\n   Criteria: {criteria}\n   Treatment: {treatment}")
        else:
            # Fallback: join all string values
            text = " ".join(str(v) for v in r.values() if isinstance(v, str))
            lines.append(f"{i}. {text}")
    return "\n\n".join(lines)


class MedicalToolGroup(ToolGroup):
    """ToolGroup exposing three medical retrieval tools for the RL environment.

    Tool tags: <med_search>, <drug_kb>, <guideline_search>

    Args:
        tool_config: Dict (or OmegaConf DictConfig) with configuration keys:
            enable_med_search (bool, default True)
            enable_drug_kb (bool, default True)
            enable_guideline_search (bool, default True)
            med_search_index_path (str, default "data/medical/indexes/med_search")
            med_search_index_path_full (str, optional): When set, overrides med_search_index_path.
            guideline_search_index_path (str, default "data/medical/indexes/guideline_search")
            guideline_search_index_path_full (str, optional): When set, overrides guideline_search_index_path.
            drug_kb_path (str, default "data/medical/sample_drugbank.json")
            drug_kb_index_path_full (str, optional): When set, uses MedicalRetriever instead of flat JSON.
        log_requests (bool, default True): Log tool invocations.

    IMPORTANT: super().__init__(name="MedicalToolGroup") MUST be the LAST statement
    in __init__. ToolGroup.__init__ calls _register_tools() immediately, which
    iterates dir(self) looking for @tool descriptors. All self.* attributes must
    be assigned before this call or tool methods will get AttributeError.
    """

    def __init__(self, tool_config=None, log_requests: bool = True) -> None:
        # Convert OmegaConf configs to plain dict (matches InformalMathToolGroup pattern)
        cfg = self._to_dict(tool_config)

        self.log_requests = log_requests

        # Enable flags (TOOL-05: per-tool ablation)
        self.enable_med_search: bool = cfg.get("enable_med_search", True)
        self.enable_drug_kb: bool = cfg.get("enable_drug_kb", True)
        self.enable_guideline_search: bool = cfg.get("enable_guideline_search", True)

        # RAG server URL — when set, all retrieval goes over HTTP instead of in-process.
        # Format: "http://host:port"  e.g. "http://localhost:8003"
        self._rag_server_url: Optional[str] = cfg.get("rag_server_url") or None

        # Retriever instances (only used in in-process mode, i.e. no rag_server_url)
        self._med_retriever = None
        self._guideline_retriever = None
        self._drug_db: Optional[Dict[str, Dict[str, str]]] = None
        self._drug_retriever = None

        if self._rag_server_url:
            # HTTP mode: nothing to load locally — all calls go to the RAG server.
            LOG.info(f"MedicalToolGroup in HTTP mode, RAG server: {self._rag_server_url}")
        else:
            # In-process mode: load retrievers locally (legacy behaviour).
            # Initialize med_search retriever
            # Prefer _full path if set (production indexes), fall back to default small-sample
            if self.enable_med_search:
                try:
                    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
                    med_path = cfg.get("med_search_index_path_full") or cfg.get(
                        "med_search_index_path", "data/medical/indexes/med_search"
                    )
                    self._med_retriever = MedicalRetriever(med_path)
                    if self.log_requests:
                        LOG.info(f"med_search retriever loaded from: {med_path}")
                except Exception as e:
                    LOG.warning(f"Could not initialize med_search retriever: {e}")
                    self._med_retriever = None

            # Initialize guideline_search retriever
            # Prefer _full path if set (production indexes), fall back to default small-sample
            if self.enable_guideline_search:
                try:
                    from alphaapollo.core.tools.medical.retriever import MedicalRetriever
                    guide_path = cfg.get("guideline_search_index_path_full") or cfg.get(
                        "guideline_search_index_path", "data/medical/indexes/guideline_search"
                    )
                    self._guideline_retriever = MedicalRetriever(guide_path)
                    if self.log_requests:
                        LOG.info(f"guideline_search retriever loaded from: {guide_path}")
                except Exception as e:
                    LOG.warning(f"Could not initialize guideline_search retriever: {e}")
                    self._guideline_retriever = None

            # Initialize drug KB
            # If drug_kb_index_path_full is set, use MedicalRetriever (full index, hybrid search);
            # otherwise fall back to legacy flat JSON path.
            if self.enable_drug_kb:
                drug_kb_index_path = cfg.get("drug_kb_index_path_full")
                if drug_kb_index_path:
                    try:
                        from alphaapollo.core.tools.medical.retriever import MedicalRetriever
                        self._drug_retriever = MedicalRetriever(drug_kb_index_path)
                        self._drug_db = None  # not using flat JSON
                        if self.log_requests:
                            LOG.info(f"drug_kb loaded as retriever from: {drug_kb_index_path}")
                    except Exception as e:
                        LOG.warning(f"Could not initialize drug_kb retriever: {e}")
                        self._drug_retriever = None
                else:
                    # Legacy flat JSON path
                    try:
                        drug_path = cfg.get("drug_kb_path", "data/medical/sample_drugbank.json")
                        self._drug_db = _load_drug_db(drug_path)
                        self._drug_retriever = None
                        if self.log_requests:
                            LOG.info(f"drug_kb loaded {len(self._drug_db)} drugs from: {drug_path}")
                    except Exception as e:
                        LOG.warning(f"Could not initialize drug_kb: {e}")
                        self._drug_db = None

        # MUST be last: ToolGroup.__init__ calls _register_tools() immediately.
        # All self.* attributes above must be assigned before this line.
        super().__init__(name="MedicalToolGroup")

    def _to_dict(self, cfg) -> dict:
        """Convert OmegaConf or dict config to plain dict (copied from InformalMathToolGroup)."""
        if cfg is None:
            return {}
        try:
            from omegaconf import OmegaConf
            if OmegaConf.is_config(cfg):
                return OmegaConf.to_container(cfg, resolve=True)
        except ImportError:
            pass
        return dict(cfg) if cfg else {}

    def _http_get(self, endpoint: str, payload: dict) -> dict:
        """POST to RAG server, return parsed JSON. Retries on 502/503 with backoff."""
        import requests, time
        url = f"{self._rag_server_url}/{endpoint}"
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, timeout=30)
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                LOG.warning(f"RAG server call to {url} failed after 3 attempts: {e}")
                return {"error": str(e)}

    @tool
    def med_search(self, query: str) -> Dict[str, Any]:
        """Search PubMed literature for the given natural language query.

        Returns up to 5 PubMed title+abstract pairs as formatted text.
        Tag: <med_search>
        """
        if not self.enable_med_search:
            return {"text_result": "med_search is not enabled.", "score": 0}
        if not query or not query.strip():
            return {"text_result": "med_search: No query provided.", "score": 0}
        if self._rag_server_url:
            data = self._http_get("med_search", {"query": query, "top_k": 5})
            if "error" in data:
                return {"text_result": f"med_search error: {data['error']}", "score": 0}
            results = data.get("results", [])
            text = _format_retrieval_results(results, "med_search")
            if self.log_requests:
                LOG.info(f"med_search (HTTP): '{query[:50]}' -> {len(results)} results")
            return {"text_result": text, "score": 1}
        if self._med_retriever is None:
            return {"text_result": "med_search is not enabled.", "score": 0}
        try:
            results = self._med_retriever.query(query, top_k=5)
            text = _format_retrieval_results(results, "med_search")
            if self.log_requests:
                LOG.info(f"med_search: '{query[:50]}' -> {len(results)} results")
            return {"text_result": text, "score": 1}
        except Exception as e:
            LOG.error(f"med_search error: {e}")
            return {"text_result": f"med_search error: {e}", "score": 0}

    @tool
    def drug_kb(self, query: str) -> Dict[str, Any]:
        """Look up drug information in the knowledge base.

        In flat JSON mode: matches by exact name or title-case.
        In retriever mode (drug_kb_index_path_full set): hybrid BM25+dense search.
        Returns interactions, indications, contraindications, and dosage as text.
        Tag: <drug_kb>
        """
        if not self.enable_drug_kb:
            return {"text_result": "drug_kb is not enabled.", "score": 0}
        if not query or not query.strip():
            return {"text_result": "drug_kb: No query provided.", "score": 0}
        if self._rag_server_url:
            data = self._http_get("drug_kb", {"query": query})
            if "error" in data:
                return {"text_result": f"drug_kb error: {data['error']}", "score": 0}
            if self.log_requests:
                LOG.info(f"drug_kb (HTTP): '{query[:50]}'")
            return {"text_result": data.get("text_result", ""), "score": data.get("score", 0)}
        try:
            # Retriever mode (full index path set)
            if self._drug_retriever is not None:
                results = self._drug_retriever.query(query, top_k=5)
                text = _format_drug_retrieval_results(results)
                if self.log_requests:
                    LOG.info(f"drug_kb (retriever): '{query[:50]}' -> {len(results)} results")
                return {"text_result": text, "score": 1}

            # Legacy flat JSON mode
            if self._drug_db is None:
                return {"text_result": "drug_kb is not enabled.", "score": 0}

            drug_name = query.strip()
            entry = None

            # 1. Exact match
            entry = self._drug_db.get(drug_name)

            # 2. Title-case match (e.g., "warfarin" -> "Warfarin")
            if entry is None:
                entry = self._drug_db.get(drug_name.title())

            if entry is None:
                if self.log_requests:
                    LOG.info(f"drug_kb: '{query}' not found")
                return {
                    "text_result": f"Drug '{query}' not found in the knowledge base.",
                    "score": 0,
                }

            text = _format_drug_result(drug_name, entry)
            if self.log_requests:
                LOG.info(f"drug_kb: '{query}' -> found entry for '{drug_name}'")
            return {"text_result": text, "score": 1}
        except Exception as e:
            LOG.error(f"drug_kb error: {e}")
            return {"text_result": f"drug_kb error: {e}", "score": 0}

    @tool
    def guideline_search(self, query: str) -> Dict[str, Any]:
        """Search clinical guidelines (StatPearls) for diagnostic criteria and treatment plans.

        Returns up to 5 guideline entries as formatted text.
        Tag: <guideline_search>
        """
        if not self.enable_guideline_search:
            return {"text_result": "guideline_search is not enabled.", "score": 0}
        if not query or not query.strip():
            return {"text_result": "guideline_search: No query provided.", "score": 0}
        if self._rag_server_url:
            data = self._http_get("guideline_search", {"query": query, "top_k": 5})
            if "error" in data:
                return {"text_result": f"guideline_search error: {data['error']}", "score": 0}
            results = data.get("results", [])
            text = _format_retrieval_results(results, "guideline_search")
            if self.log_requests:
                LOG.info(f"guideline_search (HTTP): '{query[:50]}' -> {len(results)} results")
            return {"text_result": text, "score": 1}
        if self._guideline_retriever is None:
            return {"text_result": "guideline_search is not enabled.", "score": 0}
        try:
            results = self._guideline_retriever.query(query, top_k=5)
            text = _format_retrieval_results(results, "guideline_search")
            if self.log_requests:
                LOG.info(f"guideline_search: '{query[:50]}' -> {len(results)} results")
            return {"text_result": text, "score": 1}
        except Exception as e:
            LOG.error(f"guideline_search error: {e}")
            return {"text_result": f"guideline_search error: {e}", "score": 0}
