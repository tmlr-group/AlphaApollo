"""Model instructions and task-specific declarations for the bounded experiment."""

from pathlib import Path


def agent_interface(recipe, method):
    """Preview and bind the same model-visible interface used by each method."""
    from alphaapollo.domains.bio.tools.scientific import BIO_TOOL_SPECS
    from alphaapollo.tool_execution.tools import ToolCatalog

    enabled = method == "agent_state"
    allowed = recipe.tools.common + (recipe.tools.state_extra if enabled else [])
    catalog = ToolCatalog(s for s in BIO_TOOL_SPECS if s.tool_id in allowed)
    return {
        "system_prompt": system_prompt(recipe, state_enabled=enabled),
        "tools": episode_tools(catalog, recipe),
    }


def system_prompt(recipe, *, state_enabled):
    text = Path(__file__).with_name("SYSTEM_PROMPT.md").read_text()
    if state_enabled:
        text += """
## Additional predicted-cell evidence

The task includes an initial STATE scout over its STATE-supported candidates.
The state_coverage field names supported and unsupported candidates and any warning.
Use public TRAIN and database evidence for candidates without STATE support; missing
STATE predictions carry no numerical effect value. Return scores for every task candidate.
Use the scout's effect_semantics and score_direction
to interpret the supplied scores. Target-specific effects use the task's frozen readout;
global expression effects supply nonspecific impact evidence rather than target scores.
state_predict can collect additional evidence for candidates you choose when repeated
sampling or detailed expression analysis could resolve uncertainty or conflicting evidence.
Its remaining_budget reports available purchases; cumulative_evidence_for_this_call
summarizes repeated predictions for returned candidates. Repeated predictions measure
model sampling variation, not independent experimental validation.
Select follow-up candidates based on the decision they could change. There is no required
number of append calls. Detailed analysis can use append manifests;
the full scout is a summary input.
response_analyze can summarize an existing STATE manifest without buying new predictions.
effect_to_hit_rank can rank that analysis on its declared metric and scope; it requires
the returned analysis artifact ID and complete coverage of the STATE-supported scope.
These are optional computations. Decide whether their metric answers your research question.
"""
    else:
        text += """
## Available evidence

Use public TRAIN effects, shared public TRAIN response artifacts and cited database evidence
to infer TEST candidate rankings. STATE prediction is not available in this method.
Interpret TRAIN response analysis as evidence about TRAIN perturbations in this cell context.
"""
    text += (
        "\n## Execution contract\n\n"
        f"Tool attempts: at most {recipe.tools.max_attempts}, including failures and cache hits.\n"
        f"Cumulative input plus output tokens: at most {recipe.agent.max_episode_tokens}; "
        "reserve capacity for every candidate's final score.\n"
        f"DE and enrichment require explicit top_n between 1 and {recipe.tools.analysis_top_n}.\n"
        f"Database: frozen offline replay; at most {recipe.database.max_candidates} "
        "candidates per call. "
        f"Omit max_records_per_candidate or use exactly {recipe.database.max_records}, "
        "matching the prepared snapshot.\n"
        f"Active sources: {', '.join(recipe.database.sources)}. "
        "Omit sources or use [] for all active sources.\n"
    )
    if state_enabled:
        text += (
            f"Additional STATE purchases: at most {recipe.state.append_rounds}; "
            f"each accepts at most {recipe.state.append_candidates} distinct TEST candidates "
            f"and predicts {recipe.state.append_cells_per_candidate} cells per candidate. "
            "Each append also consumes one tool attempt.\n"
        )
    return text


def episode_tools(catalog, recipe):
    """Narrow canonical schemas to constraints actually enforced by this recipe."""
    tools = [spec.to_openai_tool() for spec in catalog.list_specs()]
    for tool in tools:
        function = tool["function"]
        schema = function["parameters"]
        properties = schema["properties"]
        if function["name"] in {"differential_expression", "pathway_enrich"}:
            properties["top_n"].update(minimum=1, maximum=recipe.tools.analysis_top_n)
            properties["top_n"]["description"] = (
                f"Required rows per candidate, between 1 and {recipe.tools.analysis_top_n}. "
                + (
                    "Enrichment uses retained DE rows; small values limit downstream evidence."
                    if function["name"] == "differential_expression"
                    else "This bounds returned pathway rows per candidate."
                )
            )
            schema["required"] = list(dict.fromkeys([*schema["required"], "top_n"]))
        if function["name"] == "state_predict":
            properties["candidate_ids"]["maxItems"] = recipe.state.append_candidates
            function["description"] += (
                f" In this experiment, an append accepts at most {recipe.state.append_candidates} "
                "distinct TEST candidates "
                f"and generates {recipe.state.append_cells_per_candidate} cells per candidate. "
                "The frozen readout returns signed target effects, remaining_budget "
                "and cumulative evidence. "
                "The initial scout is supplied by the coordinator; append calls are optional "
                "and consume both budgets."
            )
        if function["name"] == "bio_database_retrieve":
            properties["candidate_ids"]["maxItems"] = recipe.database.max_candidates
            properties["sources"]["items"]["enum"] = list(recipe.database.sources)
            properties["max_records_per_candidate"].update(
                minimum=recipe.database.max_records,
                maximum=recipe.database.max_records,
            )
            properties["max_records_per_candidate"]["description"] = (
                f"Omit or use exactly {recipe.database.max_records} records per candidate/source, "
                "matching this experiment's frozen replay snapshot."
            )
            function["description"] += (
                " This experiment reads a frozen offline snapshot; "
                "cache misses do not trigger live requests."
            )
    return tools
