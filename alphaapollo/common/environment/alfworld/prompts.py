"""Compatibility aliases for the canonical ALFWorld prompt resource."""

from alphaapollo.common.prompts import resolve_prompt

_PROMPT = resolve_prompt("environments.alfworld")
ALFWORLD_TEMPLATE_NO_HIS = _PROMPT.user_template
ALFWORLD_TEMPLATE = _PROMPT.continuation_template
