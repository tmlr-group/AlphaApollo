"""Compatibility aliases for the canonical WebShop prompt resource."""

from alphaapollo.common.prompts import resolve_prompt

_PROMPT = resolve_prompt("environments.webshop")
WEBSHOP_TEMPLATE_NO_HIS = _PROMPT.user_template
WEBSHOP_TEMPLATE = _PROMPT.continuation_template
