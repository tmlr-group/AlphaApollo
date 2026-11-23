"""Model routing shared by the Bio launchers that use Pi."""

from typing import Literal

BioPiAgent = Literal["codex_via_pi", "pi"]


def pi_model_provider(agent: str, model: str) -> str | None:
    """Pin a native Pi run to the configured provider before launching it."""
    if agent == "codex_via_pi":
        return None
    if agent != "pi":
        raise ValueError("Bio agent must be 'pi' or 'codex_via_pi'")
    provider, _, model_id = model.partition("/")
    if not provider.strip() or not model_id.strip():
        raise ValueError("native Pi requires a model in provider/model format")
    return provider
