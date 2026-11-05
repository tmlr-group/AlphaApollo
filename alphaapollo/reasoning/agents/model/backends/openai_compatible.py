"""Core transport with Apollo's explicit local experiment admission policy."""

from alphacore.generation.backends import openai_compatible as _core


class OpenAICompatibleGenerationBackend(_core.OpenAICompatibleGenerationBackend):
    """Preserve the legacy constructor while selecting Apollo's local policy."""

    def __init__(self, *, local_profile=None, **options):
        if "profile_policy" in options:
            raise TypeError("Apollo local profile policy cannot be overridden")
        policy = None
        if local_profile is not None:
            from alphaapollo.reasoning.agents.model import local

            policy = local
        super().__init__(local_profile=local_profile, profile_policy=policy, **options)


def __getattr__(name):
    return getattr(_core, name)
