"""Pure verdict projection shared by live results and validated storage."""


def episode_correct(validity: str, outcome: str | None) -> bool | None:
    """Invalid executions are unscoreable; only the controller outcome scores."""
    return outcome == "SUCCESS" if validity == "VALID" else None


def episode_invalid_reason(validity: str, error: str | None, terminal_reason: str) -> str | None:
    return None if validity == "VALID" else error or terminal_reason
