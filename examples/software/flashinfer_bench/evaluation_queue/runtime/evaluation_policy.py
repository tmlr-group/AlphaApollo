"""Explicit, experiment-local instance deadline; official scoring is unchanged."""

POLICY_ID = "workload-timeout-60s-20261118-v1"


def apply_policy(runtime):
    before = runtime.config.model_dump(mode="json")
    after = {**before, "timeout_seconds": 60}
    runtime.config = type(runtime.config).model_validate(after)
    assert runtime.config.model_dump(mode="json") == after
    return {
        "policy_id": POLICY_ID,
        "previous_timeout_seconds": before["timeout_seconds"],
        "timeout_seconds": 60,
        "scope": "one candidate solution on one workload, official isolated runner",
        "includes": ["candidate worker startup", "candidate compilation", "correctness", "timing"],
        "excludes": ["reference preparation", "queue wait", "model generation"],
        "startup_handshake_limit_seconds": 30,
        "separate_cold_compile_budget": False,
        "historical_results": "preserved with their original configuration",
    }
