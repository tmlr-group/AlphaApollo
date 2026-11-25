"""Explicit, experiment-local instance deadline; official scoring is unchanged."""

POLICY_ID = "workload-timeout-60s-20261118-v1"


def apply_policy(runtime, job=None):
    before = runtime.config.model_dump(mode="json")
    after = {**before, "timeout_seconds": 60}
    protocol = (job or {}).get("timing_protocol")
    if protocol is not None:
        expected = {"warmup_runs": 3, "iterations": 100, "num_trials": 5}
        if protocol != expected or any(type(v) is not int for v in protocol.values()):
            raise ValueError("Only the explicit 3/100/5 experiment timing is supported")
        after.update(protocol)
    runtime.config = type(runtime.config).model_validate(after)
    assert runtime.config.model_dump(mode="json") == after
    return {
        "policy_id": POLICY_ID,
        "timing_protocol": protocol,
        "effective_config": after,
        "previous_timeout_seconds": before["timeout_seconds"],
        "timeout_seconds": 60,
        "scope": "one candidate solution on one workload, official isolated runner",
        "includes": ["candidate worker startup", "candidate compilation", "correctness", "timing"],
        "excludes": ["reference preparation", "queue wait", "model generation"],
        "startup_handshake_limit_seconds": 30,
        "separate_cold_compile_budget": False,
        "historical_results": "preserved with their original configuration",
    }
