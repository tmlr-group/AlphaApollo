"""Constructed models verify the dependency-free serving extension contract."""

import pytest

from alphaapollo.domains.robotics.policy.serving.batch_server import BatchPolicyServer
from alphaapollo.domains.robotics.policy.serving.predict import PredictPolicy, prediction_callable


class SinglePolicy(PredictPolicy):
    def predict(self, observation, session):
        session.state["calls"] = session.state.get("calls", 0) + 1
        return {"actions": observation["state"], "calls": session.state["calls"]}


class BatchedPolicy(PredictPolicy):
    def predict_batch(self, requests):
        return [{"actions": obs["state"], "session": session.id} for session, obs in requests]


def test_single_model_uses_isolated_contexts_and_rejects_fake_batching():
    policy = SinglePolicy()
    a, b = policy.new_session(), policy.new_session()
    assert a.id != b.id
    predict = prediction_callable(policy, 1)
    assert predict([(a, {"state": [1]})])[0] == {"actions": [1], "calls": 1}
    assert predict([(a, {"state": [2]})])[0]["calls"] == 2
    assert predict([(b, {"state": [3]})])[0]["calls"] == 1
    with pytest.raises(ValueError, match="predict_batch"):
        BatchPolicyServer(policy, metadata={}, host="127.0.0.1", port=0, max_batch=2, window_ms=10)


def test_batch_model_handles_partial_batches_and_single_fallback_in_order():
    policy = BatchedPolicy()
    sessions = [policy.new_session() for _ in range(3)]
    requests = [(sessions[i], {"state": [i]}) for i in (2, 0, 1)]
    actual = prediction_callable(policy, 4)(requests)
    assert [r["actions"] for r in actual] == [[2], [0], [1]]
    assert [r["session"] for r in actual] == [s.id for s, _ in requests]
    assert policy.predict({"state": [5]}, sessions[0])["actions"] == [5]


@pytest.mark.parametrize("policy", [object(), PredictPolicy()])
def test_missing_model_implementation_fails_before_startup(policy):
    with pytest.raises(TypeError):
        prediction_callable(policy, 1)


def test_single_fallback_rejects_missing_responses():
    class Broken(PredictPolicy):
        def predict_batch(self, requests):
            return []

    policy = Broken()
    with pytest.raises(RuntimeError, match="number of responses"):
        policy.predict({}, policy.new_session())


def test_existing_duck_typed_batch_models_remain_supported():
    class Existing:
        def new_session(self):
            return None

        def predict_batch(self, requests):
            return [obs for _, obs in requests]

    assert prediction_callable(Existing(), 2)([(None, {"actions": [7]})]) == [{"actions": [7]}]
