"""The comparison cannot silently select other tasks/layouts or reset policy RNG."""

import copy
import errno
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import alphadiana.data_preprocess.robotics.protocols.robodojo_memory as memory_panel
import pytest
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import (
    ROBODOJO_REVISION,
    validate_robodojo_task,
)

from alphaapollo.domains.robotics.policy.serving.robodojo import RoboDojoPolicy


def task_for(case):
    return SimpleNamespace(
        benchmark="robodojo",
        environment_version=ROBODOJO_REVISION,
        backend_metadata=dict(
            protocol=memory_panel.PROTOCOL,
            source_revision=ROBODOJO_REVISION,
            suite="robodojo",
            task_index=case["replica_id"],
            task_name=case["task"],
            native_task=case["task"],
            max_episode_steps=memory_panel.TASK_HORIZONS[case["task"]],
            case=case,
            panel_sha256="a" * 64,
        ),
    )


def test_memory_cases_are_distinct_and_validate():
    cases = list(memory_panel.case_specs())
    assert len({c["case_id"] for c in cases}) == 60
    assert {c["task"] for c in cases} == {
        "cover_blocks",
        "match_and_pick_from_conveyor",
        "swap_T",
        "imitate_sorting_sequence",
    }
    for case in cases:
        validate_robodojo_task(task_for(case))


@pytest.mark.parametrize(
    "field,value",
    [("layout_id", 99), ("policy_rng_seed", 1), ("variant", "random"), ("task", "build_tower")],
)
def test_changed_comparison_case_rejected(field, value):
    task = task_for(copy.deepcopy(next(memory_panel.case_specs())))
    task.backend_metadata["case"][field] = value
    with pytest.raises(ValueError):
        validate_robodojo_task(task)


def test_task_policy_reuses_adapter_without_restarting_or_resetting_sequence(tmp_path):
    policy = RoboDojoPolicy(
        options={"reuse_for_task": True, "shutdown_timeout_s": 1}, load_artifact=Mock()
    )
    adapter = SimpleNamespace(_index=17)
    policy._adapter = adapter
    policy.metadata = {"checkpoint_sha256": "a" * 64, "inferences": 0}
    policy._processes = Mock()
    policy._process = Mock(poll=Mock(return_value=None))
    policy.start(tmp_path)
    policy._processes.spawn.assert_not_called()
    assert policy._adapter is adapter and adapter._index == 17
    assert json.loads((tmp_path / "policy-identity.json").read_text()) == policy.metadata


def test_retired_worker_port_can_be_reused_after_time_wait(monkeypatch):
    from alphaapollo.domains.robotics.runtime.backends.robodojo import session

    sock = MagicMock()
    sock.__enter__.return_value = sock
    sock.bind.side_effect = [OSError(errno.EADDRINUSE, "busy"), None]
    monkeypatch.setattr(session.socket, "socket", lambda: sock)
    monkeypatch.setattr(session.time, "sleep", Mock())
    session._wait_for_available_port(19113, 90)
    assert sock.bind.call_count == 2


def test_occupied_port_has_a_deadline(monkeypatch):
    from alphaapollo.domains.robotics.runtime.backends.robodojo import session

    sock = MagicMock()
    sock.__enter__.return_value = sock
    sock.bind.side_effect = OSError(errno.EADDRINUSE, "busy")
    monkeypatch.setattr(session.socket, "socket", lambda: sock)
    with pytest.raises(RuntimeError, match="19113"):
        session._wait_for_available_port(19113, 0)
    assert sock.bind.call_count == 1


def test_reset_never_expects_an_external_policy_port_to_be_free():
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
        ManagedRoboDojoBackend,
    )

    def ports(policy, reuse_worker=False):
        backend = object.__new__(ManagedRoboDojoBackend)
        backend.worker, backend.policy = {"port": 19200}, policy
        return backend._ports_to_free(reuse_worker)

    owned = SimpleNamespace(active=False, external=False, options={"port": 18830})
    shared = SimpleNamespace(active=False, external=True, options={"port": 18830})
    assert ports(owned) == [19200, 18830]
    # The shared service listens on its port for the whole run; probing it would fail every reset.
    assert ports(shared) == [19200]
    assert ports(shared, reuse_worker=True) == []
    assert ports(SimpleNamespace(active=True, external=False, options={"port": 18830})) == [19200]
