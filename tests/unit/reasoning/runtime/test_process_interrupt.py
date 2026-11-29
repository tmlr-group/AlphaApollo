"""Process interruption delivery across explicit clear and listener registration."""

import threading

from alphaapollo.tool_execution import control


def test_pending_interrupt_cancels_old_listener_but_not_new_listener_after_clear(monkeypatch):
    entered = threading.Event()
    resume = threading.Event()
    finished = threading.Event()
    original_lock = control._stop_listeners_lock
    original_fan_out = control._fan_out_interrupt

    class ScheduledRegistryLock:
        def __enter__(self):
            if threading.current_thread().name == "alphaapollo-interrupt-fan-out":
                entered.set()
                assert resume.wait(5)
            original_lock.acquire()
            return self

        def __exit__(self, *_args):
            original_lock.release()

    def observe_completion():
        try:
            original_fan_out()
        finally:
            finished.set()

    old = threading.Event()
    new = threading.Event()
    monkeypatch.setattr(control, "_stop_listeners_lock", ScheduledRegistryLock())
    monkeypatch.setattr(control, "_fan_out_interrupt", observe_completion)
    control.clear_process_interrupt()
    try:
        with control.process_stop_listener(old):
            control.interrupt_process_runs()
            assert entered.wait(5)
            assert control.process_interrupted()
            control.clear_process_interrupt()
            assert not control.process_interrupted()
            with control.process_stop_listener(new):
                assert not new.is_set()
                resume.set()
                assert finished.wait(5)
                assert old.is_set()
                assert not new.is_set()
                assert not control.process_interrupted()
    finally:
        resume.set()
        control.clear_process_interrupt()


def test_listener_before_clear_still_receives_a_later_interrupt():
    old = threading.Event()
    new = threading.Event()
    control.clear_process_interrupt()
    try:
        with control.process_stop_listener(old):
            control.clear_process_interrupt()
            with control.process_stop_listener(new):
                control.interrupt_process_runs()
                assert old.wait(5) and new.wait(5)
                assert control.process_interrupted()
                control.clear_process_interrupt()
                assert not control.process_interrupted()
                assert old.is_set() and new.is_set()
    finally:
        control.clear_process_interrupt()


def test_listener_registered_during_interrupt_is_cancelled_before_yield():
    stop = threading.Event()
    control.interrupt_process_runs()
    try:
        with control.process_stop_listener(stop):
            assert stop.is_set()
        control.clear_process_interrupt()
        assert stop.is_set() and not control.process_interrupted()
    finally:
        control.clear_process_interrupt()


def test_clear_preserves_delivery_already_queued_before_fanout(monkeypatch):
    reader_started = threading.Event()
    armed = threading.Event()
    read_ready = threading.Event()
    resume_read = threading.Event()
    finished = threading.Event()
    original_read = control.os.read
    original_fan_out = control._fan_out_interrupt

    def scheduled_read(fd, size):
        fanout = threading.current_thread().name == "alphaapollo-interrupt-fan-out"
        if fanout:
            reader_started.set()
        data = original_read(fd, size)
        if fanout and armed.is_set():
            read_ready.set()
            assert resume_read.wait(5)
        return data

    def observe_completion():
        try:
            original_fan_out()
        finally:
            finished.set()

    monkeypatch.setattr(control.os, "read", scheduled_read)
    monkeypatch.setattr(control, "_fan_out_interrupt", observe_completion)
    control.clear_process_interrupt()
    # A preceding test may have left the daemon blocked in its original read.
    # Drain one real wakeup so the next read is observably the scheduled one.
    bootstrap = threading.Event()
    with control.process_stop_listener(bootstrap):
        control.interrupt_process_runs()
        assert bootstrap.wait(5) and finished.wait(5) and reader_started.wait(5)
    control.clear_process_interrupt()
    finished.clear()
    armed.set()
    old = threading.Event()
    new = threading.Event()
    try:
        with control.process_stop_listener(old):
            control.interrupt_process_runs()
            assert read_ready.wait(5)
            control.clear_process_interrupt()
            with control.process_stop_listener(new):
                assert not new.is_set()
                resume_read.set()
                assert finished.wait(5)
                assert old.is_set() and not new.is_set()
                assert not control.process_interrupted()
    finally:
        resume_read.set()
        control.clear_process_interrupt()
