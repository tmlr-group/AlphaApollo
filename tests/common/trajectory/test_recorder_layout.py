"""Regression coverage for the stable recorder facade."""

from alphaapollo.common.trajectory import recorder
from alphaapollo.common.trajectory._recorder.contracts import EnvironmentCapture
from alphaapollo.common.trajectory._recorder.episode import EpisodeRecorder
from alphaapollo.common.trajectory._recorder.replay import EnvironmentTrajectoryReader
from alphaapollo.common.trajectory._recorder.sinks import TrajectoryEnvironmentEventSink


def test_recorder_facade_reexports_canonical_implementations() -> None:
    assert recorder.EpisodeRecorder is EpisodeRecorder
    assert recorder.EnvironmentCapture is EnvironmentCapture
    assert recorder.EnvironmentTrajectoryReader is EnvironmentTrajectoryReader
    assert recorder.TrajectoryEnvironmentEventSink is TrajectoryEnvironmentEventSink
