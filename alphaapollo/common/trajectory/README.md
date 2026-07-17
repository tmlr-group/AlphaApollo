# Common Trajectory

Implemented by Group 0: append-only JSONL persistence, replay-order reads,
neutral filtering/export, payload contamination labels, ground-truth stripping,
and ArtifactStore-backed blob references.

Emitters own event meaning. Learning consumes `TrajectoryEvent` records through
`TrajectoryQuery` and owns the conversion to DataProto, tensors, rewards,
advantages, and trainer-specific fields.
