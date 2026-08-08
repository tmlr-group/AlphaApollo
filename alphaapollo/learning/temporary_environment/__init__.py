"""TEMPORARY COMPATIBILITY package for legacy Learning rollouts.

TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step(). Nothing in this package is public API; keep this
module import-free so lightweight installations do not require torch or verl.
"""
