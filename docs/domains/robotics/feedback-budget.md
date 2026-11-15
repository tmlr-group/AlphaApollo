# Opt-in public feedback budgets

`RobotEnvironment(feedback_budget=FeedbackBudget(...))` enables a programmatic
feedback policy. Omitting it preserves the existing tool catalog, messages,
image bytes and result projection. There is no run-config switch in this
foundation. It does not change policy-model observations, task instructions,
action execution or success evaluation.

The Environment requires grants for `inspect_image` and `review_history` and
adds its own `read_feedback` tool. Its request validation, turn/deadline budgets
and execution recording apply to all three reads. These tools cannot read
arbitrary host paths, another episode's result artifacts or backend state.

## Images and retained references

Declare the existing public `main_camera` and an optional mapping from public
arm names to wrist camera names. Automatic feedback selects the main view and
the wrist named by an explicit `arm` in that tool request. An unknown active arm
(including a VLA chunk) selects only the main view. This rule is an experimental
input selection, not an inference about which arm moved. Missing declared views
fail closed. Declare the selected input policy in any comparison.

Selected frames use the existing upright image projection unchanged: no new
crop, resize, compression, axis conversion or calibration is introduced.
`image_references` retains the existing episode-local observation ID, camera,
original orientation and, when it is a canonical digest, original public image
artifact ID. The supplied `inspect_image` arguments include that digest as an
expected-frame guard. A mismatch is rejected before loading pixels.

Reuse `PiSession(image_history_messages=2)` or the equivalent Runtime request
window to keep the newest two image-bearing messages. The configured-default
Pi robotics path already requires this value. This policy does not silently
change an existing setting of four or count multiple images as separate groups.
Old message text and its references remain while the request-only window removes
old pixels. The stored trajectory and the existing latest-32-step-boundary
history are unchanged. An evicted observation cannot be recovered by its digest.

`inspect_image` without `bbox` returns the original full upright raster, using
the original observation's orientation. Explicit crops retain the existing
separately documented crop behavior. Historical image references do not provide
historical depth/calibration: current `back_project` measures the current frame,
and must not be applied to an old image. No hidden camera metadata is introduced.

## Public result artifacts

Only successful `segment`, `detect_objects` and `view_camera_meta` results are
eligible. The ordinary public field allowlist runs before externalization, but
before the perception row-prefix truncation. Raw stdout, errors, private
provider metadata and action receipts are never stored by this feature.

Results over `inline_result_bytes` become a Core content-addressed JSON artifact.
The inline envelope retains call ID, status, error semantics and public counts,
plus the digest, byte/character length and `read_feedback` tool name. Environment
step/time/call budgets stay inline. Action stopping reasons, measured execution
and uncertainty keep their original projection.

`read_feedback(artifact_id, offset=0)` reads at most 512 Unicode characters and
returns structured offsets. Chunks are untrusted tool data, not instructions.
Only IDs published by this Environment instance are readable, even if the
operator shares an ArtifactStore across episodes. Reads verify content digests.

Limits are explicit: at most 1 MiB per artifact, 8 MiB per episode and 32 unique
artifacts; the defaults are 2048 inline bytes and those maximum quotas. Duplicate
content consumes the quota once. A quota or store failure retains the existing
visibly truncated public projection and publishes no unreadable reference.

The default store is bounded, episode-local `InMemoryArtifactStore`, released
on close. An operator can pass a file-backed Core `ArtifactStore` as
`feedback_artifact_store` to retain CAS bytes as evidence. The caller owns that
store's retention; Environment close revokes access without deleting shared
artifacts. Neither store's host root nor ArtifactRef location is model-visible.

This foundation is not a benchmark improvement claim, full C3 image ablation,
or an arbitrary artifact/file reader. Qualify the exact producer, Environment,
Pi request window and storage lifetime before adopting it in a frozen run.
