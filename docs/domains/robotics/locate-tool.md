# Experimental locate tool and text-to-mask service

This opt-in composition exposes `locate` through the same episode Environment,
authorization, structured-call budget and MCP transport as other robot tools.
Its opaque SceneRef can be consumed by explicitly granted `act`. The default
agent grant remains `vla_act, finish`; no existing evaluation recipe gains either
tool automatically. The separate [geometry foundation](locate-contract.md)
defines the measurement and reference schema.

## Operator policy

Declare `driver.options.locate_policy` alongside a `locate` runtime grant. For
example, this configuration fragment authorizes point and box measurements:

```yaml
driver:
  type: agent
  options:
    locate_policy:
      frame: world
      depth_uncertainty_m: 0.002
      max_reference_uncertainty_m: 0.05
      motion_model: step_locked
      methods: [point, box]
```

The runtime's explicit tools must include `locate`, and may include `act` to
consume references. For RGB-only localization, grant only the `two_view` method and enable camera
calibration. It triangulates two corresponding RGB pixels without reading depth.
Point, box and mask methods require metric depth and calibrated back-projection. These are backend declarations to verify,
not facts inferred from a benchmark name. Add `segment` to the policy methods
only with a real configured perception provider; point input or a rectangle alone
is never described as a completed segmentation. `two_view` requires explicitly
corresponding pixels in distinct qualified cameras. Multiple segment candidates
return `ambiguous` and no reference until the caller selects `instance_index`.

`frame`, uncertainty allowance, motion model and lifetime are operator choices,
not model-controlled tool arguments. The policy is recorded in method identity.
For a backend proven to pause its world between steps, `step_locked` can omit
`max_age_s`: the reference lasts only until the original episode deadline. This
permits long planner reasoning without starting a new clock. A live backend must
declare a positive `max_age_s`. An optional age cap always shortens lifetime.
The foundation library's standalone default remains five seconds.

The episode registry retains the absolute expiry internally. Planner-facing
measurements expose the reference ID and geometry. The existing
`public_time_budget` option controls public remaining-time feedback.

Every consumer checks episode ownership, current public-observation digest,
current native step, expiry, cancellation and the operator uncertainty allowance.
Even a byte-identical public DTO with an advanced native step is stale. Closing
or resetting the owner invalidates its references. Tool timeout limits a call;
it does not grant a new reference lifetime or extend the episode deadline.
All waypoints are resolved once before Act's first motion and then held fixed
within its bounded command; per-step cancellation and deadline checks continue.

A reference estimates a visible surface, not an object center, track, grasp
pose, reachable configuration or collision-free path. Its uncertainty is a
geometric allowance rather than a statistical confidence interval. Failed reads
retain actual progress or mark it uncertain, and private provider errors are
excluded from planner feedback.

## Optional GroundingDINO and SAM2 service

The optional `robotics-grounded-sam2` extra provides a separately pinned
Transformers 4.57.3 stack. It is separate from `robotics-services`, whose SAM3
stack uses Transformers 5. Install one qualified combination in an isolated
service environment; combining these two incompatible extra constraints is not
supported. Local model directories are explicit operator inputs. No startup
download, gated-license acceptance or automatic GPU selection occurs.

The experimentally checked public checkpoints are
[GroundingDINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)
and [SAM2.1 Hiera tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5).
Both report Apache-2.0 licenses. The model pair performs a real text detection
forward followed by a real box-conditioned mask forward; it is not SAM3 and does
not implement SAM3's full capabilities. CPU is the default device. A private
operator can launch the implementation module, for example:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=2 \
python -m alphaapollo.domains.robotics.tools.serving.grounded_sam2 \
  --detector-path /srv/models/grounding-dino-tiny \
  --mask-path /srv/models/sam2.1-hiera-tiny \
  --artifact-root /srv/artifacts --port 8831 --device cpu
```

The loopback service uses the existing MCP `segment`/`detect_objects` wire
contract and `MCPPerceptionProvider`. Configure its perception capability as
text-only (`point_prompts: false`). Model calls are serialized; the default
resource bounds are two Torch intra-op threads, four million input pixels, three returned
instances and eight cached receipt entries. The CLI sets one Torch inter-op thread. Bound native library threading before
imports as in the example and verify allocated CPU affinity inside the container.
A scheduler CPU request alone may leave a broader container affinity mask; use
an operator-selected subset of already allocated CPUs when a strict bound is
required. Total OS thread count
may include transport and native-library workers. The operator still owns process
supervision, service lifetime, RAM and optional GPU budgets. RPC timeout does not
prove that an in-flight remote model forward was interrupted.

For every result the service acknowledges the source RGB bytes' SHA256, public
camera, orientation transform, planner-visible pixel frame and dimensions. Each
mask is persisted as a full-size binary 0/255 PNG in the artifact store, with its
CAS id returned in `mask_artifact_id`. At most 64 foreground pixels are returned
for bounded depth grounding; they are not a substitute for the full mask. Both
checkpoint digests and a forward receipt accompany the result. A repeated
identical request returns a distinct `model_cache` receipt pointing to the
original forward; it does not fabricate a new forward. A changed query, RGB,
orientation, camera or threshold cannot reuse that entry. CAS bytes are checked
before cache reuse.

Instance ids are local ordinals, not cross-frame identity. Scores and mask IoU
predictions are model outputs, not task success or calibrated probabilities.
This provider alone does not establish robot exclusion, object tracking or
post-lift holding. Occlusion and uncertain association must remain explicit.

## Qualified scope

CPU tests cover actual stdio MCP dispatch into the Environment, authorization,
budget refusal, SceneRef issuance, Act check-only consumption and stale refusal,
plus production configuration validation. A separately recorded public-image
component exercised the real text-to-mask models and an actual loopback MCP
provider request/cache round trip. It establishes execution and mask provenance,
not pixel accuracy or manipulation success. Model loading and CPU memory were
checked on one pinned combination; GPU deployment needs its own capacity proof.

The geometry foundation has a separate real controlled RGBD optical component.
No neural segmentation accuracy or physical Act efficacy is inferred from that
component. LIBERO/RoboCasa locate integration and hardware robots remain
unsupported until their depth, calibration, frame and action boundaries are
qualified. These tools are experimental and are not part of the frozen research
batch.
