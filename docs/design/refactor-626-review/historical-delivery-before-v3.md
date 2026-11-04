# Issue 626 delivery record

Date: 2026-11-04, Asia/Hong_Kong. The existing ownership migration and the
explicitly supported Mac engineering paths have passed local acceptance.
Eleven of twelve phase engineering gates are accepted; P11 remains open until
Apollo's required review, integration and post-integration verification finish.
M3 native-platform and scientific acceptance remains incomplete.

## Actual main and candidate identities

| Repository | Actual remote main | Delivery state |
| --- | --- | --- |
| AlphaCore-dev | `bd7cd59e770381d6cf0a1f57648327bfaad4b8dc` | Published normally; post-main checks passed |
| AlphaDiana-dev | `47f4485cbef6ab2b4582393932a3b51ea976f76f` | Published normally; post-main checks passed |
| AlphaHebe-dev | `f9bcc6e1815e958c7e07c8b6869233bf13b85c52` | Published normally; post-main checks passed |
| AlphaApollo-v3-dev | `a7697092b32cbdef519597c76f1edda128c7b99e` | Main unchanged; final skill review found corrections that must pass validation before integration |

GitHub redirected the former AlphaCore repository URL to `AlphaCore-dev`.
The normal push and subsequent remote read confirmed the new canonical target
and main SHA. All exact Core runtime, CLI/GUI and development-skill pins are
ancestors of that published main. Diana's trusted runtime `2d41e330` and Hebe's
runtime `e727c2f1` are ancestors of their respective delivery main commits.
No force push, protection change or branch deletion was performed.

The six exact tested artifacts remain recorded in Core's canonical
[compatibility register](https://github.com/tmlr-group/AlphaCore/blob/bd7cd59e770381d6cf0a1f57648327bfaad4b8dc/docs/development/compatibility.md#626-mac-runtime-20261104)
and [sealed installed-combination index](https://github.com/tmlr-group/AlphaCore/blob/bd7cd59e770381d6cf0a1f57648327bfaad4b8dc/docs/refactor/final-combination.json).
Delivery-only documentation commits do not change their runtime package bytes.
Hebe source mode still requires a separate clean checkout at exact Diana
`2d41e330`; a later editable delivery/main checkout does not acquire that trust.

## Verification after publication

Core's exact-main archive passed 63 installed hashing/package-identity/actual
OpenAI regression cases and real Apollo/Diana shared-hash consumer checks.
All 86/63/24 Core/CLI/GUI package members matched approved wheels. Offline
rebuilds also matched every uncompressed metadata/RECORD member when using the
recorded build toolchain. An initial GUI rebuild used a newer setuptools and
changed only its generator metadata and derived RECORD; that attempt remains
retained, and the recorded toolchain rerun passed unchanged comparisons.

Diana's exact-main archive passed 62 installed adapter, resource, CLI, public-data
and migration cases with zero skips. All 823 package members matched main and
the trusted runtime; the rebuilt wheel's 829 uncompressed members matched the
approved artifact. Six installed V2 identities, dependency consistency and
before/after environment inventory also passed. The complete wrapper took
7.277 seconds.

Hebe's exact-main archive passed both actual protected evaluation/promotion and
interpreter-provenance cases with zero skips. All 345 packaged files, runtime
and metadata, Diana pin/gitlink/anchor and Core CI references matched the
accepted artifacts. The complete host wrapper took 12.543 seconds. An earlier
restricted-tool attempt could not bind its local fixture port; its unchanged
host rerun passed and both records remain retained.

The evidence index alongside this record contains actual remote identities,
commands/results and hashes of the raw retained receipts. Paths beneath
`.refactor/evidence/` refer to the shared local workspace; no remote artifact
upload is implied. Original source checkouts and user state were preserved
through implementation; verified local main checkouts were advanced to the integrated commits only
after their corresponding post-integration checks. Core received its first
local main; Diana and Hebe advanced by fast-forward. Hebe's exact Diana submodule
was synchronized using the already-authorized SSH transport after HTTPS reported
that no credential helper was configured; no repository pin was changed.

The whole-range whitespace preflight retains two generated SVG template-string
warnings in Core's unchanged chart bundle and eight extra-end-of-file blank-line
warnings in Diana. These are reported as nonblocking cosmetic diagnostics, not
as clean whole-range whitespace results. Neither target adopts a global
whitespace landing gate. Exact validated provider bytes and Diana's trust anchor
were preserved. No functional assertion was changed to turn a failure into a pass.

## Remaining delivery and platform gates

Apollo's complete pending range is Class B under its adopted
[development policy](../../../DEVELOPMENT.md#3-class-b-changes-require-one-human-review):
public/provider contracts, execution lifecycle, identities and dependencies
changed. On 2026-11-04 the user explicitly waived independent human review for
this task and requested skill-based review, correction until checks pass, and
normal main integration. This scoped instruction supersedes the earlier pending
human-review handoff. It is not a human approval and changes no general
repository policy, server protection or validation requirement.

Private GitHub API access still returns 404. After the user unlocked the Mac,
Chrome tab enumeration succeeded but the documented browser/native page APIs
failed. PR creation, current server-side overlap search and hosted CI inspection
remain unverified. The English PR description is retained locally. Local Git SSH
publication succeeded for the provider repositories. A fresh read of server
protection settings was unavailable; normal writes honored the server's actual
response without administrative bypass. Hosted CI success is not claimed.

The repository-specific rules remain distinct. Diana and Hebe explicitly do
not adopt Apollo's review policy; neither receives an inferred extra human gate
from the shared Core register. Hebe's adopted local self-test gate does not wait
for optional hosted CI. Required access for private dependency checkouts remains
unverified until actual hosted runs can be inspected.

Native rootless Podman/Linux profiles, CUDA/distributed training, real robotics
simulators and official scientific assets retain their M3 gates. Python 3.13
base/CPU support does not qualify the pinned verl trainer. Public projection is
not strong filesystem isolation. Real local-model control flow passed, but the
AIME observations and improvement tie do not demonstrate quality improvement.
Issue 626 is not closed by this record.

## Final review corrections in progress

The pinned Core `3-review-pr` skill is applied to the complete target-main range,
with separate composition, provider, interaction/training and installation
reviews. Review found concrete defects missed by the earlier broad acceptance:

- Legacy training package exports and special child imports could bypass their
  compatibility wrappers. Commit `d4317cdd` preserves `ARCH_REGISTRY`, lazy model
  exports and old command children. Its complete Learning selection passed 262
  cases with one explicit absent Megatron bridge skip; this count is distinct
  from the earlier 356-case Learning-plus-generation selection.
- The advertised SAM3 service extra omitted its relocated CLI dependency.
  The dependency and approved-wheel instructions are corrected in `d6799264`;
  all 15 service/command contracts passed. Final installed metadata is still to
  be verified on the frozen corrected wheel.
- Copied STATE image verification unexpectedly required the complete CLI
  package. The four private image operations now call the same domain verifier
  directly in `5dc84b4a`, preserving all identity and runtime-version checks.
  Actual copied-context and real CPU Torch serialization checks passed; official
  scientific images/assets were not downloaded or qualified by those fixtures.
- Robotics harness images still need explicit Core/CLI/Diana provisioning after
  migration. A corrected recipe, bound receipt and isolated import validation
  are in progress.
- Direct Hebe DPO construction can ignore legacy `alphaapollo.dpo` parameters.
  The previously published Hebe main's narrow post-main checks missed this path.
  A canonical provider repair and new package/consumer validation are required
  before Apollo delivery.

The original V2 artifacts and sealed receipts remain historical evidence. The
corrected runtime requires new wheel identities, affected checks and an updated
canonical combination; old passes are not relabeled as tests of the new code.
