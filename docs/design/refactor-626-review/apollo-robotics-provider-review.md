# Independent robotics provider repair review

This is a preserved detailed review snapshot. Its original findings, candidate ranges and
then-pending statements remain intact. The [consolidated review](final-skill-review.md)
and [current V3 evidence](README.md) record subsequent corrections and validation.
Raw evidence names refer to the retained task archive, not files bundled beside this document.

Date: 2026-11-04. Reviewer: Apollo composition agent, independent of the Diana implementation owner.

## Reviewed source

The implementation owner confirmed source was stable before review. The reviewed worktree was `AlphaApollo-robotics-providers`, based on `f0b696cb47b77bed1bf1e69c3481989e0cbeeecd`, with exactly these five modified files:

- `alphaapollo/common/execution/robotics/containers.py`
- `requirements/robotics/install.sh`
- `requirements/robotics-robocasa/install.sh`
- `tests/common/execution/robotics/test_containers.py`
- `docs/environments/robotics-harness.md`

The complete tracked-content SHA256 was `e74d75609874e67c54d0e22b2c983ea42314b94155b52a8afba71f6d71c9ccf5`; the independent check recorded the same digest before and after execution. The pinned review skill/checklist already read for this review series is Core `5a7bf834463a7199ec4219a0bcae116c4c1101a6`.

The implementation owner subsequently froze those same reviewed bytes in clean commit `e0f174221cc6d31cf1ffc4daa04b34267e106358`.

Read the full changed hunks, the original build/plan/render/cleanup functions with `git show HEAD:alphaapollo/common/execution/robotics/containers.py`, the complete new provider-validation functions, and their build/exec callers. Read the affected tests and both installer/help changes. Checked the canonical Diana robotics dependency extra to confirm the explicit selected Core wheel is the provider required by that profile.

## Result

**No blocking introduced defect found in the reviewed repair.**

- Build requires an explicitly supplied approved manifest. All three required components are selected by fixed component/distribution names. Wheel SHA256, unique distribution metadata, filename/version consistency, and full source-revision format are validated before asset, Git, or container subprocesses. The manifest's approval and revision-to-artifact association remain external trust inputs; the documentation explicitly states that copying a manifest or recomputing a digest does not establish approval.
- The builder copies wheel files into its owned build context and rechecks the copied bytes. The image recipe verifies their hashes again and supplies all three local wheel paths in one resolver invocation. Reinstallation of the selected distributions avoids retaining a stale same-version package from the base image. Existing per-environment NumPy pins remain explicit.
- The source-cleanliness command removes only the fixed `.alpha-provider-wheels` directory inside `/workspace` in the image. It does not remove the original host wheel files. Provider wheels and their records are copied into the image under `/opt/alphaapollo/provider-wheels`.
- The version-2 receipt binds provider records, their canonical hash, the current recipe, source pins, and the immutable image ID. Exec validates that receipt and the immutable image's provider label before launching the requested command. Existing receipts without provider identities require rebuilding.
- Exec reconstructs the expected recipe using the receipt's records; it does not reload the build manifest or require the original host wheel files. The existing owned-container cancellation/cleanup path is unchanged.

## Independent validation

Ran, without changing source or the existing environment:

```text
python3 .refactor/run_check.py --light --repo review \
  --label robotics-provider-independent-contracts \
  --cwd .refactor/worktrees/AlphaApollo-robotics-providers -- \
  .refactor/envs/apollo-313/bin/python -m pytest \
  tests/common/execution/robotics/test_containers.py -q \
  -k 'provider or original_host_wheels or legacy_image_receipt'
```

All paths in the executed command were absolute; the receipt retains the full command. Result: **13 passed, 72 deselected**, with unchanged source fingerprint. Evidence: `.refactor/evidence/review/20261104T012246140798Z-robotics-provider-independent-contracts`.

This selected check covers invalid/missing/mismatched manifests before subprocesses, generated recipe installation and forced-reinstallation contracts, changed staged bytes, old receipts, changed receipts/image labels, and execution after original host wheel removal. The implementation owner's actual small Docker-image checks are separate evidence; this review does not claim official simulator reset/step, scientific assets, GPU, or full image qualification.

The owner additionally supplied `.refactor/review/robotics-provider-image-v3/result.json`: the small actual Docker-image check passed, including forced restoration after deliberate base-package corruption, exact parity for 988 installed provider wheel members, dependency consistency, three verifier imports, backend/PNG behavior, and six legacy help entries. The separate cleanup receipt confirms its two owned proof containers are absent. This evidence was read as supplementary implementation-owner evidence, not rerun or misrepresented as an independent simulator acceptance test.
