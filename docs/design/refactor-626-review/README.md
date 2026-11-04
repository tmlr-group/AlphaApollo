# Issue 626 review corrections and V3 validation

This is the portable Apollo review record for runtime
`055ceab8594e7f474c895ec1d60296c1f2e925c8`, paired with Hebe
`9a4b6e47f616461f4d5f6ff048a8dbc2333ddcac`. Hebe's validation-only delivery head is `877c0f6b7d5a69c0304ad8e82512257ca97bc908`;
its runtime bytes remain those of `9a4b6e47`. The six artifacts and raw-record
SHA256 values are in [evidence-index.json](evidence-index.json). The canonical
system register remains in [Core](../../development/compatibility.md), under
`626-mac-review-corrections-20261104`; this Apollo record is supporting evidence.

The [consolidated skill review](final-skill-review.md) records the full original
review range, six concrete compatibility findings, exact repair commits and
linked detailed slices. The user explicitly waived a human reviewer for this task;
that exception does not change repository policy or server requirements. No
additional human review is pending for this authorized task.

## Current measured results

| Check | Actual result | Mode and scope |
| --- | --- | --- |
| Apollo Python 3.10 full non-Learning | 7,546 passed, 95 skipped, zero failures | Clean source `055ceab8`, 472.894 seconds wrapper |
| Apollo Python 3.13 full non-Learning | 7,536 passed, 105 skipped, zero failures | Clean source `055ceab8`, 497.20 seconds pytest / 517.927 wrapper |
| Hebe Python 3.10 full suite | 3,070 passed, 78 skipped, zero failures | Clean source `9a4b6e47` with installed V3 peers; 382.43 seconds pytest / 384.620 wrapper |
| Hebe Python 3.13 full suite | 2,972 passed, 94 skipped, zero failures | Clean source `9a4b6e47` with installed V3 peers; 374.81 seconds pytest / 377.080 wrapper |
| Installed Learning and Generation, Python 3.12 | 359 passed, one unavailable `megatron.bridge` skip | Exact five installed Alpha packages; real pinned verl/Torch/Transformers profile |
| Installed direct-DPO boundaries | 55 passed, zero skips | Separate actual CPU loss/fit/configuration selection |
| Six-wheel independent installs and both orders | 51 commands passed; 12 adapter executions, zero skips | Eight fresh environments; exact bytes/RECORD, dependency/trust and shared consumers |
| Protected provider/configuration profile | Eight passed, zero skips | Two actual protected consumers and six namespace cases; Apollo and Torch absent |
| Robotics provider image | Actual small Docker witness passed | Restored 988 wheel members after deliberate corruption; dependency check, three verifier imports, backend/PNG and six legacy CLI helps |
| V3 P10 installed fault/durability matrix | 17 passed, zero skips | 75.477 seconds, installed V3 business code and frozen055 test harness |
| V3 actual cached Qwen3-4B first run/resume | 11 initial dispatches, zero on resume | 40.203 seconds; holdout 0/0 tie retained incumbent, owned process reaped and listener closed |
| STATE copied image operation | 16 passed in real-Torch profile | Actual CPU `torch.save`/`torch.load`; Alpha imports blocked in the copied child context |

The additional Python 3.13 skip compared with V2 is the new
`tests/installation/test_state_image_distribution.py` actual-Torch case: this CPU
profile does not install Torch. The same operation has the real CPU Torch witness
above. It is still a skip in that full matrix, not a converted pass. Official
STATE assets and complete scientific images were not used. Test counts overlap
and are not summed.

Full Apollo commands remain `python -m pytest -q -ra --ignore=tests/learning tests`
with Node 24 and the reviewed AFlow checkout. The installed Learning run starts
with `python -I` and verifies actual namespace origins before and after tests.
The index distinguishes these installed checks from source regressions and
retains exact commands, fingerprints, outcomes and hashes of original receipts.
Evidence names are relative to the retained four-repository task workspace;
raw logs and machine paths are not committed. The earlier V2 records are retained
as historical observations and are not relabeled as tests of V3.

## Delivery and remaining gates

[Draft PR #648](https://github.com/tmlr-group/AlphaApollo/pull/648) exists.
The user restored GitHub connector authorization for all four repositories.
As of the recorded observation, no hosted run/check/status result exists for
Apollo `055ceab8`; no hosted-CI pass is claimed. The separate draft PR #628 is outside this
change. Apollo remains unmerged, and the new Hebe correction has not yet been
recorded as integrated to main. Earlier provider-main receipts remain historical.

V3 P10 fault/promotion and real-model acceptance passed with exact six-package
identities verified before and after execution. The next answer remained0 rather
than the expected 23; no quality improvement or score-based resampling is claimed.
Corrected main integration and actual post-main verification remain pending. These are delivery/combination
gates, not a request for another human reviewer. The corrected pair now has its own local M2 evidence; that does not establish
publication or acceptance on untested native platforms.

M3 remains incomplete: CUDA/distributed/native Megatron, official simulators and
scientific assets, production isolation and model-quality effectiveness require
their corresponding platforms and evidence. The earlier AIME failures and the
local model's zero-score tie remain quality-negative observations. UI cancellation
does not prove remote computation or every descendant has terminated.
