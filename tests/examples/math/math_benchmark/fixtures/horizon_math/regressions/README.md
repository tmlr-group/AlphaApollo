# HorizonMath regression evidence

The two `.txt` files are **captured, public model-produced candidates**, not
upstream problems, numeric answers or validator code. Tests read them as text,
verify their original hashes and extract only literal constants with
`ast.literal_eval`. They never import or execute the candidate functions.
The tests reconstruct the inspected geometry using their own small arithmetic
checks. Trailing execution-summary comments are untrusted candidate text, not
independent evidence.

The public Markdown fences add one terminal newline absent from the original
candidate files. Hash checks remove exactly that newline; all other bytes must
match the published original SHA-256.

Source: [Weikai's regression handoff at `a09d9fd0`](https://github.com/tmlr-group/AlphaApollo/blob/a09d9fd039c0ece89014268bda9a144c68df710a/docs/research/math-hebe-handoff-20260911/REGRESSIONS.md).
Original evaluator revision: `a138d4fa960027203efd010824f8cbc53f2396d4`.

| Captured candidate | Original SHA-256 | What the offline check establishes |
| --- | --- | --- |
| H64, round 6 | `891f12ed8225bc67ab295b582da2f2e96f9a4c8f881d612207b2e1559d6210a8` | Integer basis determinant is 1; 40 binary shifts have minimum Hamming distance 4. The packing is a representation of the baseline, not the reported denser packing. |
| H73, round 10 | `9eda6a59ad968d79050732addc1d0b0e758ff620eaee1de7cfaefd92734dd0f0` | Reconstructing the published radius factor raises the unnormalized chord-based angle; normalized directions match the baseline numerically. This check is not an exact global-optimality proof. |

Other evaluator-result dictionaries in `test_horizon_regressions.py` are
**constructed transport fixtures**, using scalar observations quoted by the
handoff. They are not newly captured official-CLI runs. H49/H50 retain only digit
counts; the historical candidate fingerprints below remain references, not a
claim that their unpublished bytes are present in these fixtures. No expected
numeric constants are copied.

| Historical case | Reported scalar | Original candidate SHA-256 (source not copied) |
| --- | ---: | --- |
| H49, round 6 | 141 matching digits | `16e5f56b5fefa47b37fea6fda05eb2797985f8e59c7dce7fa3bf093785a99e6a` |
| H50, round 5 | 20 matching digits | `fea6a69c84092f2a8cb6cb40b6180685ba8218eb922c522ee4ab5e9ecb0f1896` |
| H63, round 5 | Density `0.09202111845929929` | `ab7113d6524f9e7180bb57e89f66c575c15b9768b8e086c45f232cd6e4b4061f` |
| H65, round 2 | Density `0.04945417662524255` | `79ce470f2c4dcfb2cfb1063ec5622acbb1acde0521d2ffb0fc587e0f8852d904` |

H75's simple integer witness is reconstructed in the test, where its difference
constraints and scope are independently checked. Its official null score stays
null; the extracted scope is explicitly diagnostic.

These checks do not rerun models, claim fresh official benchmark scores, or
certify arbitrary future candidates. H63/H65 retain warnings based on published
evidence; the full original candidate sources are not supplied by the handoff,
so those two historical constructions are not independently replayed here.
