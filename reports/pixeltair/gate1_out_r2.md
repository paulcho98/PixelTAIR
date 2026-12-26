<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A

F1 RESOLVED — `spec_c1_localized_text.md:75–79` attaches after `<think>\n\n` at n = 371 and requires a token-prefix assertion.  
F2 RESOLVED — `spec_c1_localized_text.md:72–74` permits attention to current and earlier instance tokens.  
F3 RESOLVED — `spec_c1_localized_text.md:89–92` preserves the existing sliding window above grid 16.  
F4 RESOLVED — `spec_c1_localized_text.md:116–118` excludes all 1,000 test IDs, leaving 118,495 training records.  
F5 RESOLVED — `spec_c1_localized_text.md:143–147` recovers original strings by ID and polygon join.  
F6 RESOLVED — `spec_c1_localized_text.md:149–153` specifies the October archive containing exactly the 847 manifest IDs.

## Part B

**G1 — EXISTENCE — §4.5, lines 166–172**

- `parseq/configs/charset/94_full.yaml:3` — PARSeq supports ASCII 33–126, excluding space.
- `parseq/strhub/data/utils.py:54–55` — tokenization directly indexes the character dictionary.
- `sa_text/restoration_dataset.json:3957` — `"15 ST"` is an actual training transcription. There are 2,276 space-containing training transcriptions passing the specified text filter. Direct tokenization raises `KeyError(' ')` when the readability gate is disabled.

**Smallest fix:** Require PARSeq-encodable characters for OCR eligibility regardless of `require_gt_readable`. Preserve the existing conditioning filter.

**G2 — EXISTENCE — §4.5, lines 160–163, and §2, lines 29–31**

- `sa_text/restoration_dataset.json:11792799–11792864` — the `PASSPORT` polygon has three intersections between its purported top and bottom polylines. Across the training set, 176 ASCII 33–126, length ≤25 polygons are self-intersecting, including 49 with intersecting top and bottom polylines.

**Smallest fix:** Exclude self-intersecting polygons from OCR eligibility before rectification.

**G3 — EXISTENCE — §6, test 13, lines 220–221**

- `scalesr/third_party/dinov3/convnext.py:108–112` — channels-first normalization computes mean and variance explicitly.
- `timm/layers/norm.py:127–134` — timm 1.0.19 permutes channels and calls `F.layer_norm`. With strictly converted weights and identical normalized input, a fixed 64×64 FP32 probe produced a stage-2 maximum absolute difference of `7.25e-5`. Exact equality and default `torch.allclose` both failed.

**Smallest fix:** Specify numerical agreement using `torch.testing.assert_close` with explicit tolerances. `atol=rtol=1e-4` passed the tested FP32 inputs.

**Checked and correct:** PARSeq strict loading without Lightning, 32×128 input, encoder and CE gradients, frozen parameters, all 342 DINO source tensors mapping to 344 expected keys including shared norms, all 271,126 polygon lengths, test exclusion and annotation joins, both evaluators accepting explicit GT paths with exact ID coverage, post-VES loss insertion, metadata extensibility, and feasibility of the four training configurations and remaining acceptance tests. All three findings have localized fixes.

GATE1_VERDICT: PASS
