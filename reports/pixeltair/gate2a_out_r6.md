<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A — Round 5 dispositions

- **G2A-R5-01 — T — RESOLVED.** `scalesr/config.py:63–85`, `scalesr/experiment.py:27–43,71–76`. Replayed both literal dotted YAML keys. Configuration loading rejected them, and the identity independently rejected duplicate names.
- **G2A-R5-02 — T — RESOLVED.** `scalesr/trainer.py:57–64`, `scalesr/data/satext.py:44–59`, `configs/pixeltair/a1l1.yaml:38–41`. The substituted test ID and empty exclusion list were rejected. All four experiment configurations pin the canonical digest.
- **G2A-R5-03 — T — RESOLVED.** `tests/pixeltair/test_ocr.py:253–347`. The original incorrect-transcription mutation failed both capped and uncapped references, including with released PARSeq.
- **G2A-R5-04 — T — RESOLVED.** `tests/pixeltair/checks.py:557–583`. The original batch-offset mutation failed the new standalone comparison with relative error 0.59.
- **G2A-R5-05 — I — RESOLVED.** `tests/pixeltair/test_data.py:265–290`, `tests/pixeltair/test_oracle.py:207–237`. The C3 `focus → all` mutation failed the independent table check. All 36 clean pairwise image contrasts passed.
- **G2A-R5-06 — T — RESOLVED.** `tests/pixeltair/gpu_training.py:171–196`, `tests/pixeltair/test_trainer.py:603–632`. Relocated HFAID and weight paths succeeded with unavailable defaults simulated.

## Part B — New findings

**Both parts fail on demonstrated acceptance-test gaps.** The six MAJOR findings below are independently injected faults. The current implementation handles those cases correctly.

I extended the mutation coverage in memory, exercised the affected CPU acceptance checks and inspected the remaining assertions, including the catalogue's named tests. Training replays used the miniature generator, small auxiliary networks, actual SA-Text images and released PARSeq, with three optimizer steps and four-way accumulation. I inspected the existing 248-mutation results and verified catalogue source matches. I did not independently launch the filesystem-writing sweep or multiprocess suite.

### G2A-R6-01 — I — MAJOR — Real-Text polygon conversion is untested

` scripts/build_manifests.py:21–34`, `tests/pixeltair/test_data.py:242–262`, `tests/pixeltair/test_oracle.py:37–47`

The manifest test exercises the SA-Text join exclusively. The oracle fixtures begin with already assembled polygons.

**Fault injection.** I changed the Real-Text coordinate conversion from `reshape(-1, 2)` to `reshape(2, -1).T`, interpreting interleaved coordinates as separate x and y blocks.

The manifest test passed. The resulting manifest retained all 847 images and 1,857 eligible instances, while changing **1,844 instance masks across 843 images**. On `Canon_001_HR_crop_1`, `SMOKING` occupied 54 cells instead of 12. The miniature C4 output changed in 85,713 RGB channel values.

No other acceptance test calls `realtext_rows`.

**Smallest fix.** Exercise `realtext_rows` with an asymmetric flattened polygon fixture and independently assert its ordered coordinates and occupied cells. Add this mutation to the catalogue.

### G2A-R6-02 — T — MAJOR — PARSeq vocabulary ordering is unverified

`scalesr/losses/ocr.py:13–16,103–105`, `tests/pixeltair/test_ocr.py:96–103,365–381`, `tests/pixeltair/recording.py:225–238`, `tests/pixeltair/gpu_ocr.py:64–74`

The alphabet assertion compares sorted characters. The CE references obtain token IDs from the implementation's own tokenizer. The real-image readability probe reports its result without validating the expected token mapping.

**Fault injection.** I exchanged the uppercase and lowercase ranges of `CHARSET`, preserving every character and vocabulary dimension.

All 16 single-process OCR tests passed with both random and released weights. The A0L1, A1L1 and A1position miniature training and reload checks passed.

With released PARSeq, the A0L1 replay supervised **4 crops instead of 45**. All 46 live checkpoint tensors changed. The distributed normalization reference also remains internally consistent under the wrong mapping.

**Smallest fix.** Pin the ordered vocabulary independently against the released PARSeq configuration. Assert known encode/decode mappings, including `0 → 1`, `a → 11`, `A → 37` and EOS `→ 0`. Add the range-exchange mutation.

### G2A-R6-03 — Both — MAJOR — Position acceptance cannot distinguish the first occupied cell from the specified anchor

`scalesr/models/text.py:223–232`, `tests/pixeltair/checks.py:549–583`, `tests/pixeltair/tiny.py:23–40`, `configs/pixeltair/a1l1.yaml:29`

The positional fixtures are rectangles. Their first row-major occupied cell coincides with the independently minimized row and column. The configuration comment also describes the anchor as the “first cell,” making this a plausible implementation mistake.

**Fault injection.** I replaced `int(axis.min())` with `int(axis[0])` when constructing anchors.

All four float32 and both bfloat16 conditioning modes passed. The nine oracle fixture outputs were unaffected. The miniature A1position training and reload checks passed, with all 46 live tensors changed.

The mutation moved 138 selected anchors across 120 Real-Text images and 276 across 227 SA-Text-test images. For `VIRTUS` in `Canon_085_HR_crop_0`, the correct anchor is `(2, 0)`, while the first occupied cell is `(2, 2)`.

**Smallest fix.** Add a slanted polygon whose topmost occupied row excludes its leftmost occupied column. Independently check both rotary bands against the specified minima. Correct the configuration comment and catalogue this mutation.

### G2A-R6-04 — T — MAJOR — Training acceptance permits conditioning an image on another sample's annotations

`scalesr/trainer.py:201–205`, `tests/pixeltair/recording.py:75–101,124–128`, `tests/pixeltair/test_trainer.py:305–334,767–784`

The recorder derives expected conditioning from the annotations already supplied to the model. The dropout fixture gives every image the same words, and the distributed reference reuses the recorded model inputs.

**Fault injection.** I sorted `batch["instances"]` by descending instance count before dropout, leaving the image tensors in their original order. This models a batching optimization that loses the inverse permutation.

The A1L0, A1L1 and A1position miniature training and reload checks passed. In A1L1, **13 of 24 conditioning lists changed**. One image received `MAERSK, PKPCARGO` in place of `SETAI, THE, SETAI, THE`. All 46 live checkpoint tensors changed.

The affected miniature optimizer, conditioning and dropout tests also passed.

**Smallest fix.** Give each training fixture image unique words and polygons with heterogeneous, non-monotonic instance counts. With dropout disabled, compare the actual backbone input against the original annotations indexed by sample ID. Add the sorting mutation.

### G2A-R6-05 — T — MAJOR — OCR acceptance permits discarding interior polygon vertices

`scalesr/losses/ocr.py:38–48`, `tests/pixeltair/test_ocr.py:45–86,253–275,350–362`, `tests/pixeltair/gpu_ocr.py:64–74`

The independent crop references use straight edges. Uneven spacing and rotated rectangles still permit interpolation using only the endpoints of each edge.

**Fault injection.** I replaced both eight-point polylines with their respective endpoint pairs before interpolation.

All 16 single-process OCR tests passed with random and released weights. All three L1 miniature training and reload checks passed. All 46 live A1L1 tensors changed.

On a separate sample of 308 real encodable, simple polygons, released PARSeq produced seven different readings and **five changed supervision decisions**. For example, `GLENLOCH` became `GLENLOCHI` and lost supervision.

**Smallest fix.** Add a bent 16-point strip over an image encoding x and y coordinates. Independently assert interior sampling positions and gradient support along the bend. Catalogue the four-corner approximation.

### G2A-R6-06 — I — MAJOR — C1 acceptance permits reading order based on the first polygon vertex

`scalesr/models/text.py:114–120`, `tests/pixeltair/test_conditioning.py:328–340`, `tests/pixeltair/checks.py:416–439`

The ordering fixtures begin every polygon at its bounding-box minimum. They cannot distinguish bounding-box ordering from ordering by the annotation's first point.

**Fault injection.** I replaced the bounding-box key with `(points[0][1], points[0][0])`.

The order and slot test and the relevant C1 checks passed in all six miniature modes. The oracle fixture ordering was unchanged.

The mutation changed reading order on **44 Real-Text and 60 SA-Text-test images**. On `Canon_001_HR_crop_1`, the sequence changed from `CAMPUS, SMOKING, ON, NO` to `CAMPUS, ON, SMOKING, NO`, changing 77,102 miniature RGB channel values.

**Smallest fix.** Add non-axis-aligned polygons whose first-vertex order conflicts with bounding-box order, including a minimum-y tie requiring the minimum-x tiebreaker. Add the mutation.

### G2A-R6-07 — T — MINOR — OCR eligibility diagnostic accepts a noncanonical split

`tests/pixeltair/gpu_ocr.py:37–38,52–74`, `scalesr/data/satext.py:44–59`

The standalone acceptance-12 diagnostic constructs `SATextDataset` without the new exclusion digest.

The round-5 ID substitution preserves the displayed 118,343-image count while changing 1,811 of the 2,000 deterministically sampled image IDs. An empty exclusion list admits 12 test images into that sample.

This affects the reported eligibility diagnostic. The experiment trainer independently rejects both inputs.

**Smallest fix.** Pass the canonical configuration digest to the diagnostic's dataset constructor and validate the split before sampling.

**Checked and found correct.** Read-only CPU probes confirmed bitwise miniature baseline and empty-branch equivalence against `722e4d1` at 512 and 640, clean conditioning semantics, canonical manifest counts, the source-disjoint 118,343-image training split, released PARSeq checks and strict DINOv3 feature agreement. No GPU or 33 GB base-model load was used. GPU execution and memory headroom remain unverified.

GATE2A_R6_PART_I_VERDICT: FAIL
GATE2A_R6_PART_T_VERDICT: FAIL
