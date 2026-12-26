<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

# Gate 2A review

## Findings

### G2A-01 — BLOCKER — Distributed OCR loss has the wrong instance weighting

**`scalesr/losses/ocr.py:179–190`, `scalesr/trainer.py:180–196`**

Each rank independently averages its eligible instances. DDP subsequently averages those rank-local gradients equally. Gradient accumulation introduces the same problem across microbatches. This violates §4.5's per-eligible-instance averaging for the effective training batch.

**Trigger.** I reproduced this with real SA-Text crops and the released PARSeq checkpoint on CPU. Two batches had 1 and 13 eligible instances respectively. Their weighted CE losses were approximately 0.0020 and 0.0002. Averaging those gives 0.0011, whereas evaluating all 14 instances together gives approximately 0.0003. A rank with zero eligible instances also halves the other rank's OCR contribution.

**Smallest fix.** Reduce eligible counts across ranks and scale each local mean by `world_size * local_count / global_count`, handling global zero explicitly. For effective-batch averaging, determine the denominator across the accumulation window as well. Add an uneven-count distributed gradient test against a concatenated reference batch.

### G2A-02 — MAJOR — The specified split leaks near-duplicate text into training

**`scalesr/data/satext.py:28–34`, `configs/pixeltair/satext_test_ids.txt:592`**

The exact ID exclusion is implemented correctly. The scientific split itself has a problem. I found **143 test images with sibling crops from the same source in training**, comprising 152 additional training records.

**Trigger.** Test image `sa_927710_crop_0` and training image `sa_927710_crop_2` contain nearly identical renditions of `Ritter` and `SPORT`. After estimating the image alignment, their corresponding text boxes have grayscale correlations of approximately 0.984 and 0.985. The corresponding polygon coordinates agree to within one pixel on average.

This follows the literal 118,495-record contract. It undermines an interpretation of the trained results as source-independent generalization.

**Smallest fix.** Amend the split contract to exclude every training crop sharing the source identifier before `_crop_` with any test image. Update the expected training count to 118,343. If the published split must remain unchanged, explicitly disclose the overlap and additionally report results on the source-disjoint subset.

### G2A-03 — MAJOR — OCR crops read outside the requested box

**`scalesr/losses/ocr.py:35–37,56–64`, `tests/pixeltair/test_ocr.py:37–48`**

For upsampling, the sampling grid crosses the source box's outer pixel centers. `padding_mode="border"` only protects the entire image boundary. The result differs from bilinearly resizing the extracted rectangle, contrary to §6.11.

**Trigger.** I placed a constant-white 64×16 rectangle at `(300,200)–(364,216)` on a black image. Its 128×32 crop should be entirely white. The implementation produced a corner value of **0.5625**, with 316 affected output pixels per channel, and a nonzero gradient at `(299,199)`. Over 141,000 training polygons have bounding boxes smaller than the target crop in both dimensions.

The test explicitly removes two pixels from every edge before comparing, concealing this discrepancy.

**Smallest fix.** Restrict sampling to the source box's pixel-center extent for rectangles, with corresponding half-pixel edge handling for rectified strips. Compare the complete upsampled crop and test its gradient support.

### G2A-04 — MAJOR — The understanding branch remains in training mode

**`scalesr/models/training.py:19–26`, `scalesr/third_party/sensenova_u1/modeling_qwen3.py:491–499`**

`model.train()` recursively sets the frozen understanding modules and their attention parents to training mode. No subsequent call restores evaluation mode. `torch.no_grad()` does not change module mode.

**Trigger.** I instantiated an in-memory miniature model through `training_model`. Every module returned by `prompt_modules` had `training=True`, as did `self_attn`. The released configuration has attention dropout zero, which presently limits numerical impact. A nonzero dropout setting would make the cached prefix and instance encodings stochastic.

This directly violates §4.1.

**Smallest fix.** Keep the understanding stack in evaluation mode after enabling generator training. Explicitly enable the generation-specific trainable children and SLR checkpointing as necessary. Include attention parent modes in the frozen-network assertions.

### G2A-05 — MAJOR — Acceptance 14 bypasses the actual training-forward comparison

**`tests/pixeltair/gpu_training.py:108–135,144`, `tests/pixeltair/test_trainer.py:123–140`, `tests/pixeltair/checks.py:23–27`**

The GPU script computes the ordinary training output, prints its discrepancy, then asserts against a second model whose rotary frequencies were manually rounded for inference. The CPU test also changes the frequencies before comparing.

The tolerance permits a maximum error of 10% of the largest reference magnitude anywhere in the output.

**Trigger.** On an in-memory miniature model with nontrivial LoRA and VES weights, completely removing conditioning from the inference forward produced a relative maximum error of only 1.17% against the conditioned reference. The current 10% assertion accepts it.

**Smallest fix.** Assert against the genuine training forward. Retain the rounded-frequency comparison as a diagnostic. Establish a justified numerical tolerance and separately compare the conditioned-minus-unconditioned output, so that losing conditioning fails the test.

### G2A-06 — MAJOR — Resume can silently change the experimental cell

**`scalesr/trainer.py:81–87,150–162`, `scalesr/checkpoint.py:92–119`**

Resume loads parameters and optimizer state without checking the saved conditioning or OCR configuration. The current configuration overwrites the run's `config.yaml` before checkpoint validation.

**Trigger.** Start A1L1 with `text.position=true`, then resume the same output directory with the original YAML and omit that override. The checkpoint shapes still match, training continues with position disabled, and subsequent weights describe a different experiment.

**Smallest fix.** Before overwriting the configuration or loading optimizer state, compare the checkpoint's experiment-defining metadata against the requested configuration. Reject incompatible changes to text conditioning, OCR supervision, model settings and dataset split. Permit operational changes such as the output device and maximum steps.

### G2A-07 — MAJOR — Oracle restart can silently mix predictions from different runs

**`scripts/oracle_text.py:113–127,137–141`**

The restart check identifies the manifest and weights solely by their resolved paths. It also treats an existing JSON file as conclusive evidence of a completed prediction.

**Trigger.** Regenerate a manifest in place after correcting polygons or strings, then resume a partially completed oracle directory. Existing rows retain their old conditioning while remaining rows use the corrected annotations. Similarly, replacing weights at the same path goes undetected. A deleted PNG with a surviving JSON is skipped.

**Smallest fix.** Record and validate content fingerprints for the manifest, weights and effective cell configuration. Check the PNG exists and is readable before skipping. Invalidate the previous completion record before overwriting an image.

### G2A-08 — MINOR — C5 does not guarantee a derangement and shuffles before selection

**`scripts/oracle_text.py:28–49,70–78`**

The 1,000 random attempts provide no guarantee of finding a feasible derangement. Shuffling also precedes polygon filtering and the conditioning cap.

**Trigger.** With seed `0`, ID `a`, and seven `A` strings followed by seven `B` strings, I obtained two fixed strings despite a perfect derangement being possible. With one on-image `A` and one off-image `B`, C5 conditions the visible polygon on `B` and records `shuffled=true`, although C4 had only one usable instance.

For the actual manifests and default seed, I found **no avoidable fixed strings**. Real-Text has 400 shuffled images, 392 fully deranged. SA-Text has 457 shuffled images, 439 fully deranged. The remaining cases have unavoidable duplicate-string collisions.

**Smallest fix.** Select conditioning instances first, then use a constructive permutation grouped by string and rotated by the largest group size, with seeded tie-breaking. Record the number of changed and fixed assignments.

### G2A-09 — MINOR — Several conditioning tests accept incorrect positional semantics

**`tests/pixeltair/checks.py:132–144,165–192,212–236`, `tests/pixeltair/gpu_conditioning.py:22`**

The tests primarily establish invariance or that some change occurred. They lack independent references for several essential mechanisms.

**Trigger.** Using in-memory fault injection on the miniature model, I confirmed that:

- Removing the `global_seq` temporal override passes both batch invariance and finiteness.
- Reversing the row and column anchors at the conditioner call site passes the position test.
- Encoding instances eight tokens before the correct attach point passes independence and token checks.

The shared 5%-of-global-maximum tolerance further weakens detection of localized errors.

**Smallest fix.** Compare each branch's real KV tokens against a separately encoded causal sequence `P[:n] + instance`. Check the actual per-sample temporal indexes against independently tokenized query lengths. Compare each instance's final anchored keys against the native formula using independently calculated asymmetric polygon anchors.

### G2A-10 — MINOR — The exclusion and training smoke assertions are incomplete

**`tests/pixeltair/test_data.py:65–67`, `tests/pixeltair/gpu_training.py:88–99,145–166`**

The exclusion-list test verifies only cardinality and uniqueness. The GPU test compares the dataset against that same supplied list. Neither establishes equality with evaluator IDs.

The GPU smoke also accepts an L1 run with zero OCR supervision throughout, and its default HFAID smoke uses 512×512 SA-Text images, resulting in identical view origins.

**Trigger.** Substitute another 1,000 valid training IDs for the committed list. Both exclusion assertions can still pass. A broken readability gate rejecting every crop likewise passes the GPU smoke's finite-loss checks.

**Smallest fix.** Compare the committed IDs with the evaluator's image IDs or an independently established fingerprint. Require positive supervision and nonzero OCR terms across the L1 smoke. Use larger source images for the HFAID smoke and check that IVPM is exercised.

### G2A-11 — MINOR — OCR readability accepts misleading configuration values

**`scalesr/config.py:28–37`, `scalesr/losses/ocr.py:171`**

`require_gt_readable` is used as a truth value without validating its type.

**Trigger.** I verified that `loss.ocr.require_gt_readable="false"` passes configuration loading as the string `"false"`, which evaluates to true. The intended eligibility ablation silently retains the readability gate.

**Smallest fix.** Require a boolean, following the existing validation for `text.position`.

## Declared departures

- **a — Acceptable.** Single-process prompt-device placement satisfies the local smoke requirement. Ordinary two-process training remains available.
- **b — Acceptable.** Explicit rejection of unsupported CUDA flex attention follows §4.2. The dense large-grid path remains available.
- **c — Acceptable.** `BranchCache` constructs concatenated attention inputs without updating the shared prefix. I verified causal-reference equivalence on CPU.
- **d — Acceptable.** Empty and off-image filtering and the conditioning-only cap are reasonable. C5 must apply the same selection before permuting.
- **e — Acceptable.** The think-slot formatting preserves the specified attach point and places the list inside the think block.
- **f — Acceptable.** Keeping the complete prediction set with an explicit shuffle flag supports paired evaluation. G2A-08 covers the remaining permutation issue.
- **g — Partly defective.** Arc-length parametrization, bilinear sampling, teacher forcing, unclamped normalized predictions and conservative polygon rejection are defensible. The crop boundary discrepancy in G2A-03 fails acceptance 11.
- **h — Acceptable.** Two single-view images per device and common released initialization provide consistent starting conditions across the four cells.
- **i — Acceptable.** `prompt_device` is a deployment setting. The unused LM head is unnecessary for prefix and instance KV encoding.
- **j — Acceptable as provisional.** The weights are clearly identified as guesses. Their actual contribution needs measurement after fixing distributed normalization.

**Rotary discrepancy — Confirmed, pre-existing.** `scalesr/models/backbone.py:186–188` rounds `inv_freq` to BF16, while `scalesr/models/training.py:31` preserves FP32 buffers. With the released configuration, I measured a maximum temporal frequency error of 0.00048238, corresponding to 0.1804 radians at index 374, and a maximum spatial phase error of 0.00268 radians at index 15. Branch tokens generally have smaller relative temporal separations from image queries than early prefix tokens, so they are not inherently more sensitive. Longer `global_seq` prompts can increase the discrepancy. Preserve released C0 behavior and explicitly validate the ordinary training-to-inference difference.

**Checked and found correct.** CPU-only, read-only probes confirmed bitwise miniature-model default and empty-branch equivalence with `722e4d1`, attach lengths 371/364, causal branch KV equivalence, visibility and padding semantics, anchor rotation, global prefix lengths, the 847/1,000 manifest images and 2,206/2,168 SA-Text counts, exact exclusion of all 1,000 evaluator IDs, PARSeq checkpoint loading and teacher-forced CE alignment, detached targets, frozen gradients, nonzero LoRA gradients, single-view IVPM skipping and strict DINOv3 conversion with all three stages within tolerance. No GPU or 33 GB base model was used.

GATE2A_VERDICT: FAIL
