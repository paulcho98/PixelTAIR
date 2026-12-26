<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A

- **G2A-R3-01 — RESOLVED.** `scalesr/models/text.py:86–93`, `tests/pixeltair/gpu_training.py:121–138`. All four miniature smoke loads and all nine oracle cells released their predecessors. Reintroducing the bound-method retention failed the weak-reference test.
- **G2A-R3-02 — RESOLVED for local weights.** `scalesr/fingerprint.py:5–24`, `scalesr/models/training.py:79–88`, `scalesr/checkpoint.py:50–84`. Changed base, ConvNeXtV2 and DINOv3 contents were rejected. Identical contents and paths resolving to the same files passed. The declared timm-default exception remains.
- **G2A-R3-03 — RESOLVED for the reported bypass.** `tests/pixeltair/recording.py:51–75,149–152`, `tests/pixeltair/test_trainer.py:267–292`. The paired gradient difference was 0.697%. Removing instance columns during training reduced it to zero and failed the smoke.
- **G2A-R3-04 — RESOLVED for individual detachments.** `tests/pixeltair/recording.py:96–118,162–167`, `tests/pixeltair/test_trainer.py:240–252`. The released-PARSeq replay rejected detached feature loss with derivative zero. Independent CE and feature gradient comparisons passed.
- **G2A-R3-05 — RESOLVED for the zero-learning-rate trigger.** `tests/pixeltair/recording.py:170–179`, `tests/pixeltair/test_trainer.py:295–305`. The injected scheduler produced zero changed LoRA tensors out of 42 and was rejected.
- **G2A-R3-06 — RESOLVED.** `scripts/oracle_text.py:93–114,190–192`. Traversal, absolute paths, non-string IDs, case collisions and Unicode-equivalent names were rejected before hashing.
- **G2A-R3-07 — RESOLVED.** `scalesr/config.py:33–36`. Both floating-point and mixed integer/float crop dimensions were rejected.
- **G2A-R3-08 — RESOLVED for recognition forwards.** `scalesr/losses/ocr.py:82–97,110–116,144–152`. Precision-flag restoration passed, including exceptional exit. Removing the feature guard failed the test. The declared backward-pass limitation remains.

## Part B — Findings

### G2A-R4-01 — MAJOR — Resume can misrepresent the initialization and change the experimental seed

**`scalesr/models/training.py:91–112`, `scalesr/checkpoint.py:50–84`, `scalesr/trainer.py:94–107,120–121,179–202`**

The experiment identity omits `train.init_weights` and `train.seed`. Resume overwrites `config.yaml` with the new settings, although it skips initialization and restores the existing checkpoint.

**Trigger.** I trained the miniature from scratch, then resumed with an initialization file specified. Resume succeeded, the recorded configuration now named that file, and the checkpoint metadata remained identical. Every one of the 46 original scratch checkpoint tensors differed from the initialization file.

Changing the seed from 123 to 124 also passed. At resumed step 500, this changed the sampler sequence, prompt-dropout decisions and seeded OCR subset.

An operator resuming the wrong folder can consequently misidentify a scratch experiment as a released-initialization experiment or silently change the sampling regime.

**Smallest fix.** Store and compare the initialization content hash, with an explicit scratch marker, and the effective training seed. Preserve the original experiment configuration across resume.

### G2A-R4-02 — MAJOR — Training smoke accepts loss of spatial binding

**`tests/pixeltair/recording.py:51–75,146–152`, `tests/pixeltair/test_trainer.py:267–292`, `tests/pixeltair/checks.py:294–314`**

The new gradient observation establishes that instance values influence training. It does not establish which image queries can see them. The direct binding test runs under inference mode.

**Trigger.** I replaced `bind` visibility with `all` inside gradient-enabled attention only, preserving padding exclusion. The complete miniature A1L1 smoke, reload comparison and paired conditioning test passed.

The resulting live checkpoint was **bitwise identical to the `all` control**, and differed from correct `bind` training in 45 of 46 tensors. The reload test retained a text-effect share of 0.927.

This would train a different intervention from the specified A1 cell.

**Smallest fix.** Exercise first-layer binding with gradients enabled. Differentiate outputs restricted to outside an instance's cells against that instance's cached values, require exactly zero outside and a nonzero contribution inside, and include the injected visibility fault.

### G2A-R4-03 — MAJOR — Fully detached supervised micro-batches disappear from the OCR assertions

**`tests/pixeltair/recording.py:96–118,121–127,158–167`**

The recorder creates derivative and gradient observations only when an OCR scalar already requires gradients. It compares the lengths of those two filtered collections without reconciling either against the supervised micro-batches.

**Trigger.** Using actual SA-Text images, released PARSeq, the configured OCR weights and four-way accumulation, I detached both OCR terms on non-synchronizing micro-batches before returning them from `OCRLoss`.

All three optimizer steps and the reload comparison passed. The recorder reported 12 supervised micro-batches but checked gradients for only three. **35 of 45 supervised instances contributed no OCR gradient.** All 46 live checkpoint tensors differed from the clean replay.

**Smallest fix.** Require one OCR observation per generator micro-batch and exactly one complete derivative and gradient observation per positive supervised count. Assert that every enabled term requires gradients before filtering. Add the non-synchronizing detachment fault.

### G2A-R4-04 — MAJOR — Resume permits a changed objective implementation

**`scalesr/models/training.py:91–112`, `scalesr/checkpoint.py:50–84`, `scalesr/trainer.py:90–96`**

The newly expanded experiment identity covers configuration and frozen weights, but contains no training-code identity. Editing objective code between runs is explicitly within the operating assumptions.

**Trigger.** I substituted the earlier per-instance OCR normalization for the amended per-image normalization using identical configuration, weights and inputs. Weighted CE changed from `0.22785` to `0.62659` and feature loss from `0.00912` to `0.02508`. The generated metadata was identical, and `check_resume` accepted it.

A resumed experiment can mix incompatible objective definitions with no indication in its checkpoints.

**Smallest fix.** Record a fingerprint of the training-relevant source files and compare it on resume, or introduce an explicitly maintained objective-version identifier covering semantic changes.

### G2A-R4-05 — MINOR — The update check can mistake incorrect initialization for optimization

**`tests/pixeltair/recording.py:170–179`, `tests/pixeltair/gpu_training.py:75–99`**

The comparison assumes the trainer actually started from the supplied tensors.

**Trigger.** I left VES at fresh initialization while loading LoRA correctly and held the VES learning rate at zero. The smoke reported three of four VES tensors updated and passed reload. The final VES output-layer weight remained exactly zero, against a maximum absolute initialization-file weight of `0.311`.

**Smallest fix.** Verify both parameter groups against the initialization file immediately before optimization, then compare saved tensors against that verified starting state.

### G2A-R4-06 — MINOR — Scratch SA-Text smoke always fails its IVPM assertion

**`tests/pixeltair/gpu_training.py:96–99,155–161`, `tests/pixeltair/recording.py:182–188`**

The smoke selects its two-view IVPM assertion solely from whether initialization weights are supplied.

**Trigger.** A three-step miniature A1L0 run with `train.init_weights=null` produced finite losses and nonzero gradients, then failed with `the two views were always identical`. SA-Text correctly logged zero IVPM throughout.

**Smallest fix.** Branch the IVPM assertion on `data.kind`, independently of the initialization check.

**Checked and found correct.** Read-only CPU probes confirmed bitwise miniature baseline equivalence at 512 and 640, causal encoding, masks, anchors, batch invariance, all nine oracle cells, canonical manifest counts, 118,343 source-disjoint training records, released PARSeq crop and gradient checks, and strict DINOv3 feature agreement. No GPU or 33 GB model load was used.

GATE2A_R4_VERDICT: FAIL
