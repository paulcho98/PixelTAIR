<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A

- **G2A-R4-01 — NOT RESOLVED.** `scalesr/experiment.py:27–34,62–69`. Direct initialization and seed changes are rejected, but a dotted YAML key can conceal a changed effective seed. See G2A-R5-01.
- **G2A-R4-02 — RESOLVED.** `tests/pixeltair/checks.py:151–201,339–361`, `tests/pixeltair/recording.py:189–205`. Injecting gradient-only `bind → all` failed with an outside-region gradient of 19.625.
- **G2A-R4-03 — RESOLVED.** `tests/pixeltair/recording.py:129–162,174–186,208–227`. Detaching both supervised OCR terms on non-synchronizing micro-batches was rejected.
- **G2A-R4-04 — RESOLVED.** `scalesr/experiment.py:37–38,62–83`, `scalesr/trainer.py:90–98`. Substituting the earlier OCR normalization in the in-memory source fingerprint changed the digest and prevented resume.
- **G2A-R4-05 — RESOLVED.** `tests/pixeltair/recording.py:109–112,240–257`. Skipping VES initialization while suppressing its learning rate was rejected against three differing initial tensors.
- **G2A-R4-06 — RESOLVED.** `tests/pixeltair/recording.py:230–239`. Scratch SA-Text completed the miniature replay with zero IVPM and passed the progress checks.

## Part B — Findings

### G2A-R5-01 — MAJOR — Configuration flattening can conceal a changed experiment

**`scalesr/config.py:63–66`, `scalesr/experiment.py:27–34,62–69`**

OmegaConf accepts literal dotted keys in YAML. The identity flattener gives these the same names as nested configuration leaves, silently retaining whichever value occurs last.

**Trigger.** I started miniature training with the CLI override `train.seed=124`. On resume, I moved that override into the YAML as a top-level `train.seed: 124`, leaving the nested default at 123.

Resume succeeded. Both checkpoint identities reported seed 124, while the trainer actually used 123. All 46 live checkpoint tensors differed from the correct continuation.

I reproduced the same bypass with `text.position`. The resumed checkpoint recorded `experiment["text.position"] = true` alongside `text["position"] = false`. Forty-five of 46 tensors differed.

**Smallest fix.** Reject literal dotted mapping keys in the input YAML before merging overrides. Make flattening reject duplicate resulting names as a second safeguard. Add both resume triggers to the regression tests.

### G2A-R5-02 — MAJOR — A fresh training run can silently include test images

**`scalesr/data/satext.py:33–52`, `scalesr/trainer.py:90–93,140–141`, `tests/pixeltair/test_data.py:73–89`**

The production dataset accepts an exclusion list whenever at least one listed ID matches. The independent canonical split verification exists only in acceptance tests. The new identity faithfully preserves an incorrect initial split.

**Trigger.** Against the actual 119,495-record dataset, I substituted `sa_100000_crop_2` for test ID `sa_827622_crop_0` in the exclusion input in memory. Dataset construction succeeded and reported exactly **118,343 images and 1,152 exclusions**, while retaining `sa_827622_crop_0` for training.

An operator transferring an incorrect exclusion file to the training node would see the expected log counts. An empty exclusion file is also accepted.

**Smallest fix.** For the canonical SA-Text experiment, verify the sorted exclusion-ID digest already pinned in `test_data.py:84–85` and verify source disjointness before training. Preserve support for arbitrary miniature datasets separately.

### G2A-R5-03 — MAJOR — Acceptance permits OCR supervision against the wrong transcription

**`tests/pixeltair/test_ocr.py:128–137,236–244`, `tests/pixeltair/recording.py:208–227`, `scalesr/losses/ocr.py:221–240`**

The OCR checks establish gradient connectivity and supervised counts but do not independently establish the correspondence between retained polygons and target strings.

**Fault injection.** I introduced a realistic filtering-index error at `ocr.py:227`, retaining the correct polygons while taking the first `len(keep)` transcriptions.

With actual SA-Text images, released PARSeq, four-way accumulation and a three-step miniature A1L1 smoke:

- **12 of 45 supervised crops received incorrect labels.**
- All 46 live checkpoint tensors changed.
- The training and reload checks passed, with a reload text-effect share of 0.918.
- All 13 single-process OCR tests passed with both random and released recognizer weights.

The distributed OCR fixture disables readability filtering and stays below the cap, so this mutation leaves its inputs unchanged.

**Smallest fix.** Add a deterministic readability fixture retaining nonconsecutive instances across multiple images. Independently construct the expected crop–transcription pairs and compare the weighted CE and prediction gradients against them. Repeat with a seeded cap.

### G2A-R5-04 — MAJOR — Acceptance permits incorrect spatial anchors in later batch samples

**`tests/pixeltair/checks.py:529–574,608–619`, `tests/pixeltair/recording.py:189–205`, `scalesr/models/text.py:223–235`**

The independent rotary-position check uses one image. Batch invariance runs without positioning. The explicit attention reference consumes the already-constructed prefix, and gradient reachability verifies visibility without establishing the spatial indices of its keys.

**Fault injection.** I introduced a batch-offset error when constructing anchors, restarting the index into the flattened instance list for each image. Later images consequently received earlier images’ anchors while retaining correct masks and transcriptions.

All four float32 conditioning modes and both bfloat16 modes passed. The three-step miniature A1position smoke using actual SA-Text and released PARSeq also passed, including reload with a text-effect share of 0.940. All 46 live tensors differed from the clean run.

The second sample’s positioned keys differed from its standalone encoding in every miniature layer.

**Smallest fix.** Extend `Checks.position` to a heterogeneous batch with distinct anchors, unequal instance counts and an empty sample. Compare each instance against independently calculated rotations and its standalone encoding.

### G2A-R5-05 — MAJOR — Oracle acceptance permits a mislabeled visibility intervention

**`scripts/oracle_text.py:19–30`, `tests/pixeltair/test_data.py:187–205`, `tests/pixeltair/test_oracle.py:179–206`**

The oracle tests validate cell names, selection and some output differences. They never independently verify the complete cell-to-conditioning mapping. In particular, no output assertion distinguishes C3 from C2.

**Fault injection.** I changed C3 from `focus` to `all`. The oracle selection, shuffle and complete nine-cell miniature end-to-end tests passed.

C2 and C3 produced identical images for all three fixtures. Restoring the correct C3 changed 643,553 RGB channel values on the multiple-instance fixture. The reported focus effect would therefore be artificially zero. The separate conditioning tests construct their own configurations and cannot detect this table error.

**Smallest fix.** Define the expected nine-cell mapping independently in the tests and compare every effective mode, slot, visibility and position setting against it. Include output contrasts for C3, C6 and C4u.

### G2A-R5-06 — MINOR — HFAID smoke rejects relocated inputs

**`tests/pixeltair/gpu_training.py:183–201`**

The HFAID path validates the default A0L0 configuration before applying the supplied HFAID directory and weight overrides. It also appends default loss-network paths after user overrides.

**Trigger.** I simulated a node without the default SA-Text mount and supplied explicit HFAID, base-model and loss-network paths. The HFAID configuration passed direct validation, but the smoke stopped because the unrelated default SA-Text directory was missing.

**Smallest fix.** Read the PixelTAIR defaults without validating unrelated paths, apply user overrides last, and validate the final HFAID configuration once.

**Checked and found correct.** Read-only CPU probes confirmed bitwise miniature baseline equivalence at 512 and 640, empty-instance equivalence, clean conditioning semantics, unchanged optimization under the new probes, operational-key acceptance, canonical manifest counts and source-disjoint training split, released PARSeq checks, and strict DINOv3 feature agreement. GPU execution and memory headroom remain unverified. No GPU or 33 GB base-model load was used.

GATE2A_R5_VERDICT: FAIL
