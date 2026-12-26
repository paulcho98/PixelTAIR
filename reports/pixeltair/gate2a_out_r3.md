<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A — Round 2 disposition

- **G2A-06 / G2A-R2-01 — RESOLVED.** `scalesr/models/training.py:77–100`, `scalesr/checkpoint.py:50–82`. Replayed the interpolation trigger. Metadata contained `0.575`, and changing its source or the recognizer contents was rejected. Other frozen networks remain a separate issue below.
- **G2A-07 / G2A-R2-02 — RESOLVED by approved redesign.** `scripts/oracle_text.py:90–110,156–217`. Reused folders and removed options were rejected. An in-memory nine-cell run confirmed that `run.json` preceded model loading and each previous model was released.
- **G2A-R2-03 — RESOLVED.** `scalesr/data/satext.py:33–52`, `scalesr/trainer.py:89–93,232–243`. Changed exclusions and changed annotations independently failed resume validation. The fingerprint describes the constructed dataset.
- **G2A-R2-04 — RESOLVED.** `tests/pixeltair/gpu_training.py:95–96,197–199`, `tests/pixeltair/recording.py:138–150`. The three-step scratch replay passed with maximum EMA LoRA-B magnitude `6.01e-7`. Injecting zero EMA LoRA-B weights failed.
- **G2A-R2-05 — RESOLVED for the reported faults.** `tests/pixeltair/recording.py:43–56,77–100,112–135`. The original combined fault, dropped conditioning alone, omitted OCR terms and detached combined OCR loss were all rejected. Further blind spots are reported below.
- **G2A-R2-06 — RESOLVED.** `tests/pixeltair/gpu_ocr.py:22–29,59–74`. Reproduced 127 readable versus 96 supervised instances across the six above-cap images. Injecting uncapped reporting failed the new test.
- **G2A-R2-07 — RESOLVED.** `tests/pixeltair/checks.py:53–66`, `tests/pixeltair/gpu_training.py:134–138`. Injected inference-only changes to slot, position, visibility, dilation and instance cap were rejected.
- **G2A-R2-08 — RESOLVED.** `tests/pixeltair/test_trainer.py:406–459`. CPU rank replay produced `[False, True, False, True]` on each rank. The averaged gradient differed from the concatenated reference by 0.115%. Single-rank gradients and premature synchronization were rejected.
- **G2A-R2-09 — RESOLVED.** `scalesr/models/text.py:90–102`. Both `assistant` and `<img>` attached at the intended user boundary. The released prompt retained attachment index 364.
- **G2A-R2-10 — RESOLVED.** `scalesr/config.py:35–42,57–58`, `scalesr/instances.py:29–30,48–54`. Replayed the boolean and null triggers successfully. A separate crop-dimension type issue remains below.

## Part B — Findings

### G2A-R3-01 — BLOCKER — A1 reload smoke retains two base models

**`tests/pixeltair/gpu_training.py:119–138`, `scalesr/models/text.py:88`, `scalesr/models/training.py:43–50`**

The new `conditioner` local retains `model._build_t2i_query`, a bound method that keeps the entire first backbone alive. Deleting `model` and collecting garbage cannot release it.

**Trigger.** I instrumented `compare()` with weak references on the miniature model. The first backbone remained alive during both subsequent loads. This affects every A1 smoke.

The released architecture and weight metadata establish a lower bound of **49.27 GiB on the generator GPU even with `--prompt-device cuda:1`**. The second `place_model()` moves its entire model onto the generator GPU before separating the prompt modules. The first model's generation layers and both adapters are still resident. Without separation, the corresponding lower bound is 65.67 GiB.

This prevents the documented 48 GB acceptance run from completing.

**Smallest fix.** Snapshot only the training conditioner's configuration, attachment index and base token IDs. Release the conditioner and model before constructing the next model. Add a weak-reference regression test.

### G2A-R3-02 — MAJOR — Resume still permits replacement of frozen objective networks

**`scalesr/models/training.py:81–100`, `scalesr/checkpoint.py:50–62,104–109,146–155`, `scalesr/trainer.py:107–116`**

The resume identity covers PARSeq, but omits the actual ConvNeXtV2 perceptual weights, DINOv3 discriminator features and base-model contents. The base-model identifier is a constant. The discriminator checkpoint deliberately excludes its frozen features, so resume retains whichever features the current configuration loaded.

**Trigger.** Changing each of `paths.base_model`, `paths.dinov3_weights` and `paths.convnextv2_weights` independently passed `check_resume`. I also tested two shape-compatible ConvNeXt-L feature states with identical restored discriminator heads. Both loaded strictly. The weighted adversarial loss on the same input changed from `0.45073` to `0.39391`.

An operator transferring the experiment to another node can consequently resume with a different objective while retaining the previous optimizer and EMA states. These dependencies fall outside the declared exceptions for optimizer settings, batch size and degradation.

**Smallest fix.** Record and compare content fingerprints for the actual frozen networks and base/tokenizer files. Compute them once before training and permit relocation of identical contents.

### G2A-R3-03 — MAJOR — Training smoke accepts conditioning discarded inside attention

**`tests/pixeltair/recording.py:48–56,118–122`, `tests/pixeltair/gpu_training.py:110–149`, `scalesr/models/slr.py:115–132`**

The recorder observes instance visibility at the entrance to `SLR`. It cannot establish that the gradient-enabled attention computation consumes those keys. The subsequent reload comparison runs under `torch.no_grad()`.

**Trigger.** I injected a fault into `window_attention` that discarded instance columns and their mask only when gradients were enabled. The smoke recorded eight visible instance keys on every forward and passed. The reload comparison also passed, retaining a measured text-effect share of `0.933`.

The resulting A1L1 live checkpoint was **bitwise identical to A0L1 across every saved tensor**. It differed from the correctly conditioned A1L1 checkpoint in 45 tensors.

**Smallest fix.** Add a paired miniature training-step test with identical initialization, inputs, supervision and randomness, switching conditioning alone. Require a measurable difference in the optimizer-bound gradient or resulting update. Include the gradient-enabled attention bypass as a negative test.

### G2A-R3-04 — MAJOR — The OCR gradient assertion can miss an entire loss component

**`tests/pixeltair/recording.py:77–91,128–135`, `tests/pixeltair/test_trainer.py:204–214`**

The recorder permits gradient error up to 25% of the combined OCR gradient. The linearity test scales CE and feature weights together. Neither assertion independently establishes inclusion of each component.

**Trigger.** Using the released PARSeq recognizer, actual SA-Text images, the configured OCR weights and a miniature generator, I detached only `ocr_feat` when forming the generator total. Its scalar value remained logged.

All three training steps and the reload comparison passed. Across eleven supervised micro-batches, the missing feature gradient accounted for approximately 1–4.2% of the combined gradient, comfortably inside the acceptance threshold.

**Smallest fix.** Independently verify that each active, supervised OCR scalar contributes to the generator total with derivative one before accumulation scaling. Add CE-only and feature-only gradient comparisons and individual detachment faults.

### G2A-R3-05 — MINOR — Initialized training smokes accept zero parameter updates

**`tests/pixeltair/gpu_training.py:82–96,118–149`, `tests/pixeltair/recording.py:59–69,138–150`**

The scratch smoke verifies saved parameter updates. The released-initialization smoke checks gradient norms and agreement between two reloads of the same saved weights. It never establishes that training advanced those weights.

**Trigger.** I injected a scheduler that held the learning rate at zero for three A1L1 steps. LoRA gradient norms were `0.522`, `0.621` and `0.558`. Zero live parameter tensors changed. The training smoke and reload comparison both passed.

**Smallest fix.** Compare the live saved LoRA and VES tensors against `train.init_weights` and require actual updates in both groups after warmup.

### G2A-R3-06 — MINOR — Manifest IDs can bypass oracle output isolation

**`scripts/oracle_text.py:113–117,156–169,207–217`**

Manifest validation checks raw ID uniqueness, but those IDs are interpolated directly into filesystem paths. Distinct IDs can resolve to the same destination, and path-containing IDs can escape the cell directory.

**Trigger.** With writes intercepted in memory, `abc` and `./abc` targeted the same files. An ID of `../run` targeted the supposedly immutable `OUTPUT/run.json`. An absolute ID escaped the output directory entirely. The supplied canonical manifests are unaffected.

**Smallest fix.** Before hashing or loading models, require every ID to be a nonempty string consisting of one safe filename component. Reject path separators, absolute paths and colliding output names.

### G2A-R3-07 — MINOR — Floating-point crop dimensions pass validation and crash during training

**`scalesr/config.py:33–34`, `scalesr/losses/ocr.py:75,194–196`**

List equality accepts `[32.0, 128.0]` as equal to `[32, 128]`. Tensor reshaping requires integer dimensions.

**Trigger.** `loss.ocr.crop=[32.0,128.0]` passed configuration validation and resume comparison. The first crop computation raised `TypeError` in `unflatten()` after model initialization.

**Smallest fix.** Require both crop dimensions to be integers before comparing their values, or canonicalize validated dimensions to integers.

### G2A-R3-08 — MINOR — OCR eligibility measurement and training use different matrix precision settings

**`configs/pixeltair/a1l1.yaml:100`, `scalesr/trainer.py:129–130`, `scalesr/losses/ocr.py:90–109,122–129`, `tests/pixeltair/gpu_ocr.py:51–74`**

Training enables TF32 globally. Disabling autocast preserves float32 tensors but does not disable TF32 matrix multiplication. The standalone eligibility probe leaves the default matrix precision unchanged.

**Scenario.** On TF32-capable hardware, a near-tied PARSeq reading can cross the exact-match eligibility threshold between the standalone measurement and training. This is a precision-policy discrepancy established by inspection. Its numerical incidence was not measured on GPU.

**Smallest fix.** Use the same explicit recognition precision policy in training and acceptance 12, preferably strict float32 for PARSeq as specified.

**Checked and found correct.** Read-only CPU probes confirmed bitwise miniature baseline equivalence with `722e4d1` at 512 and 640, causal encoding, masks, anchors, batch invariance, all nine oracle cells, actual manifest counts and shuffle optimality, 118,343 source-disjoint training records, released PARSeq crop and gradient tests, amended OCR normalization and strict DINOv3 feature equivalence. No GPU or 33 GB base-model load was used.

GATE2A_R3_VERDICT: FAIL
