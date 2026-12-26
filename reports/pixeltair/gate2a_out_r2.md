<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A — Round 1 disposition

G2A-01 **RESOLVED** — `scalesr/losses/ocr.py:170–178,195–223`. The 1-versus-13 replay matched concatenated gradients within \(5.54\times10^{-7}\) relative error. Two-rank accumulation also passed.  
G2A-02 **RESOLVED** — `scalesr/data/satext.py:17–19,36–43`. Verified 118,343 retained records, 1,152 excluded and zero shared test sources.  
G2A-03 **RESOLVED** — `scalesr/losses/ocr.py:17–46`, `tests/pixeltair/test_ocr.py:45–69`. The complete white-box crop was exactly white and the gradient at `(299,199)` was zero.  
G2A-04 **RESOLVED** — `scalesr/models/training.py:32–40`. Verified frozen prompt modules and attention parents in eval mode, with trainable generation modules in training mode.  
G2A-05 **RESOLVED** — `tests/pixeltair/checks.py:52–77`, `tests/pixeltair/gpu_training.py:129–165`. The genuine training forward is compared. Injected removal of conditioning and LoRA both failed.  
G2A-06 **NOT RESOLVED** — `scalesr/checkpoint.py:41–63`, `scalesr/models/training.py:77–99`. The original position change is rejected, but effective OCR configuration and experiment identity can still change undetected.  
G2A-07 **NOT RESOLVED** — `scripts/oracle_text.py:89–113,166–193`. Same-row manifest and adapter changes are rejected and missing or damaged PNGs regenerated. Disjoint shards still admit mixed runs.  
G2A-08 **RESOLVED** — `scripts/oracle_text.py:30–70`. Both original triggers passed. Verified minimum possible fixed assignments across both actual manifests.  
G2A-09 **RESOLVED** — `tests/pixeltair/checks.py:204–267,316–332`, `tests/pixeltair/test_conditioning.py:115–154`. All original injected faults, including ignoring the temporal override inside attention, were detected.  
G2A-10 **RESOLVED** — `tests/pixeltair/test_data.py:73–87`, `tests/pixeltair/gpu_training.py:105–115,168–175`. Injected replacement IDs, zero OCR supervision and zero IVPM were rejected.  
G2A-11 **RESOLVED** — `scalesr/config.py:38–39`. Reproduced rejection of the quoted string `"false"` and acceptance of boolean `false`.

## Part B — Findings

### G2A-R2-01 — MAJOR — Resume can change the effective OCR objective

**`scalesr/models/training.py:86–98`, `scalesr/checkpoint.py:41–63`, `scalesr/trainer.py:83–95,113–117`**

`OmegaConf.to_container()` saves unresolved interpolations by default. The resume comparison consequently checks expressions that can evaluate differently. It also explicitly removes the recognizer checkpoint from comparison.

**Trigger.** I configured `loss.ocr.ce=${loss.adversarial}`. The effective CE weight was 0.575, while metadata contained the literal interpolation. Changing `loss.adversarial` to zero passed `check_resume` and disabled CE. Changing `loss.ocr.checkpoint` to another path also passed.

**Smallest fix.** Serialize resolved configuration values. Fingerprint the active recognizer checkpoint and compare its contents on resume, permitting relocation of identical files. Include the other effective generator-loss settings in the resume comparison.

### G2A-R2-02 — MAJOR — Oracle restart validation is confined to the requested shard

**`scripts/oracle_text.py:89–113,166–184`**

The runner applies `--limit` and `--shard` before inspecting existing records. A new invocation can therefore append predictions from a different experiment without encountering any previous completion record.

**Trigger.** With an in-memory two-row manifest, I completed shard `0/2`, changed the manifest in place, then ran shard `1/2`. Both invocations succeeded. The resulting cell contained two different `manifest_sha256` values. An unsharded restart correctly rejected the change.

The base checkpoint is also still identified solely by directory path. Replacing base weights or tokenizer files in place leaves `run` unchanged.

**Smallest fix.** Establish an immutable run fingerprint for the output directory before selecting rows, with atomic creation for concurrent shards. Include an established content identity for the base checkpoint and tokenizer. Reject incompatible partial overwrites.

### G2A-R2-03 — MAJOR — Training split metadata can describe a different dataset from the one actually trained

**`scalesr/data/satext.py:32–43`, `scalesr/models/training.py:77–83`, `scalesr/checkpoint.py:82–84,106–111`**

The dataset reads exclusions once during construction. Each checkpoint independently rereads the exclusion file to generate metadata. The metadata also omits the identity of the underlying annotation dataset.

**Trigger.** Editing the exclusion list during training changes the next checkpoint's fingerprint while the running dataset retains its old membership. I verified this fingerprint change in memory. Resuming against the edited list then passes validation and constructs the new split. Replacing `restoration_dataset.json` with a different split under the same exclusions also passes.

**Smallest fix.** Compute and retain the split fingerprint when constructing the dataset. Include the annotation fingerprint or actual retained IDs. Save this snapshot and compare it with the requested dataset on resume.

### G2A-R2-04 — MAJOR — The HFAID smoke can reject correctly saved weights

**`tests/pixeltair/gpu_training.py:118–165,183–211`, `tests/pixeltair/checks.py:60–68`, `configs/scalesr_train.yaml:83–99`**

The reload assertion requires inference error below half the LoRA effect. HFAID starts with zero LoRA-B weights and uses EMA decay 0.998. After three steps, including a zero-learning-rate warmup step, its EMA adapter can be too small to establish this reference.

**Trigger.** I ran the miniature trainer with the HFAID three-step settings, enlarged source images, real degradation, accumulation and EMA. All three IVPM values and gradient norms were positive. The largest EMA LoRA-B magnitude was \(6.01\times10^{-7}\). Correct reload produced RMS discrepancy 0.00218 against a LoRA effect of 0.00142, failing the assertion. A one-step run has zero LoRA effect by construction.

**Smallest fix.** Restrict the LoRA-relative acceptance-14 comparison to the released-initialization cells. For HFAID acceptance 15, check optimizer progress, IVPM and saved parameter updates directly. This also avoids three unnecessary base-model loads for that smoke.

### G2A-R2-05 — MAJOR — Training smoke accepts a trainer that uses neither experimental intervention

**`tests/pixeltair/gpu_training.py:49–115,118–165`, `tests/pixeltair/test_trainer.py:70–88,114–125`**

The smoke measures OCR terms before their inclusion in the generator objective. It establishes conditioning during a separately reconstructed forward after training. Neither check establishes that the actual optimizer steps used the intended interventions.

**Trigger.** I injected two faults into the miniature trainer simultaneously:

- Discard every conditioning instance immediately before the training forward.
- Compute and log both OCR terms, but omit them from the generator total.

The actual smoke assertions passed two optimizer steps with positive OCR terms and LoRA gradients. The subsequent reload comparison also passed. This would allow an ostensibly A1L1 experiment to execute effectively as A0L0.

**Smallest fix.** Observe nonempty conditioning reaching the backbone during actual training. Assert that the generator total contains the weighted OCR terms and test a supervised training step against the corresponding OCR-disabled gradient.

### G2A-R2-06 — MINOR — Acceptance 12 overreports the supervised share

**`tests/pixeltair/gpu_ocr.py:45–60`, `scalesr/losses/ocr.py:201–211`**

The report labels all correctly read instances as supervised. Training caps supervision at 16 per image.

**Trigger.** In the default seeded 2,000-image sample, I identified six images exceeding the cap and ran the released recognizer on their eligible crops. They contained 127 readable instances, of which 96 could be supervised. For example, `sa_2047181_crop_2` had 29 readable instances but only 16 supervised.

**Smallest fix.** Report readable and supervised counts separately. Accumulate `min(readable_count, max_instances)` per image for the supervised fraction.

### G2A-R2-07 — MINOR — Reload comparison still accepts incorrect conditioning settings

**`tests/pixeltair/checks.py:60–77`, `tests/pixeltair/gpu_training.py:123–165`**

The text-effect projection can remain near one when inference uses the wrong conditioning configuration. The loader's restored options are never compared comprehensively against the training configuration.

**Trigger.** On the miniature model, I changed inference from the think slot to the user slot. The comparison accepted a retained-effect share of 0.875. Enabling position only at inference also passed, with share 0.831.

**Smallest fix.** Assert equality of all effective conditioning options after loading, excluding the deployment device. Add inference-only slot and position mutations to the negative tests.

### G2A-R2-08 — MINOR — The two-process trainer test never exercises accumulation

**`tests/pixeltair/test_trainer.py:31–32,46–55,256–266`, `tests/pixeltair/ocr_distributed.py:27–36`**

The miniature dataset contains four records, one excluded. With batch size two and two processes, Accelerate produces exactly one micro-batch per rank per epoch. Its end-of-loader synchronization fires immediately.

**Trigger.** I verified the sampler produces `[0,1]` and `[2,0]` for the three-record fixture. The separate distributed OCR test manually divides gradients and synchronizes each backward. Neither test exercises the trainer's ordinary two-process accumulation window.

**Smallest fix.** Use at least eight retained records and assert the observed synchronization sequence. Compare an optimizer update against a concatenated reference.

### G2A-R2-09 — MINOR — User-slot attachment can select the assistant suffix

**`scalesr/models/text.py:90–99`**

The user attachment point is derived using `base.rindex(prompt)`. A prompt also found in the fixed assistant suffix selects the later occurrence. The token-prefix assertion can still succeed.

**Trigger.** With the released tokenizer and `prompt="assistant"`, the resulting prefix ended after the assistant-role marker. With `prompt="<img>"`, it included the final image marker. The released restoration prompt is unaffected.

**Smallest fix.** Derive the boundary from the user-message construction or locate the prompt within the user-message span only.

### G2A-R2-10 — MINOR — Additional configuration values silently accept unintended types

**`scalesr/config.py:33–42,51–57`, `scalesr/instances.py:46–48`**

Python booleans satisfy the numeric checks. An enabled OCR loss also permits a null checkpoint through configuration validation.

**Trigger.** I verified acceptance of `loss.ocr.ce=true`, `text.prompt_dropout=true` and `loss.ocr.checkpoint=null`. These respectively produce unit CE weighting, complete conditioning dropout, and a late checkpoint-loading failure.

**Smallest fix.** Reject booleans for numeric weights and probabilities. Require an existing recognizer checkpoint whenever either OCR weight is positive.

**Checked and found correct.** Read-only CPU probes confirmed bitwise miniature default and empty-branch equivalence with `722e4d1` at 512 and 640, causal KV encoding, masks, anchors, global temporal indexes, manifest counts and shuffle optimality, source-disjoint training, frozen recognizer and understanding gradients, OCR gradient flow into LoRA and VES, amended normalization using two threaded DDP ranks with accumulation, and strict DINOv3 conversion within tolerance. No GPU, 33 GB base model or filesystem writes were used.

GATE2A_VERDICT: FAIL
