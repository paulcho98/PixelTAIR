# Spec: text-aware ScaleSR — localized text conditioning (A) × OCR loss (L)

Status: revision 3. Gate 1 PASSED at round 2 (Codex gpt-6.3-astra xhigh, 2026-12-23;
outputs in `gate1_out_r1.md`, `gate1_out_r2.md`); round-2 findings G1-G3 folded in.
Repo: `/work/ScaleSR`, branch `pixeltair-c1` off `722e4d1`.

Manifest schema shared by the oracle runner and the evaluation harness (one JSON object
per line): `{"id": str, "lq": path, "hq": path, "evaluator_filename": "<id>.png",
"instances": [{"text": str, "polygon": [[x, y], ...]}]}`, polygons in 512x512 output
coordinates, instances exactly as in the evaluator ground truth (unfiltered; filtering is
applied by the consumer). Predictions for a cell live in `<out>/<cell>/<id>.png`.
Scope: contracts, cells, acceptance criteria for the 2x2 {A off/on} x {L off/on}, a
training-free oracle for A, and a training path that runs on a separate 80 GB node.
Not in scope: read-back loss through the understanding branch, stage 2 (text spotting),
mixed HFAID+SA-Text training, character-level placement, LoRA on the understanding
branch, `position` above 512x512.

Changes from revision 1 (Gate 1 round 1 findings, all verified):
F1 think-slot attach point; F2 self-attention wording; F3 image-column wording;
F4 exclude the 1,000 test images from SA-Text training; F5 take test strings from the
original annotations; F6 score Real-Text on exactly the 847 manifest images.
New: section 4.5 (OCR loss), DINOv3 weight conversion, 2x2 training configs.

## 1. Questions being answered

(a) Zero-shot, with the released weights: does giving ScaleSR the ground-truth text and
location of each text instance change the text fidelity of its restoration?
(b) After stage-1 training on SA-Text: the 2x2 of localized text attention and OCR loss.
The same code path serves both.

## 2. Terms

- **base prefix `P`**: the token ids ScaleSR builds today (`_build_t2i_query(prompt,
  SYSTEM_MESSAGE_FOR_GEN, "<think>\n\n</think>\n\n<img>")`, 374 tokens for the released
  prompt) and their cached keys/values.
- **instance**: `{"text": str, "polygon": [[x, y], ...]}` in output-pixel coordinates
  (SA-Text polygons: 16 points, 8 along the top edge in reading order, then 8 along the
  bottom edge in reverse). Conditioning and loss code only ever receive `list[instance]`.
- **cells(k)**: the 32-px token cells touched by the rasterized polygon of instance k,
  dilated by `text.dilate` cells. **text region**: union of cells(k).
- **anchor(k)**: (min row, min col) over cells(k).

## 3. Config (new sections; defaults reproduce current behaviour exactly)

```yaml
text:
  mode: none              # none | global_seq | branch
  visibility: all         # branch only: all | focus | bind
  position: false         # branch only: anchor instance keys at anchor(k)
  slot: think             # think | user
  template: ' "{text}"'   # branch: per-instance wrapper
  global_template: ' The image features the texts {list}.'   # global_seq; list = "A", "B"
  dilate: 0
  max_instances: 32       # after filtering: ASCII 32..126, len <= 25
  instance_dropout: 0.0   # training only, per instance
  prompt_dropout: 0.0     # training only, drops all instances of a sample
  prompt_device: null     # optional device for the frozen understanding branch
loss:
  ocr:
    ce: 0.0               # weight: recognition cross-entropy against the transcription
    feat: 0.0             # weight: L1 between recognizer encoder features, output vs GT crop
    recognizer: parseq
    checkpoint: weights/parseq-bb5792a6.pt
    crop: [32, 128]
    require_gt_readable: true
data:
  kind: hfaid             # hfaid (existing two-view dataset) | satext
  exclude_ids: null       # file of image ids removed from training
train:
  init_weights: null      # optional ScaleSR weight file to initialise LoRA + VES from
```

## 4. Contracts

### 4.1 Understanding-branch encoding
- When `text.mode != none` the understanding-branch weights are kept (today
  `release_prompt_weights` frees them after the first cache); they stay frozen, eval, no grad.
- The base prefix cache is computed once, exactly as today, and is never altered.
- **branch**: each instance is tokenized with `template` and encoded as its own branch:
  its tokens attend to `P[:n]` and to their own current and earlier tokens only; no token
  of `P` and no other instance attends to them. `n` is the attach point: for
  `slot: think` the end of `<think>\n\n` (n = 371 for the released prompt; the tokenizer
  merges the two newlines into one token, so `<think>\n` is not a token-prefix of `P`),
  for `slot: user` the end of the user prompt text (n = 364). Temporal indexes continue
  from `n`; spatial indexes are (0, 0). The implementation must assert that the tokens of
  the attach-point string are a token-prefix of `P`.
  Reference pattern for appending tokens to a cache with an explicit mask:
  `NEOChatModel._append_text_tokens_to_cache`. Slicing the base cache to `P[:n]` is valid
  because text tokens are strictly causal (`create_block_causal_mask`).
- **global_seq**: the instance texts (reading order: top-to-bottom, left-to-right by bbox)
  are written into the query with `global_template` — into the user prompt for
  `slot: user`, into the think block for `slot: think` — and the whole query is encoded
  as one causal sequence, as existing methods do. No masking, no position.

### 4.2 Generation-side attention
- Keys per sample: `[base prefix | instance tokens (padded) | image tokens]`, one joint
  softmax, as today. Instance masking never changes which base or image columns a query
  sees (above grid 16 the image columns keep the existing sliding window). For an image
  query `i` and a real token `j` of instance `k`:
  `all`: visible; `focus`: visible iff `i` is in the text region;
  `bind`: visible iff `i` is in cells(k). Padding columns are never visible.
- Grid <= 16 (512x512; training and the oracle): the current path calls
  `native._flash_or_sdpa`, which takes no mask. Add a masked path. When a batch has no
  instance tokens, the existing call must be used unchanged.
- Grid > 16 (inference only): masks go through the text partition (`dense_partition`
  already takes `mask`). Any path that cannot honour instances (flex / `FastSLR` /
  offload, or `position` at grid > 16) must raise, never silently ignore them.
- **position**: for instance k, rotate the row and column sub-vectors of its cached keys
  by anchor(k) with that layer's `rotary_emb_hw`, i.e. the instance's keys carry spatial
  index anchor(k) instead of (0, 0). Values are untouched. Done on the generation side,
  after the understanding pass (never inside it). anchor = (0, 0) must be a no-op.
- **global_seq** prefixes differ in length per sample; each sample's image tokens must use
  that sample's own prefix length as temporal index. Result for a sample must not depend
  on what else is in the batch.

### 4.3 Data and training
- `data.kind: satext`: a dataset over
  `/mnt/sdb/text_restoration/tair_published/sa_text/restoration_dataset.json` + `images/`
  (512x512), degraded with the existing `Degradation`, **one view per image**; returns
  `hq`, `lq`, `instances`. No geometric augmentation. With one view the IVPM term is
  skipped (not computed on a duplicated view) and logged as 0. `data.kind: hfaid` is
  today's path, unchanged.
- `data.exclude_ids`: all 1,000 SA-Text-test images are present in
  `restoration_dataset.json` (119,495 records). The test id list is committed under
  `configs/pixeltair/`. Amended after Gate 2 round 1 (finding G2A-02, verified): 152
  further training records are crops of the same source image (the id before `_crop_`)
  as 143 test images. Every record whose source matches the source of a listed test id
  is excluded, leaving 118,343 training records.
- Instance / prompt dropout are applied in the trainer or dataset, training only.
- `train.init_weights` loads LoRA + VES from a ScaleSR weight file before step 0
  (discriminator starts fresh; EMA starts from the loaded weights).
- Weight metadata (`weight_config`) records the `text` and `loss.ocr` sections;
  `load_model` restores `text`. Resume and two-process `accelerate` training keep working.
- `text.prompt_device` lets the understanding branch live on another device than the
  generator (needed for local 48 GB smoke tests; optional on the training node).
- DINOv3 ConvNeXt-L for the discriminator: the gated original `.pth` is not available.
  `scripts/convert_dinov3_timm.py` converts the ungated timm weights
  (`weights/timm_convnext_large.dinov3_lvd1689m/model.safetensors`) to the key layout
  that `DINOFeatures` loads with `strict=True`.
- Four training configs under `configs/pixeltair/`: A0L0, A1L0, A0L1, A1L1, where
  A1 = `text.mode: branch, visibility: bind` (with `position` as one further switch and
  `prompt_dropout: 0.2`), L1 = `loss.ocr` on. Plus a short runbook for the training node
  listing every weight file and dataset path the run needs.

### 4.4 Inference and the oracle runner
- `ScaleSR.predict(pixels, content_hw, instances=None)` and `__call__(..., instances=None)`.
  ScaleSR-Full has no understanding branch: `text.mode != none` there raises a clear error.
- `scripts/oracle_text.py`: runs one named cell over a manifest (`jsonl`: id, LQ path,
  instances in 512x512 output coordinates), writes `<id>.png` and `<id>.json` (seconds,
  instances used, tokens, config), with `--limit` and `--shard`. Deterministic.
- Manifests: Real-Text from
  `/collaborator/Agent/results/scalesr_realtext_v1/manifest.jsonl` (847 rows;
  read-only reference). SA-Text-test: image ids and polygons from the evaluator ground
  truth `/work/TAIR_eval/gt_data/samtext/dataset_coco_png.json`, joined by
  id and polygon to `restoration_dataset.json` for the original strings (the evaluator's
  `rec` field drops non-ASCII characters): 2,206 instances, 2,168 eligible after the
  filter. LQ in `/mnt/sdb/s20_ds1_text_restoration/tair_published/sa_text/test/LQ_lv{1,2,3}`
  (128x128, x4).
- Scoring: both spotters score exactly the manifest ids. For Real-Text that means the
  847-image ground truth (`TAIR_eval/gt_data/real_benchmark_oct/dataset_test.zip`); the
  July archive that TESTR is configured to read has 932 entries. Scoring is driven by
  wrapper scripts that import the `TAIR_eval` repos in their own conda envs and pass the
  ground-truth path explicitly; the `TAIR_eval` repos are not edited.
  Reference pattern (read-only): `/collaborator/Agent/scalesr_realtext/evaluate.py`.

### 4.5 OCR loss
- Added to the generator objective as `loss.ocr.ce * L_ce + loss.ocr.feat * L_feat`; both
  weights 0 means the recognizer is never loaded. Computed on the final output (after
  VES), like the existing terms. Independent of `text.mode` (the A0L1 cell).
- **Crops**: for each instance, a differentiable rectified crop of size `crop` sampled
  with `grid_sample` from a grid interpolated between the polygon's top and bottom
  polylines (u along reading direction, v from top edge to bottom edge). The same grid
  is applied to the output and to the HQ target.
- **Recognizer**: PARSeq, frozen, eval, float32 (autocast off), loaded from
  `loss.ocr.checkpoint` behind a small adapter exposing `features(crops)` (encoder
  output) and `ce(crops, texts)` (cross-entropy of its logits against the tokenized
  transcription, padding ignored). It must load in the ScaleSR environment (PyTorch +
  timm) without new heavy dependencies; vendoring the PARSeq model code is acceptable.
  Local reference checkout: `/collaborator/Agent/models/parseq` (read-only).
- **Eligible instances**: pass the text filter of section 3, contain only characters the
  recognizer can encode (PARSeq: ASCII 33..126, no space; 2,276 training transcriptions
  contain a space), have a polygon that does not self-intersect (176 do), and, when
  `require_gt_readable`, the recognizer's greedy reading of the HQ crop equals the
  transcription. The first three conditions apply regardless of `require_gt_readable`.
  The conditioning filter of section 3 is unchanged by this.
- **Normalization** (amended after Gate 2 round 1, finding G2A-01): each term is the sum
  over eligible instances in a micro-batch divided by the number of images in that
  micro-batch, so every eligible instance carries the same weight across processes and
  accumulation steps, and a micro-batch without eligible instances contributes exactly
  0. `loss.ocr.max_instances` (default 16) caps the instances used per image in
  training by a seeded random subset. The eligible count is logged. This replaces
  "averaged over eligible instances in the batch" below. Losses are averaged over eligible instances in the batch; with none,
  both terms are exactly 0 and the count is logged.
- `L_feat` = mean L1 between `features(output crop)` and `features(HQ crop).detach()`.
- Gradients reach the generator only; recognizer parameters have no grad.
- Because PARSeq is in the training loss, crop-recognition accuracy measured with PARSeq
  is not a held-out metric for any L1 cell. TESTR and ABCNet v2 stay held out.

## 5. Oracle cells for A (run after Gate 2; weights = SenseNova-U1.5 base + ScaleSR-LoRA)

| cell | mode | visibility | position | measures |
|---|---|---|---|---|
| C0 | none | – | – | baseline; must reproduce unmodified code |
| C1 | global_seq (slot user) | – | – | text in the prompt, existing-method style |
| C2 | branch | all | off | per-instance encoding, no localization |
| C3 | branch | focus | off | focus only |
| C4 | branch | bind | off | focus + binding |
| C5 | branch | bind, strings shuffled across instances | off | causal check (>= 2 distinct instances) |
| C6 | branch | all | on | position only |
| C7 | branch | bind | on | mask + position |
| C4u | branch (slot user) | bind | off | slot sensitivity |

Effects: text = C1−C0, C2−C0; focus = C3−C2; binding = C4−C3; position = C6−C2, C7−C4.
Sets: Real-Text (847) and SA-Text-test Lv2 (1000). Metrics: TESTR and ABCNet v2
(detection, E2E None/Full) on exactly the manifest ids; GT-box crop recognition accuracy
and CER by text-size bin; PSNR/LPIPS vs C0 inside and outside boxes. Paired image-level
bootstrap, 95% CI, on every effect.

## 6. Acceptance tests (must exist as runnable scripts/tests; run after Gate 2)

1. `mode: none` with `loss.ocr` off: output is bitwise equal to the unmodified code on
   the same weights/device.
2. `branch` with zero instances takes the unmodified path and equals (1).
3. An all-visible mask through the masked path equals an unmasked joint attention over
   the same keys (allclose at the working precision).
4. Base prefix keys/values are identical with and without instances.
5. An instance's keys/values do not depend on other instances, their order, or batching.
6. Mask geometry on synthetic polygons; with `bind`, changing instance j's keys/values
   leaves the first-layer attention output of every image token outside cells(j) unchanged.
7. `position`: anchor (0, 0) is a no-op; rotating cached keys by (r, u) equals computing
   keys with spatial index (r, u) in the generation-side rotary formula.
8. No row is fully masked; outputs finite.
9. Instance token ids decode back to the templated string.
10. `global_seq`: per-sample result is batch-invariant.
11. OCR crops: an axis-aligned rectangular polygon gives the bilinearly resized box crop;
    the gradient of the loss w.r.t. the output is non-zero inside the polygon and exactly
    zero away from it; `L_feat(HQ, HQ)` is 0; recognizer parameters unchanged, no grad.
12. OCR eligibility: on a sample of SA-Text HQ images, report the fraction of instances
    the recognizer reads correctly (the share the loss will actually supervise).
13. DINOv3 conversion: converted weights load with `strict=True`; stage 0–2 features of
    `DINOFeatures` agree with those of the timm model on a fixed float32 input within
    `atol = rtol = 1e-4` (the two implementations compute the channel norm differently,
    so exact equality is not attainable).
14. Training smoke on SA-Text for A0L0, A1L0, A0L1, A1L1 (and A1 with `position`): a few
    optimizer steps, finite losses, non-zero LoRA gradients, understanding-branch and
    recognizer parameters unchanged and without grad, save → `load_model` → inference
    with instances runs and matches the training-time forward of the saved weights on a
    fixed input. Test ids are absent from the training set.
15. `data.kind: hfaid` with `text.mode: none`, `loss.ocr` off still builds and steps.
