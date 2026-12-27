# Matched pixel (ScaleSR) versus one-step latent (OSEDiff) 2x2: protocol

Cells: ScaleSR `no_text`, ScaleSR `no_text_ocr_loss` (both exist), OSEDiff baseline, OSEDiff + OCR loss
(harness ready, not run). ScaleSR values are quoted from the runs' own files in `pixeltair_runs/train/<run>/`;
"identity" is the `config` block of `wandb_run.json`. OSEDiff code is in `ScaleSR-p1/scripts/phase1/osediff_2x2/`
(`train` = `train_osediff_matched.py`, `infer` = `infer_osediff_matched.py`).

Rule for all four cells: no ground-truth transcription, no ground-truth location and no caption of the clean
image is a conditioning input. Clean images and text labels are training supervision only.

| item | ScaleSR, as recorded | OSEDiff harness | status |
|---|---|---|---|
| training images | `satext: 118343 images, 1152 excluded` (train.log line 3) | same dataset class; count and hashes asserted, `matched.py` SPLIT, matched_dataset | matched |
| split hashes | identity: `retained_ids` e4913d7b..., `annotations` 56be3ad7..., `exclude_ids_sha256` 92298eb9... | same three, `matched.py` EXCLUDE_IDS_SHA256, SPLIT | matched |
| view | one 512x512 view, no flip (`scalesr/data/satext.py`) | same; upstream's random crop and flip are not used | matched |
| degradation | identity: `data.degradation` dfe1dd7f... | same class and file, hash checked, `matched.py` DEGRADATION_SHA256 | matched |
| images per optimizer step | 2 processes (`train_here.sh`), `batch_size: 1`, `gradient_accumulation_steps: 8` (config.yaml:56, :65) = 16 | 1 process, micro-batch x accumulation has to be 16; default 2 x 8, `train` arguments | matched |
| steps, seed | `max_steps: 5000`, `seed: 123` (config.yaml:63, :62) | 5000, 123, enforced by `train` protocol_violations; a skipped update is replayed (next row), so 5,000 steps x 16 images is exact | matched |
| random state after loading | seeded again after the models are built (`scalesr/trainer.py`, second set_seed) | same, `train` Trainer: both cells start from the same random state although only one builds a recognizer. Their model noise stays aligned until their numbers of replays differ; the data and the OCR cap stay aligned throughout | matched |
| updates that overflow | none possible: bf16 without loss scaling | **deliberate departure from upstream**, which silently drops a skipped fp16 update while consuming its images. Here the phase (generator or regularizer) is replayed on the same 16 images until its update succeeds, at most 20 attempts, `train` Trainer.step | matched in exposure |
| order of images and draws | shuffled loader per process, seed 123 + 4096 | the two ScaleSR loaders are replayed: step k has the same 16 images in the same order, `matched.py` matched_batches. Checked on 32 images: ids 32/32, clean 32/32, low-quality 30/32 bit-equal, the other two within 1 grey level | matched |
| conditioning interface | one fixed restoration sentence set (`model.prompt`, config.yaml:100) | PRIMARY `lq_tags`: frozen RAM + DAPE tags of the low-quality input, `"{tags}, ,"`, `prompts.py` Tagger, Prompter | backbone-native; same information rule |
| negative prompt, guidance | none | README training command: the non-empty negative prompt (sha256 ea001469...), `cfg_vsd` 7.5, `matched.py` NEG_PROMPT, `train` CFG_VSD; same in both arms, in `run.json` | backbone-native |
| start weights | released ScaleSR LoRA, identity `init_weights` f99dcd63... | released `osediff.pkl` 94821389..., `matched.py` RELEASED_SHA256, load_generator | matched in kind |
| regularizer start | no such part | SD 2.1 base with a NEW LoRA: upstream did not release it | **open** |
| OCR loss definition | `scalesr/losses/ocr.py` `OCRLoss` | same object, on the decoded output in [-1, 1], `matched.py` matched_ocr_loss, ocr_terms | matched |
| OCR weights | ce 0.05, feat 0.1; `no_text`: 0, 0 and checkpoint "unused" | 0.05, 0.1; baseline 0, 0 and the recognizer is not loaded, `train` CELLS | matched |
| eligibility, crop, cap | `require_gt_readable: true`, crop [32, 128], `max_instances: 16` | same, `matched.py` OCR | matched |
| OCR normalisation | sum over supervised instances / images, mean over micro-batches | same: called image by image, averaged, `matched.py` ocr_terms | matched |
| random draw of the cap | `random.Random(seed + step*1000003 + batch*1009 + process + 888878888)` (trainer.py:258) | the same seed for the same image, `matched.py` ocr_seed | matched |
| recognizer file | identity: bb5792a6... | same, hash checked, `matched.py` PARSEQ_SHA256 | matched |
| averaged weights | `ema_decay: 0.998` (config.yaml:77), all trained tensors | same class, 0.998, `train` EMA_DECAY | matched |
| checkpoint selection | step 5,000, averaged weights | step 5,000, averaged weights; `infer` checks the file's hash, cell, kind, step, decay and update counts and refuses anything else | matched |
| evaluation input | 128x128, Lanczos x4 (`scalesr/infer.py::resize_input`) | same function, `infer` restore | matched |
| colour correction at test | adain towards the 128x128 input (`finish_output`) | upstream's adain towards the enlarged input, `infer` restore | backbone-native |
| attention kernel at test | not recorded | torch's math kernel only, `infer` ATTENTION_KERNELS: a departure from upstream, whose torch picks the kernel itself. That kernel is not repeatable: the UNet output on one latent differs between two calls by up to 7.5e-4 (values of scale 0.14); the math kernel repeats bit for bit and is no further away (8.1e-4) | backbone-native, made repeatable |
| attention kernel in training | not recorded | upstream's (torch's own choice), so training is not bit-repeatable: about 7.5e-4 on the UNet output for one image. The math kernel would cost memory with gradients. Pictures and reload check at the end of a smoke: math kernel only, as at test (`train` PICTURE_KERNELS), so that the reloaded checkpoint has to give the same pictures bit for bit | backbone-native |
| noise at test | deterministic | VAE latent is sampled; seed 123 before every image, `infer` restore | backbone-native |
| base objective | perceptual 3.0, adversarial 0.575 (+ discriminator 0.3), low-pass L1 3.0, ves 0.1 | L2 1, LPIPS (VGG) 2, distribution matching 1, regularizer's diffusion loss 1, `train` LAMBDAS | backbone-native |
| optimizer | AdamW 1e-4 (ves x10), wd 1e-4, 200 warm-up steps, clip 1.0 | AdamW 5e-5 constant, wd 1e-2, clip 1.0, for generator and regularizer, `train` OPTIMIZER | backbone-native |
| what is trained | LoRA rank 64 + ves | LoRA rank 4 on UNet and VAE encoder + UNet `conv_in`: 582 tensors, 4.44 M values | backbone-native |
| precision | bf16, TF32 allowed | mixed, as upstream: generator pass, LPIPS and the frozen teacher in fp16 with loss scaling; the regularizer's trained UNet and the losses in float32; TF32 ALLOWED for matmul and cuDNN, because importing upstream switches it on (`my_utils/devices.py`). The OCR recognizer switches TF32 off for itself, as in ScaleSR. Both flags are in `run.json` | backbone-native |

## The three prompt policies

The switch `--prompt-policy` is required everywhere. Under all three: nothing from the clean image, no scene
transcription, and both arms get the same prompt for the same input.

| policy | role | what it matches | what it costs |
|---|---|---|---|
| `lq_tags` | **primary**, training and evaluation (user's decision) | the paper's formulation and upstream's released inference path, on the very tensor the restorer receives | the tagger's time and memory; a tag can coincide with visible text |
| `empty` | diagnostic | no per-image conditioning, like ScaleSR | a conditioning-distribution shift for the released weights |
| `fixed` | diagnostic | the first sentence of ScaleSR's prompt | a conditioning-distribution shift for the released weights |

Difference from upstream: the PUBLIC TRAINING SCRIPT tags the clean target. The paper and the released
inference code tag the low-quality input. Excluding clean-image tags is a deliberate restriction of this
experiment, not a claim that upstream is wrong. The full training history of the released weights is not known
from the public script.

Effect on the regularizer's guidance, `uncond + cfg_vsd * (text - uncond)` with `uncond` from the negative prompt:
- `lq_tags`: the difference points from the negative prompt to this image's tags.
- `fixed`: from the negative prompt to one sentence, the same direction of text for every image.
- `empty`: from the negative prompt to the empty string; it carries no image content. With an empty negative
  prompt too it would be zero.
In every case the frozen teacher's prediction and the distribution-matching loss remain; the target changes.

## Safeguards

| safeguard | where |
|---|---|
| tags of the same low-quality tensor the restorer gets, inside the step, no cache | `train` Trainer.train, before Trainer.generator_pass; the target is not an argument of `Prompter` |
| tagger frozen, in no optimizer | `require_frozen`, called at start |
| logged per image: tags, final prompt, checksum of the input | `prompts.jsonl` |
| logged per run: tagger files, sha256, preprocessing, negative prompt and its sha256, `cfg_vsd` | `run.json` |
| equal prompts in both arms | `compare_prompt_logs.py`: exit code 0 only for two complete runs of the two different cells with equal settings, every step with 16 images, all lines equal |
| tags never filtered with annotations | overlap is computed only by the separate `tag_overlap.py` |
| cost | tagger time and memory (persistent and temporary) separately and inside the totals, in `summary.json` and the inference `run.json`; the OCR loss's increment by `compare_prompt_logs.py` |

## Parity check of the existing pixel half

`no_text` and `no_text_ocr_loss` are fit to be the pixel half; nothing found speaks against it.

- The recorded identities differ in exactly three keys: `loss.ocr.ce` (0.0 / 0.05), `loss.ocr.feat` (0.0 / 0.1) and
  `loss.ocr.checkpoint` ("unused" / bb5792a6...). `config.yaml` differs in the two weights, the run name and the folder.
- Same code: both record `code` f7af3ae9..., both started from `train_tree_r20`. That tree and the worktree
  `ScaleSR-p1` were hashed again now and give the same value.
- No resume: one "on cards" line in each `.out`, no `config.resume-*.yaml`, no `resumed_from` in `metrics.jsonl`; 5,000
  training rows each, steps 1 to 5,000 without gaps or repeats.
- Same launch: `train_here.sh`, two processes x 1 image x accumulation 8. Different cards (0,1 and 2,3) of one machine,
  started 14 seconds apart.
- Same data in the same order: every shared loss term of steps 1 and 2 is equal to the last digit in both `metrics.jsonl`; from
  step 3 on they drift apart, as they should once the weights differ.
- Same validation inputs (adbde87f...). Peak memory 33.2 / 33.5 GiB allocated, median 7.44 / 7.63 s per step.

Limits: one seed per cell on either side.
