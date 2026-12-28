# Text-aware ScaleSR: runbook

Two switches on top of ScaleSR: localized text conditioning (`text.*`, A) and an OCR loss (`loss.ocr.*`, L). With
`text.mode: none` and both OCR weights 0 the code runs as before. All commands run from the root of the repository
with `export PYTHONPATH=.` (scripts do not add it themselves).

An instance is `{"text": str, "polygon": [[x, y], ...]}` in pixels of the 512x512 output. Conditioning uses
instances with 1 to 25 characters of ASCII 32..126 that touch the image, the first `text.max_instances` of them.

## 1. Tests

```bash
python tests/pixeltair/run_cpu.py            # 165 tests on a miniature random model, CPU, about half an hour, no checkpoint
python tests/pixeltair/run_cpu.py test_ocr   # name filter; the files are also written for pytest
```

After a change to the code of the interventions, also run the mutation sweep. It applies 524 single faults, one at
a time, to temporary copies of the repository and fails if the CPU tests let one through (about half an hour):

```bash
python tests/pixeltair/mutations.py --jobs 8          # or with name filters: ... mutations.py global_seq "crop:"
```

With the released weights, after the code review. One 48 GB GPU is enough except for `gpu_conditioning.py` and the training
smokes with text (`a1l0`, `a1l1`, `asl0`, `asl1`, `a1position`, `partial_*`). These also compare numbers in float32 and need two;
`--prompt-device` puts the understanding branch, about 17 GB (43 GB in float32), on the second one:

```bash
python scripts/convert_dinov3_timm.py                                  # writes the discriminator weights (below)
python tests/pixeltair/gpu_dinov3.py                                   # 13 (runs on the CPU)
python scripts/build_manifests.py                                      # real images for the next line; see 2.
python tests/pixeltair/gpu_conditioning.py --device cuda:0 --prompt-device cuda:1   # 1-10
python tests/pixeltair/gpu_ocr.py --device cuda:0                      # 11, 12
for cell in a0l0 a1l0 a0l1 a1l1 asl0 asl1 a1position hfaid; do         # 14, 15
    python tests/pixeltair/gpu_training.py --cell $cell --output results/pixeltair/smoke/$cell
done
for cell in partial_all_ocr partial_random_gate partial_cond_gate; do  # partial guidance, see 3.
    python tests/pixeltair/gpu_training.py --cell $cell --output results/pixeltair/smoke/$cell --prompt-device cuda:1 data.batch_size=1
done
python scripts/phase2/training/compare_audits.py results/pixeltair/smoke/partial_{all_ocr,random_gate,cond_gate}
```

On 48 GB GPUs add `--prompt-device cuda:1` to the smokes with text and, if needed, the override `data.batch_size=1`.
The smokes of the SA-Text cells refuse a `train.init_weights` that is not a copy of the released LoRA, and those with OCR loss
a `loss.ocr.checkpoint` that is not a copy of `weights/parseq-bb5792a6.pt`.
The smoke watches the optimizer steps themselves (`tests/pixeltair/recording.py`). Per micro-batch: exactly the tokens of
the given instances are visible in A1 cells and none in A0 cells; every layer uses them; differentiating each layer on
the real inputs, text reaches its region (`text.visibility`) and not one token outside it (`asl0` and `asl1` have no regions: there
the prompts are longer by exactly the tokens of their sentences, and every layer uses the added columns); every supervised OCR term
has a gradient, enters the total with derivative one and reaches the output. Per run: training started from
`train.init_weights`, and the saved LoRA and VES moved away from it. `gpu_conditioning.py` checks the meaning of the
conditioning, against an attention written out in the test, both as in inference and as in training (gradients,
training modules, checkpointing). `hfaid` starts from zero LoRA and is checked by its saved parameters; it uses 16
SA-Text images enlarged to 1024x1024, because 512x512 sources give two identical views and a zero
IVPM term. With OCR loss the smoke also compares the OCR audit (section 3) with what
it saw itself: the instances that conditioned the generator, whose token ids are those that were encoded, and the word crops that
were cut out of the output. The smokes of the `partial_*` cells use the accumulation of the real runs (8) and do not write
the optimizer states and the discriminator, so each writes 1.7 GB instead of 4.9 GB and cannot be resumed. `gpu_ocr.py` reports the readable share and the supervised share (after `loss.ocr.max_instances`).

### Known limits of the GPU acceptance script

`gpu_conditioning.py` was reviewed up to its second-to-last version. The last fixes (the tree saved as `frozen_r15`)
answer the findings of that review and passed all their tests, but they were **not reviewed themselves**. The review of
the inference part was closed with these gaps, which nothing in the script covers:

- **Weak effects of the text in bfloat16.** If a 32x32 cell loses its text in one of two results (the image restored
  alone, or in a pair), the script notices it for certain only where the text changes the cell by more than about 13.5 %.
  In the measured images every such loss from 12 % on was found; the largest one missed was 10.4 %. Float32 finds them
  all, unless the fault exists in bfloat16 only.
- **Partial losses** inside the limits, for example half of the effect in a single cell.
- **The same loss in both results.** They are compared with each other, so an effect that is weakened equally alone and in
  a pair passes in both precisions.
- **The comparison of the oracle settings** proves that their outputs are finite and differ from each other, not that the
  differences are the right ones.
- **References that share code with the model.** The regions of the words, their tokens and the encoding of the whole
  prompt sentence come from the functions under test. Only the choice of words in the eight real images is written out
  by hand. That the released prompt is encoded only once is not checked either.
- **Row and column positions of the image tokens** are not compared in the real forwards, only their time index.
- **The attention arithmetic** is compared with a written-out version on synthetic inputs only, and the anchoring of a
  word's keys mostly with words visible to the whole image.
- **Training mode.** Gradient checkpointing that is off by mistake, or a module in the wrong mode, gives the same numbers
  while dropout is 0, and passes.
- **Refusals** (another prompt than the attach point expects, a wrong number of text lists, a corrupted mask) are
  tested on the CPU only, and so is the understanding branch on another card for words that are encoded separately, except
  in the plain runs of the script.
- **Not run on a GPU:** text in images above 512x512, including the special cases of very large ones, and the prompt
  sentence in the think part, of which the script only sees that it changes the output. The oracle uses neither.
- **Tied to one manifest.** The expected words belong to the first eight images of `satext_test_lv2.jsonl`; with any other
  manifest the checks on real images fail.

**`--prompt-device` and the prompt mask.** The upstream helper for the causal mask calls `torch.where` with two CPU
scalars. In PyTorch 2.11 that reads garbage if the mask is on another GPU than the current one, so a prompt could be
encoded without a causal mask and the whole image came out wrong. `scalesr/models/text.py` now builds the mask on the
CPU, runs the understanding branch with its own GPU as the current one, and refuses any mask that is not causal.
`--prompt-device` is safe with these changes; results from before them that used it are not reliable.

**Training and inference differ slightly, by design of the released code.** `load_model` rounds the rotary
frequencies to bfloat16, training keeps them in float32 (up to 0.18 rad at temporal index 374, 0.003 rad for
the spatial indexes). This is kept, because the released behaviour must not change. The smoke therefore prints and
bounds the difference instead of expecting none: with text it may be at most three times the one without text on the
same input, and the change caused by the text has to survive reloading. The share that survives is measured twice. In
bfloat16 rounding is nearly half as large as the change itself, so that a correct model gives 0.7 to 1.2 and the limits
are 0.4 and 1.6. In float32 it gives 0.99 to 1.00, and the limits are 0.95 and 1.05.

## 2. Oracle

```bash
python scripts/build_manifests.py            # results/pixeltair/manifests/{realtext,satext_test_lv1..3}.jsonl, if not done yet
python scripts/oracle_text.py --manifest results/pixeltair/manifests/realtext.jsonl \
    --output results/pixeltair/oracle/realtext --cells C0 C1 C2 C3 C4 C5 C6 C7 C4u --device cuda:0
```

Expected counts: 847 images for Real-Text; 1000 images, 2206 instances, 2168 eligible for SA-Text-test.

| cell | text section | |
|---|---|---|
| C0 | mode none | baseline |
| C1 | global_seq, slot user | texts written into the prompt |
| C2 | branch, all | one encoding per instance |
| C3 | branch, focus | visible to the text region |
| C4 | branch, bind | visible to the instance's own cells |
| C5 | as C4 | strings permuted between the instances of an image |
| C6 | branch, all, position | anchored keys only |
| C7 | branch, bind, position | mask and anchors |
| C4u | branch, bind, slot user | C4 attached after the user prompt |

One command makes one run: all cells of one manifest, into a new or empty folder. There is no resume, sharding or
partial run; repeat a crashed run into another folder, and use a shorter manifest file for a smoke run. The model is
loaded afresh for every cell.

```
OUTPUT/run.json             written once, before any model is loaded
OUTPUT/CELL/ID.png          the restored image
OUTPUT/CELL/ID.json         its instances, token ids, time, text configuration and a copy of run.json
OUTPUT/CELL/COMPLETE        the number of images, once the cell is finished
OUTPUT/COMPLETE             the same, once all cells are finished
```

`run.json` names the manifest, the weights, the base model, the seed and the cells, with SHA-256 hashes of the
manifest, the weights, every file of the base model folder (except the download client's `.cache`) and the code
(`scalesr/**/*.py` and the script). Hashing the base model reads 34 GB at the start. The run stops without `COMPLETE`
if a model file changes meanwhile.

C5 permutes the strings of the instances that C4 conditions on, moving as many as possible; `changed` and `fixed`
count those that got another string and those that could not. Images with fewer than two distinct strings keep their
own; analyse only records with `"shuffled": true`. `cell_instances` in the script computes all this without a model.

## 3. Training

```bash
bash scripts/train.sh --config configs/pixeltair/a1l1.yaml           # two GPUs; a0l0, a1l0, a0l1, a1l1, asl0, asl1
bash scripts/train.sh --config configs/pixeltair/a1l1.yaml text.position=true paths.output_dir=results/pixeltair/bind_ocr_loss_position
bash scripts/train.sh --config configs/pixeltair/a1l1.yaml --resume
```

| file | name of the run | text | OCR loss |
|---|---|---|---|
| `a0l0`, `a0l1` | `no_text`, `no_text_ocr_loss` | none | off, on |
| `a1l0`, `a1l1` | `bind`, `bind_ocr_loss` | localized: each word is seen by its own box (oracle cell C4) | off, on |
| `asl0`, `asl1` | `sentence`, `sentence_ocr_loss` | all words in a sentence of the prompt (oracle cell C1) | off, on |

The first four are the 2x2. `asl0` is one more run, to be compared with `a1l0` (localized text) and `a0l0` (no text).
`asl1` adds the OCR loss of `a1l1` to it, so that the sentence and the localized text can be compared fairly, both with that loss.
In `asl0` and `asl1` every image with text has a prompt of its own, which is encoded in full in every micro-batch; shorter prompts
are padded and the padding is masked. An image whose text is dropped (`text.prompt_dropout`) keeps the released prompt.

These six files differ only in the `text` and `loss.ocr` sections and the output folder. All start from the released
LoRA and VES weights (`train.init_weights`), use one view per image (so no IVPM: it is logged
as 0), and leave out the 1000 test images in `configs/pixeltair/satext_test_ids.txt` together with the 152 other
crops of the same source photos (the id before `_crop_`), which can show the same text. `data.exclude_ids_sha256` is the
hash of that list: training stops if the file is another one, is empty, or names images that the data do not have. `text.prompt_dropout` and
`text.instance_dropout` only affect the conditioning, not the OCR loss (except with `loss.ocr.gate`, below).

### Partial guidance: which words the OCR loss supervises

`loss.ocr.gate` chooses, per image, among the words that the OCR loss supervises without it (usable, read correctly on the clean
image, at most `loss.ocr.max_instances`):

| `loss.ocr.gate` | supervised |
|---|---|
| `all` (default) | all of them, as before this option existed: the same numbers and random draws |
| `hinted` | those that the model was given: kept by the dropout and selected for conditioning (`select_instances`) |
| `random_matched` | as many as are hinted, drawn at random without regard to which ones are hinted, with random numbers of their own |

The terms are still divided by the number of images, and no other loss term is affected. A gate other than `all` needs a
`text.mode` other than `none`. Validation is never gated: its OCR terms are always those of all words. The option is part of the identity of an experiment.

| file and name of the run | gate |
|---|---|
| `partial_all_ocr` | `all` |
| `partial_random_gate` | `random_matched` |
| `partial_cond_gate` | `hinted` |

These three files are `a1l1` with `text.instance_dropout: 0.4` (each word is hidden with probability 0.4, next to all words of
an image with `text.prompt_dropout` 0.2), and with the list `configs/pixeltair/phase2_exclude_ids.txt`, which adds the
559 crops of the development split to the test images: 117784 training images, 1711 excluded, and the same 152 validation images.
They differ from each other in the gate and the output folder only.

A run with OCR loss notes what it used in `OUTPUT/ocr_audit/rank-N.jsonl`, one line per micro-batch of process N: `step`,
`micro_batch` (its number in the current pass over the data), `rank`, `ids`, and per image the positions in its list of annotations of the words that were `kept`
by the dropout, `hinted`, `common` (supervised without a gate) and `supervised`, and the number of `eligible` words before the
limit. A resumed run first adds the line `{"resumed_from": STEP}`. The log has the sums `ocr_eligible`, `ocr_set` (common),
`ocr_hinted` (common and hinted) and `ocr_count` (supervised). The audit is not uploaded, and if it cannot be written the training goes on without it.

```bash
python scripts/phase2/training/compare_audits.py RUN RUN RUN      # the three output folders, in any order; CPU
```

checks that each run is finished and complete and follows its gate (the random choice is drawn again from the seed), and that the three used
the same images, hints and common words in every micro-batch. Otherwise it fails and names the first micro-batch at which two runs stop
agreeing. Finished means that the last checkpoint is whole (`state/step-<max_steps>/complete` and `weights/ema-step-<max_steps>.safetensors`):
the audit is written before each optimizer step and cannot show it. For other runs it says up to which step they agree. It also fails if
`config.resume-*.yaml` or `train.log` show a resume that is not noted in the audit of every process, because the lines may then belong to
a continuation that was given up.

**The three runs match only as long as none is interrupted.** `--resume` shuffles the images anew and counts the micro-batches from 0
again, and the dropout follows that number, so from the step it is resumed at a run sees other images and other hints than
the other two. Repeat a stopped run from the start, or state from which step on the matching is lost.

### Micro-batches

The files set two images per process and **micro-batch** (`data.batch_size: 2`) and four micro-batches per **optimizer step**
(`train.gradient_accumulation_steps: 4`): 2 processes x 2 images x 4 = 16 images per optimizer step. The runs on this
machine are started with `data.batch_size=1 train.gradient_accumulation_steps=8` instead: 2 processes x 1 image x
accumulation 8 = 16 images per optimizer step, the same number.

`text.mode: branch` or `global_seq` keeps the understanding branch in memory: about 17 GB more per GPU than training without text.
`text.prompt_device` puts it on another card; see "Several processes" below.

Each OCR term is the sum over the supervised instances of a micro-batch divided by its number of images, so an instance
weighs the same on every rank and accumulation step. An image supervises at most `loss.ocr.max_instances` (16)
instances, a random subset if more are eligible. The log shows `ocr_ce` and `ocr_feat` after weighting, `ocr_eligible`
and `ocr_count` (supervised), and two more explained above; like the other terms these are the values of the last micro-batch on the first process. The initial weights (0.05 and 0.1)
are guesses, not measurements. Before a long run, check on the first few hundred steps that each stays around 10% or
less of `perceptual` + `adversarial`.

`--resume` continues the same experiment or refuses, naming the keys that differ. The identity of an experiment
(`scalesr/experiment.py`) is stored in every checkpoint and holds **every** key of the resolved configuration, with the
content behind each path instead of the path, and a hash of the code (`scalesr/**/*.py` and `train.py`). Only these keys
(`OPERATIONAL`) may change:

| key | |
|---|---|
| `paths.output_dir` | the run folder may be moved |
| `text.prompt_device` | |
| `data.num_workers`, `data.persistent_workers`, `data.pin_memory` | |
| `train.max_steps`, `train.save_every` | |
| `train.distributed_timeout_seconds` | |
| every `logging.*` and `validation.*` | |

Inputs may be moved as long as their content is the same. Contents are SHA-256 hashes of the base model folder, the
ConvNeXtV2, DINOv3, recognizer, degradation and `train.init_weights` files (`scratch` without the latter), of the
annotation file and of the retained ids; of the training images only names and sizes are hashed. Without
`paths.convnextv2_weights` timm downloads the file and it is recorded as `timm default`. Every start reads the base
model once for its hash (34 GB, about half a minute or more).

Consequences: pass the same overrides as for the first start; do not edit the code between start and resume, not even a
comment (use a separate checkout for a long run); checkpoints that do not record an experiment cannot be resumed.
`config.yaml` stays as the first start wrote it; a resume writes `config.resume-STEP.yaml`.

Weight files record the `text` section and this identity. `ScaleSR.from_pretrained(weights, base_model=...)` restores
the text section, `text={...}` overrides single options, and `pipe(image, instances=[...])` conditions on text.
Text needs the LoRA variant without `fast` or `offload`; above 512x512 it also needs `compile=False` and
`text.position: false`.

### Several processes

Every process trains on its own card (process 0 on `cuda:0`, process 1 on `cuda:1`, ...) and keeps its own copy of the
frozen understanding weights. `text.prompt_device` is then a list with one card per process, in that order. Two copies
(17.4 GB each) fit on one 48 GB card, but a copy does not fit next to a generator (37 to 39 GB). Refused before the model
is loaded: a list of another length than the number of processes, a card that is not visible, and a card that holds the
generator of another process. Without text no such setting is needed.

Measured on RTX 5880 Ada cards with 16 images per step, with text and OCR loss: 8.7 s per step with two processes (on four
or on three cards) and 4.7 s with four processes on eight cards; the sentence form 7.7 s and training without text 7.3 s
with two processes.

Keep processes x `data.batch_size` x `train.gradient_accumulation_steps` at 16 images per optimizer step:

| processes | images per micro-batch | accumulation | cards with text | cards without text |
|---|---|---|---|---|
| 1 | 1 | 16 | 2: `text.prompt_device=cuda:1` | 1 |
| 2 | 1 | 8 | 4: `"text.prompt_device=[cuda:2,cuda:3]"`, or 3: `"text.prompt_device=[cuda:2,cuda:2]"` | 2 |
| 4 | 1 | 4 | 8: `"[cuda:4,cuda:5,cuda:6,cuda:7]"`, or 6: `"[cuda:4,cuda:4,cuda:5,cuda:5]"` | 4 |
| 8 | 1 | 2 | - | 8 |

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --multi_gpu --num_machines 1 --num_processes 2 --mixed_precision bf16 \
    train.py --config configs/pixeltair/a1l1.yaml "text.prompt_device=[cuda:2,cuda:3]" \
    data.batch_size=1 train.gradient_accumulation_steps=8 paths.output_dir=results/pixeltair/bind_ocr_loss
```

The micro-batches are divided differently for another number of processes, so runs that are to be compared should use the
same one. A run can only be resumed with the number of processes it was started with; the cards may change.

### Logging and validation

Both are off unless switched on. They run on the first process and change nothing in the training: weights, EMA,
optimizer states and samples are bitwise those of a run without them (`tests/pixeltair/test_reports.py`, on the CPU).

| setting | default | |
|---|---|---|
| `logging.wandb` | `false` | log to Weights & Biases |
| `logging.entity`, `logging.project` | none | or `WANDB_ENTITY`, `WANDB_PROJECT`; training does not start without them |
| `logging.name` | name of the output folder | |
| `logging.offline` | `false` | or `WANDB_MODE=offline`: no connection, a copy in `OUTPUT/wandb` only (for tests) |
| `validation.every` | `0` | validate at the start, every so many optimizer steps, and at the end; 0 is never |
| `validation.images` | all 152 | |
| `validation.weights` | `both` | `ema`, `trained` or `both` |
| `validation.pictures` | `8` | images shown as pictures |
| `validation.inputs`, `validation.inputs_sha256` | the shared file and its hash | see below |

The training itself never talks to W&B. It writes `OUTPUT/metrics.jsonl`, one line per step or validation, and pictures.
With `logging.wandb` it starts a second process, `scalesr/upload.py`, that reads this record and uploads it. That process
uses the key in `WANDB_API_KEY`, and only without it the login stored on the machine; what it does is in
`OUTPUT/upload.log`. Outages are its business: it tries again every minute. At its end the training gives it three minutes
and then ends it; if the training dies, it ends itself after five minutes at the latest. (The service process that wandb
starts has a session of its own and ends by itself when the upload is gone.) If something is missing at W&B then, or after a crash, send the rest by hand, as often as you like:

```bash
WANDB_API_KEY=... python scalesr/upload.py OUTPUT      # offline with --offline or WANDB_MODE=offline, as in training
```

Line n of the record is step n of the history at W&B, so the upload asks W&B how far it got and continues there; nothing
is sent twice. (A picture whose upload was cut off is not sent again; it is in `OUTPUT/validation/`.) Charts use the
optimizer step as their x axis. `OUTPUT/wandb_run.json` keeps the id, entity and project of the run. A resumed run
continues there, and is refused before the model is loaded if other ones are given; move the file away to start another
W&B run on purpose. An upload that is still busy then sends nothing more. It also refuses to log anything if wandb opens
another run than the one in the file, or if a settings file of wandb puts it into a sweep or launch. After a resume the steps since the checkpoint appear twice, told apart by the value `part`. Training
also refuses to start inside a W&B sweep or launch, without the package (`wandb`, tested with 0.25.0), and without an
entity and a project. If the record, the pictures or the upload fail, or a resumed run cannot read them, a message says so
once and the training goes on. A new run needs an output folder without `train.log`, `metrics.jsonl`, `wandb_run.json`,
`validation/` and `ocr_audit/`. System statistics are not uploaded: they would show all cards of the machine.

Per optimizer step: every loss term as the mean over the micro-batches of the first process (`train.log` shows the last
of them), the learning rate of the step, seconds per step, images per second and the peak memory of both cards.

The validation images are the 152 other crops of the test photos that training leaves out anyway: no training image and no
test image, 311 words that the recognizer can spell. They are made for watching a run. Choosing settings by them is
slightly optimistic for the SA-Text test set, which shows the same photos. Their low-quality inputs come from the
degradation of the training with a fixed seed per image. They depend on the number of CPU threads, so they were made once,
with one thread, by `python scripts/build_validation_inputs.py`, and all runs read them from
`weights/pixeltair_validation_inputs.safetensors` (120 MB). Training refuses a file with another hash than
`validation.inputs_sha256`; the default is that of the shared file, `adbde87f10d4f5d8...`. A validation is not repeated
if the record has one of the same weights with the same settings. Measured with the EMA and the trained weights, for text runs both without text and
with the annotated words: share of words read exactly by the frozen recognizer, character errors per character, PSNR
of the whole image and inside the word boxes, and the loss terms that need no discriminator. For reference the same
scores of the input and of the ground truth. The pictures (input, outputs, ground truth) are also in
`OUTPUT/validation/step-XXXX/`, or `step-XXXX.2/` and so on if a resumed run validates that step again. At W&B
`validation/images` says how many images a validation used. One validation takes about three minutes for a text run and 70 seconds without text, while
the other processes wait.

## 4. Files for a training node

Relative to the repository:

| file | needed for |
|---|---|
| `weights/SenseNova-U1.5-8B-MoT/` (all files) | base model |
| `weights/ScaleSR-LoRA/scalesr_v1.safetensors` | `train.init_weights` |
| `weights/timm_convnextv2_huge.fcmae_ft_in22k_in1k_512/model.safetensors` | perceptual loss |
| `weights/dinov3_convnext_large_timm_converted.pth` | discriminator; written by `scripts/convert_dinov3_timm.py` |
| `weights/timm_convnext_large.dinov3_lvd1689m/model.safetensors` | input of that script only |
| `weights/parseq-bb5792a6.pt` | OCR loss (a0l1, a1l1, asl1), and every run with validation |
| `weights/pixeltair_validation_inputs.safetensors` | validation; written by `scripts/build_validation_inputs.py` |
| `configs/pixeltair/satext_test_ids.txt`, `configs/pixeltair/phase2_exclude_ids.txt`, `configs/degradation.yaml` | in the repository |

Data: `/mnt/sdb/text_restoration/tair_published/sa_text/` with `restoration_dataset.json` and `images/`. Elsewhere,
pass `paths.train_data=/path/to/sa_text`. The training log states `satext: 118343 images, 1152 excluded`
(`partial_*`: 117784 and 1711).
Python packages: `requirements.txt`; PARSeq is vendored and needs nothing beyond PyTorch and timm.
