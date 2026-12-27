# PixelTAIR Phase 1 — consolidated report (27 December 2026)

STATUS OF THIS FILE (27 Dec, 11:31): all Phase-1 diagnostics are complete and reported here. Still
open: the two OSEDiff 5,000-step runs of section 2.5 are training and have no result yet. Nothing
here is a Phase-2 training result; Phase 1 is diagnostics and setup.

Everything is from ONE seed per training run, on Real-Text unless stated. Descriptive run names:
`no_text`, `no_text_ocr_loss`, `bind_ocr_loss` (step-5,000 averaged weights); conditions "no text"
and "bind". "PARSeq" is the recognizer that the OCR loss trains with; "independent recognizer" is
`microsoft/trocr-base-str` (revision 26c151f5), never used in training.

Where things are
- Spec with every ruling: `phase1/spec/PHASE1_SPEC.md` (earlier versions `PHASE1_SPEC.r1.md`, `.r2.md`).
- Code: git worktree `/work/ScaleSR-p1`, branch `pixeltair-p1` (from `pixeltair-c1`,
  commit 1e69541), all new files UNCOMMITTED under `scripts/phase1/` and `tests/phase1/`; nothing
  under `scalesr/` or `scripts/eval/` was edited. OSEDiff upstream clone, unedited:
  `/work/OSEDiff` (commit cdd3b7b). OSEDiff environment:
  `/work/envs/pixeltair_p1_osediff` (its packages live in
  `pixeltair_runs/tmp/phase1/uv`: do not clean that folder).
- Independent reviews (Codex, gpt-6.3-astra, xhigh; other model family than the authors): every
  prompt and answer in `phase1/review/`.
- Logs: `phase1/logs/`. Launch helpers written by the planning session: `phase1/launch/`.

## 1. Diagnostic B — VES and the words lost with the OCR loss (COMPLETE)

Artifacts: `phase1/diag_b/summary.md` (all tables), `phase1/diag_b/tables/`, contact sheets of every
lost word in `phase1/diag_b/tables/lost_words/{lost_exact_reads,lost_detections}/` (7 and 32 sheets),
`phase1/diag_b/lost_instances.json`, planner's extra tabulation in
`phase1/diag_b/planner_tabulations/`. Full run: 847 images x 3 runs, 38 minutes on one card.

Validity checks that passed
- The instrumented restoration changes nothing: all 847 after-VES images of each of the three runs
  are bit-identical to the scored images.
- The per-word tables reproduce the official TESTR score files exactly (below).
- PARSeq's readings of the after-VES crops equal the saved crop score.

### 1.1 Does VES turn correct glyphs into wrong ones? No.

Fixed crops on the ground-truth polygons, 1,854 eligible words, rule of the existing crop score
(case-insensitive, letters and digits). "Before" is the head's image, "after" the output.

| run, condition | reader | correct -> wrong | wrong -> correct | accuracy before -> after |
|---|---|---|---|---|
| `no_text`, no text | PARSeq | 0 | 5 | 60.09 % -> 60.36 % |
| `no_text`, no text | independent | 12 | 15 | 53.88 % -> 54.05 % |
| `no_text_ocr_loss`, no text | PARSeq | 10 | 35 | 62.78 % -> 64.13 % |
| `no_text_ocr_loss`, no text | independent | 13 | 12 | 53.99 % -> 53.94 % |
| `bind_ocr_loss`, bind | PARSeq | 3 | 2 | 89.27 % -> 89.21 % |
| `bind_ocr_loss`, bind | independent | 7 | 17 | 78.32 % -> 78.86 % |

- At most 1.3 % of the words that are correct before VES are wrong after it, and at least as many
  are repaired in five of the six rows.
- Holding the colour step fixed (the before-VES image finished with the output's AdaIN scale and
  shift) changes these counts by at most one word.
- TESTR end to end, before -> after VES: F1 46.75 -> 46.75 (`no_text`), 54.42 -> 54.76
  (`no_text_ocr_loss`), 72.85 -> 72.34 (`bind_ocr_loss`, bind); per word, about 1 % of detections and
  2 % of exact reads change in each direction.
- VES mixes back about a third of the low-quality input's finest band inside text cells (0.33
  against 0.26 outside for `no_text`; 0.33 / 0.27 for `no_text_ocr_loss`; 0.29 / 0.25 for
  `bind_ocr_loss`).
- DECISION IT ENABLES: VES is not implicated. A VES change is not a Phase-2 candidate on this evidence.

### 1.2 What the OCR loss does without text input (`no_text` -> `no_text_ocr_loss`)

Per ground-truth word, TESTR at the official threshold, 1,857 words:

| | retained | gained | lost | missed by both | `no_text` total | `no_text_ocr_loss` total |
|---|---|---|---|---|---|---|
| exact end-to-end read | 779 | 58 | 74 | 946 | 853 | 837 |
| detected | 1,021 | 16 | 384 | 436 | 1,405 | 1,037 |

(Predictions: 1,792 -> 1,200. Exact McNemar p = 0.19 for exact reads; 1e-92 for detection.)

- Exact reads do not change; detections drop by a quarter. 330 of the 384 lost detections were
  words that `no_text` detected but MISREAD. That is the whole mechanism of the F1 gain
  (46.8 -> 54.8): precision 47.6 % -> 69.8 % at unchanged recall.
- The loss of detections is not a confidence artifact. Lowering the TESTR threshold from 0.4 to
  0.1 recovers only 64 of the 384 lost detections and 26 of the 74 lost exact reads; exact-word
  recall is equal for the two runs at every threshold (48.1 % against 47.9 % at 0.1), and matched
  words stay apart (1,568 against 1,195 at 0.1). The official threshold remains the primary result;
  the sweep is descriptive.
- On fixed crops the gain exists only for the training recognizer. All eligible words, after VES:
  PARSeq 60.4 % -> 64.1 %, independent recognizer 54.0 % -> 53.9 %. Among the 1,537 words that both
  recognizers read on the ground-truth crop: PARSeq 979 -> 1,044, independent 976 -> 978; words that
  ONLY PARSeq reads rise from 19 to 78 (only the independent one: 16 -> 12).
  (Planner's tabulation from the reviewed reading files, outside the reviewed harness.)
- With bind the gain is real for both readers: on the 472 words that both recognizers read on
  the clean crop and neither reads on the low-quality crop, `bind_ocr_loss` under bind gets 373
  (PARSeq) and 354 (independent); `no_text_ocr_loss` gets 49 and 24; `no_text` 39 and 37.
  (Wording corrected on 27 Dec: the 472 are among the 1,537 words that both recognizers read on
  the clean crop; 636 words have a low-quality crop that neither reads, whatever the clean crop.)
- The upscaled low-quality input of Real-Text is itself fairly readable on fixed crops (PARSeq
  63.8 %, independent 53.6 %; ground truth 95.6 % and 83.8 %). Without text conditioning neither
  run improves fixed-crop reading over the input.
- The lost words on fixed crops: of the 74 lost exact reads, PARSeq still reads 64 and the
  independent recognizer 42 in `no_text_ocr_loss` (73 and 64 in `no_text`); 54 are undetected, 20
  detected but misread. Of the 384 lost detections, either reader reads 101 in `no_text_ocr_loss`
  and 75 in `no_text`: these words were mostly unreadable in both runs.
- Visual check (planner looked at 2 of the 39 sheets, 25 words; the rest are on disk): where the
  input is unreadable, `no_text` writes glyph-like but wrong text ("RICHIINS" for RICHARD,
  "Bendation" for Evolution, "THECGUNG" for ENGLISH), which the spotter detects and misreads;
  `no_text_ocr_loss` writes fabric-like texture without glyphs in the same places, which the spotter
  does not detect; on several such texture crops PARSeq still returns the correct word (FOUR, THE,
  EN, A, of) while the independent recognizer returns nothing.
- READING: without text input, the PARSeq CE + feature loss buys abstention (texture instead of a
  wrong word) and PARSeq-specific patterns, not glyphs that other readers can read. It needs the
  text conditioning to recover text. This confirms the plan's evaluation safeguard with direct
  evidence, and it is a caution for any Stage-2 preview chosen by end-to-end F1.

## 2. Matched pixel (ScaleSR) vs one-step latent (OSEDiff) 2x2 — setup (sensitivity check and smokes COMPLETE; the two 5,000-step runs RUNNING, no result yet)

Artifacts: `phase1/osediff_2x2/protocol_table.md` (every protocol item with evidence),
`IMPLEMENTATION_NOTES.md`, `FULL_RUN_COMMANDS.md` (the two 5,000-step commands; started on 27 Dec, see 2.5),
`prompt_sensitivity/scores_all_20261227_020943/summary.md`.

### 2.1 The pixel half is fit for the 2x2
`no_text` and `no_text_ocr_loss` differ only in the two OCR weights and the recognizer checkpoint
entry; same code hash (f7af3ae9...), same split (118,343 images, exclusion hash 92298eb9...), same
launch (2 processes x 1 image x accumulation 8 = 16 images per step), 5,000 uninterrupted steps,
never resumed. No ScaleSR run has to be repeated.

### 2.2 The OSEDiff half: protocol as built
- Data: the same `SATextDataset` object, exclusion list and degradation file; the harness REPLAYS
  the two ScaleSR loader processes, so optimizer step k sees the same 16 images as in the ScaleSR
  runs (on 32 images: ids and clean images identical, low-quality inputs bit-equal for 30, within
  one grey level for 2, a bicubic rounding difference between torch versions).
- Conditioning (USER'S DECISION): both OSEDiff arms, training and evaluation, use frozen RAM + DAPE
  tags of the actual low-quality input (upstream's own test-time path); ScaleSR keeps its fixed
  prompt; no clean-image caption, no ground-truth text or location as conditioning in any cell.
  This follows the paper's formulation and the released inference path and DIFFERS from the public
  training script, which tags the clean target. Negative prompt and `cfg_vsd` 7.5 pinned to the
  README training command. Empty and fixed-sentence prompts exist as diagnostics.
- Start: the released `osediff.pkl` (582 generator tensors loaded strictly). OPEN: the
  regularizer's LoRA is not released and starts fresh; upstream trains only its middle block (32
  of 516 LoRA tensors), kept as is.
- OCR loss: the same `OCRLoss` object and PARSeq checkpoint, CE 0.05, feature 0.1, same
  eligibility, cap and normalisation; OCR eligible / supervised counts of steps 1 to 4 equal those
  recorded by `no_text_ocr_loss`.
- Averaged weights 0.998, step 5,000 (added to match ScaleSR's reporting).
- Recorded departures from upstream: (1) an update skipped by the fp16 gradient scaler is REPLAYED
  on the same 16 images (upstream drops it while consuming the data); (2) one scaler per optimizer;
  (3) each `conv_in` tensor once in the optimizer; (4) no xformers; (5) inference and the smoke's
  picture check use the "math" attention kernel only, because torch 2.0.1's default
  (memory-efficient) kernel is not repeatable in half precision (UNet output differs by about
  7.5e-04 between two calls, i.e. up to 4 to 8 grey levels in about 9 % of output values);
  training steps keep the default.
- Backbone-native, not matched: base objective and weights, optimizer, learning rate, precision
  (fp16 with TF32 allowed, as upstream).
- Weights source, OPEN: Stable Diffusion 2.1 base came from a mirror (`Manojb/stable-diffusion-2-1-base`,
  the link in upstream's README; Stability AI's repository is gone). VAE byte-equal to a local
  copy; UNet and text encoder match a second mirror's hashes; no hash published by Stability AI
  itself was found.

### 2.3 Prompt-policy sensitivity check (released weights, 500 development images, 1,014 words)

| | tags from the input | empty prompt | fixed sentence | low-quality input | clean image |
|---|---|---|---|---|---|
| word accuracy, PARSeq (%) | 14.99 | 14.89 | 15.29 | 19.23 | 95.07 |
| word accuracy, independent (%) | 14.60 | 14.69 | 14.00 | 15.78 | 84.62 |
| PSNR (dB) | 20.36 | 20.43 | 20.45 | 20.40 | |
| LPIPS | 0.308 | 0.312 | 0.317 | 0.801 | |

Paired, tags minus empty prompt: PARSeq word accuracy +0.10 [-0.70, +0.90] points, independent
-0.10 [-0.87, +0.65], PSNR -0.07 [-0.09, -0.05] dB, LPIPS -0.004 [-0.007, -0.001].
- The prompt policy barely matters at the start: the chosen tag policy costs nothing measurable,
  and the empty prompt would not have been a large shift on these measures.
- The released OSEDiff does not improve text reading on this split (below the low-quality input
  itself), although LPIPS improves strongly. The development degradation is about as hard as
  SA-Text level 3.
- Tagger cost: 0.018 s of 0.165 s per image, 0.93 GiB, peak 3.97 GiB against 3.04 GiB.
- Tag audit: a tag equals an annotated word in 3 of 500 images (3 of 1,048 words). Tags are scene
  words (building 238, sign 119, street sign 89, ...). Runs are bit-repeatable.

### 2.4 50-step smoke (COMPLETE; both passed)

One card, micro-batch 2 x accumulation 8 = 16 images per optimizer step, tags from the low-quality
input, 50 optimizer steps each. Folders: `phase1/osediff_2x2/smoke/baseline_lq_tags_20261227_032655/`
and `.../ocr_loss_lq_tags_20261227_033412/` (`summary.json`, step and prompt logs, checkpoint, four
pictures); pair comparison `phase1/logs/osediff_smoke_pair_comparison.json` (certified).

| | OSEDiff baseline | OSEDiff + OCR loss | increment of the OCR loss |
|---|---|---|---|
| seconds per optimizer step (median after warm-up) | 7.80 | 8.23 | +0.43 (+5.6 %) |
| of which the tagger | 0.17 | 0.17 | 0 |
| peak memory allocated (GiB) | 33.63 | 33.72 | +0.09 |
| peak memory without the tagger (GiB) | 32.69 | 32.78 | +0.10 |
| peak memory reserved (GiB) | 34.43 | 34.55 | +0.13 |
| updates replayed after a scaler skip | 0 | 2 (steps 1 and 10) | |

- Checks passed in both arms: 50 successful updates of generator and regularizer, finite losses,
  every trained generator tensor moved, the saved averaged checkpoint reloads and reproduces its
  four pictures bit for bit. OCR arm: 1,645 eligible and 1,621 supervised word instances over the
  800 images; the OCR term alone gives a gradient on the trainable generator weights (norm 18.3 on
  the probed step).
- Both arms received identical prompts for identical inputs: 800 of 800 prompt-log lines equal
  (step, image id, low-quality checksum, tags, prompt).
- Tag audit on the 800 training images of the smoke: 4.8 tags per image, 25 images without any;
  a tag equals an annotated word in 10 images (10 of 1,791 words: scene words that are also written
  in the image, e.g. "river", "store", "road"). Analysis only; tags are never filtered.
- For scale (recorded by the ScaleSR runs, 2 processes on 2 + 2 cards, same 16 images per step):
  `no_text` 7.44 s per step and 33.2 GiB peak per generator card, `no_text_ocr_loss` 7.63 s and
  33.5 GiB (+0.19 s, +0.36 GiB). Not the same hardware layout: OSEDiff used ONE card.
- At this speed a full 5,000-step OSEDiff run takes about 10.8 h (baseline) and 11.4 h (with the
  OCR loss) on one card. Commands: `phase1/osediff_2x2/FULL_RUN_COMMANDS.md`.

### 2.5 The two 5,000-step runs (RUNNING; nothing to report yet)

Started on 27 Dec 09:58 with the user's go-ahead, one card each (cards 0 and 1), by
`phase1/launch/osediff_full_run.sh`: OSEDiff baseline -> `phase1/osediff_2x2/full/baseline_lq_tags/`
(log `phase1/logs/osediff_full_baseline.log`), OSEDiff with the OCR loss ->
`.../full/ocr_loss_lq_tags/` (log `phase1/logs/osediff_full_ocr_loss.log`). About 8 s per step and
35.8 GiB each; expected end about 21:00 to 21:30 on 27 Dec. A stopped run cannot be continued (only
weights are saved, as upstream). These are the only training runs of Phase 1 and the only ones the
user approved.

NOT DONE: the scoring of their step-5,000 averaged weights on the test sets. The glue between the
restoration script and the scoring harness, the per-word tables and the summary are being written
(brief with the read-out fixed before any result exists: `phase1/osediff_eval/BRIEF.md`) and have to
pass an independent review before they run. The read-out: words read exactly, detection and
end-to-end precision / recall / F1, fixed-crop accuracy by PARSeq and by the independent recognizer,
by word size, on Real-Text and SA-Text levels 1 to 3; never end-to-end F1 alone (section 1.2).
A version of the trainer for several cards is being written in a separate worktree
(`/work/ScaleSR-p1-multigpu`, brief `phase1/osediff_2x2_multigpu/BRIEF.md`) at the
user's request; it is unreviewed, has not run, and the two runs above do not use it.

## 3. Diagnostic A — objective-glyph sensitivity (COMPLETE, run certified)

Artifacts: `phase1/diag_a/summary_20261227_021431/summary.md` (decisions, every split, components,
gradients, selection, checks) with CSV tables and `examples.png`; measurements
`phase1/diag_a/measure_20261227_021431/`; test set of record `phase1/diag_a/testset_full_round2/`.
Full run: 72 minutes on one card, 18.6 GiB.

Test set: synthetic, glyph by glyph, exact masks; 12 font faces, cap heights 16 / 24 / 32 / 48 px,
flat and natural backgrounds, ordinary words and alphanumeric strings matched in length and case.
Each group = one clean reference, one CHARACTER-CHANGING edit (a stroke removed or closed so that
the glyph becomes another character: E->F, h->n, Q->O, e->c, o->c, ...; 1,205 removals, 1,642
closures in the built set) and five HARMLESS controls of the SAME pixel L2 on the same character:
"strictly matched" (also equal changed area): dashed stroke weight, ink intensity, spot shading;
"L2-matched, natural": even stroke weight, the same ink intensity, broad shading. 2,311 of 2,538
references are read exactly by PARSeq; 2,160 groups with all five controls were measured (270 per
string class and height, 1,923 references). Rules fixed before measurement: decisions per control;
a family is definitive only if its three controls agree; an objective only if both families agree.
Precision: strict float32 (ruling after the first GPU smoke: the trainer's TF32 setting moves the
trained HaarDISTS total by a median of 8.3e-07 and at most 5.2e-05 on the canvas, against a median
sensitivity of 7.3e-04; on word crops by up to 3.5e-03).

Checks on the real models (all passed): the diagnostic's totals equal production `HaarDISTS.forward`
within 0.05 % (canvas) and 0.03 % (word crop); cross-entropies equal `Recognizer.ce` and the
context-free decoding of PARSeq within 1e-06; pixel-L2 ratio 1 within 0.03 %; numerical floors
8.0e-07 (HaarDISTS, canvas) and about 1e-06 (cross-entropies).

### 3.1 Is a character-changing defect penalized more than a harmless change of the same L2?

P = probability that the character change raises the loss more than its matched control (ties one
half); R = ratio of the mean rises. 95 % intervals are in the summary (all within +-0.02 of P).

| objective | dashed stroke weight | spot shading | ink intensity | even stroke weight | broad shading | verdict |
|---|---|---|---|---|---|---|
| HaarDISTS as trained, full canvas | P 0.20, R 0.65 | P 0.18, R 0.43 | P 0.95, R 2.46 | P 0.69, R 1.24 | P 0.01, R 0.16 | depends on the harmless comparator |
| HaarDISTS with structure weight 1 on `haar_hf_l0..2` | P 0.30, R 0.72 | P 0.16, R 0.39 | P 0.87, R 2.17 | P 0.72, R 1.48 | P 0.02, R 0.15 | depends on the harmless comparator |
| HaarDISTS as trained, word crop (secondary) | P 0.32, R 0.76 | P 0.19, R 0.50 | P 0.51, R 0.98 | P 0.63, R 1.20 | P 0.04, R 0.30 | depends on the harmless comparator |
| PARSeq cross-entropy, teacher-forced (current) | P 1.00, R 760 | P 1.00, R 118 | P 1.00, R 676 | P 1.00, R 2,230 | P 1.00, R 1,350 | NOT under-penalized |
| PARSeq cross-entropy, context-free | P 1.00, R 479 | P 1.00, R 57 | P 1.00, R 550 | P 1.00, R 1,170 | P 1.00, R 870 | NOT under-penalized |
| PARSeq feature matching | P 1.00, R 2.7 | P 0.97, R 2.0 | P 1.00, R 4.0 | P 1.00, R 3.7 | P 1.00, R 2.8 | NOT under-penalized |

- HaarDISTS does not single out character changes. It charges a character-changing stroke edit
  about as much as an even stroke-weight change of the same L2 (ratio 1.24), less than a dashed
  outline or a shading spot, and six times less than a broad shading. Putting structure weight 1 on
  the high-frequency Haar bands moves these ratios only slightly (0.65 -> 0.72, 1.24 -> 1.48) and
  changes no verdict; the same holds on the tight word crop. So `structure = 0.0` on
  `haar_hf_l0..2` is not what keeps the perceptual loss from seeing glyph identity.
- The PARSeq cross-entropy penalizes a character change hundreds of times more than any harmless
  control, in every one of the 2,160 groups for four of five controls. Feature matching: two to
  four times more.
- Size in training-loss units, median rise for one character change on one word: perceptual
  3.0 x 7.3e-04 = 0.0022; cross-entropy 0.05 x 1.12 = 0.056; feature matching 0.1 x 0.069 = 0.0069.

### 3.2 Does the teacher-forced context hide the defect? Only marginally.

Rise of the cross-entropy on the same character-changing image, context-free against teacher-forced:
all groups 1.07 against 1.10; ordinary words 0.869 against 0.857 (+1.4 %); last character of a
word 0.692 against 0.655 (+5.6 %); on the changed character alone, last position of words, 4.22
against 3.96. In alphanumeric strings the teacher-forced rise is the larger one (1.35 against
1.26). The teacher-forced context therefore hides at most about 6 % of the signal, at word ends.

### 3.3 Where the gradient goes (secondary)

On character-changing images the cross-entropy gradient has a median norm of 0.31 (0.0015 to
0.007 on the harmless controls), 22 % of its squared mass on the changed pixels and 68 % inside
the character's cell, and a step towards the clean reference lowers the loss in 96 % of images.
The HaarDISTS gradient has 0.12 % of its squared mass on the changed pixels and 1.1 % in the
character's cell: it is spread over the image and is no larger for a character change than for the
harmless controls.

### 3.4 Decision it enables, and limits

- High-frequency structure in HaarDISTS and teacher-forced context are NOT the bottleneck:
  neither "structure on the high Haar bands" nor "context-free PARSeq cross-entropy" is supported
  by this diagnostic as the one glyph mechanism for Phase 2 (the first is not identity-selective,
  the second adds at most about 6 %).
- The current OCR cross-entropy is already strongly identity-sensitive and points at the defect.
  Read together with section 1.2: the weakness of the OCR loss is not insensitivity but that,
  without text conditioning, it is satisfied by abstention and PARSeq-specific patterns. A
  Phase-2 candidate should address recognizer-specificity (planner's reading, not a tested result).
- Limits: synthetic renders; the admission rules leave five pairs (E-F, h-n, Q-O, e-c, o-c) with
  over half of the groups; the dashed-outline and spot controls are matched but not natural (hence
  the two families); words and their twins share glyphs and backgrounds; one recognizer checkpoint.

## 4. Stage-2 feasibility probe — native SenseNova-U1.5 reader (COMPLETE)

Artifacts: `phase1/native_reader/summary_1227_112833/summary.md` (every table, also ABCNet v2 as the
scorer and raw string equality), the reading `phase1/native_reader/reading/`, scores
`phase1/native_reader/scores/<reader>_<input>/scores.json`, hard-string cells
`phase1/native_reader/hard_strings/<reader>_<input>/`, latency `phase1/native_reader/latency/{none,same,other}/`,
`phase1/native_reader/IMPLEMENTATION_NOTES.md`. All on Real-Text, 847 images, 1,857 words; the
reader protocol was chosen on the development split and frozen before Real-Text was read.

### 4.1 One model restores and reads; the frozen protocol
- One model instance restores and reads: restorations through the reading-capable loader are
  bit-identical to the scored ones (8 images, no text and bind) and the understanding weights are
  unchanged by the LoRA merge (the LoRA targets only generation modules).
- Frozen protocol (spec section C): the word-level JSON prompt, answer started with an empty
  thinking block (otherwise 70 to 85 s of reasoning per image), greedy, 768 new tokens, image
  enlarged to 1024x1024 for reading, strict answer grammar, cut-off answers contribute no words.
  Exponent notation is not part of the grammar; all 3,086 coordinate literals observed across the
  432 development answers were plain integers.
- Development split, 60 images, 1024 px (exploration): word recall / precision 85 % / 77 % on clean
  images, 19 % / 21 % on `no_text` restorations, 14 % / 91 % on the upscaled low-quality images.

### 4.2 Reading and localization on Real-Text

String = the word is in the image's answer (case-insensitive, letters and digits); localized = the
official TESTR scorer applied to every reader's words and regions.

| input | reader | string recall / precision | localized end-to-end R / P / F1 | exact words | predictions |
|---|---|---|---|---|---|
| upscaled low-quality image | native reader | 51.1 / 78.2 | 44.3 / 60.3 / 51.0 | 822 | 1,364 |
| upscaled low-quality image | TESTR | 26.2 / 62.4 | 23.6 / 55.9 / 33.2 | 438 | 783 |
| upscaled low-quality image | ABCNet v2 | 28.6 / 68.8 | 27.1 / 65.5 / 38.4 | 504 | 770 |
| `no_text` restoration | native reader | 55.5 / 53.5 | 50.4 / 40.5 / 44.9 | 935 | 2,311 |
| `no_text` restoration | TESTR | 49.5 / 51.5 | 45.9 / 47.6 / 46.8 | 853 | 1,792 |
| `no_text` restoration | ABCNet v2 | 50.5 / 51.7 | 45.7 / 46.8 / 46.2 | 848 | 1,811 |
| `no_text_ocr_loss` restoration | native reader | 55.1 / 72.9 | 50.5 / 52.9 / 51.7 | 937 | 1,770 |
| `no_text_ocr_loss` restoration | TESTR | 47.6 / 74.3 | 45.1 / 69.8 / 54.8 | 837 | 1,200 |
| `no_text_ocr_loss` restoration | ABCNet v2 | 49.1 / 76.9 | 45.3 / 71.1 / 55.3 | 841 | 1,183 |

Native reader's answers (parsed / unparseable / unfinished): low-quality 794 / 52 / 1; `no_text`
825 / 14 / 8; `no_text_ocr_loss` 825 / 13 / 9. Unparseable and unfinished answers contribute no words.

- On the raw low-quality image the native reader reads about twice as many words as the spotters:
  822 words exactly and in place, against 438 (TESTR) and 504 (ABCNet v2), at a similar or higher
  precision.
- On the restorations the three readers are close in words read (native 935 and 937; spotters 837 to
  853). The native reader makes more predictions on the `no_text` restoration (2,311), hence its
  lower precision there.
- For the native reader too, the OCR loss does not add words read: 935 on the `no_text` restoration,
  937 on the `no_text_ocr_loss` restoration; precision rises from 40.5 % to 52.9 %. A third,
  independent reader agrees with section 1.2.
- For this reader the restorations add about 115 words over the raw input (822 -> 935 / 937); for
  the spotters they roughly double the words read (438 -> 853 / 837 for TESTR).
- The words that `no_text_ocr_loss` lost against `no_text` (section 1.2), localized: of the 74 lost
  exact reads the native reader gets 27 (36.5 %) from the low-quality image and 30 (40.5 %) from the
  `no_text_ocr_loss` restoration, TESTR 6 (8.1 %) from the low-quality image; of the 384 lost
  detections the native reader gets 24 (6.2 %) and 29 (7.6 %). TESTR's rows on the two restorations
  are fixed by the definition of these populations.

### 4.3 Hard-string baseline: `bind_ocr_loss` under bind with a reader's words

The words and regions that a reader predicted are given to `bind_ocr_loss` (step 5,000) as its text
input; the restoration input is always the raw low-quality image; scored by the standard harness
(TESTR below; with ABCNet v2 as the scorer each of the six cells is within 1.0 point of F1; in the summary).

| words from | read on | words given | detections | end-to-end P / R / F1 | exact words | detection F1 |
|---|---|---|---|---|---|---|
| no text (reference) | | | 1,183 | 68.7 / 43.8 / 53.5 | 813 | 67.6 |
| ground-truth words (reference) | | | 1,856 | 72.4 / 72.3 / 72.3 | 1,343 | 83.9 |
| ground-truth words, shuffled (reference) | | | 1,702 | 44.5 / 40.8 / 42.5 | 757 | 73.9 |
| native reader | low-quality image | 1,216 | 1,310 | 66.3 / 46.8 / 54.9 | 869 | 70.5 |
| native reader | `no_text` restoration | 1,925 | 1,813 | 49.3 / 48.1 / 48.7 | 893 | 74.5 |
| native reader | `no_text_ocr_loss` restoration | 1,407 | 1,342 | 65.8 / 47.5 / 55.2 | 883 | 69.8 |
| TESTR | low-quality image | 772 | 1,287 | 60.5 / 41.9 / 49.5 | 778 | 65.9 |
| TESTR | `no_text` restoration | 1,782 | 1,805 | 47.8 / 46.5 / 47.1 | 863 | 75.6 |
| TESTR | `no_text_ocr_loss` restoration | 1,182 | 1,254 | 68.3 / 46.1 / 55.1 | 857 | 67.8 |

("Words given" = the reader's words that pass the model's eligibility rule.)

- The best cells gain 1.4 to 1.7 points of F1 over no text (54.9, 55.2, 55.1 against 53.5) and 44 to
  70 words read exactly (857 to 883 against 813). Ground-truth words give 72.3 and 1,343: the
  simplest read-then-restore closes about a tenth of that gap.
- Wrong words in, wrong text out. With the words read on the `no_text` restoration the model reads
  the MOST words exactly (893 and 863) and has the LOWEST F1 (48.7 and 47.1): about 1,800 to 1,900
  words are given, half of them wrong, and the model writes them (precision 49.3 % and 47.8 %,
  near the shuffled-words control's 44.5 %).
- The reader matters on the raw input: the native reader's words from the low-quality image give 869
  exact words, TESTR's words from the same image 778, which is BELOW no text (813).
- A preview does not pay as it stands: reading the `no_text_ocr_loss` restoration gives 883 exact words
  against 869 from the raw low-quality image, for one more restoration and, with other weights,
  an exchange of weights (4.4).
- DECISION IT ENABLES: read-then-restore in one model is feasible, but with hard strings it is
  limited by the reader's recall on degraded input (44 to 50 %) and penalized by its false words.
  A Stage 2 worth training has to deal with reader errors (confidence, filtering or soft
  conditioning) and not only pass strings on (planner's reading, not a tested result).

### 4.4 Time per image and memory (one card, 100 timed images after 10 warm-up images)

| system | preview | exchange of weights | reading | conditioning | restoration | total (median s) |
|---|---|---|---|---|---|---|
| reads the low-quality image, no preview | 0 | 0 | 3.85 | 0.09 | 0.10 | 4.07 |
| preview without text by the final weights (`bind_ocr_loss`) | 0.09 | 0 | 3.98 | 0.08 | 0.10 | 4.29 |
| preview by `no_text`, weights exchanged from CPU memory twice per image | 0.10 | 1.33 | 6.97 | 0.09 | 0.10 | 8.57 |

(Medians per stage; they need not add up to the median total.)

- One model instance: 32.8 GiB held, 33.4 to 33.5 GiB peak allocated, 34.2 GiB reserved, 34.6 to
  34.7 GiB seen on the card (sampled).
- Reading is the cost: about 0.09 s per generated token (3.85 s for a median of 41 tokens, 6.97 s
  for 75), against 0.10 s for a restoration. Read-then-restore takes about 40 times as long as
  restoring.
- Means are higher than medians: 4.3 s, 6.4 s and 23.5 s per image. An answer that reaches the
  768-token limit takes about a minute (63 s in the second run). In the third run one image took
  907 s and two others 97 and 134 s, at 0.2 to 1.2 s per token instead of 0.09 s: the card was
  alone but the machine was not idle (two training runs, CPU checks and reviews of this session).
  The medians are not affected; the third run's mean is not a clean measurement.
- For scale: the full reading of 3 x 847 images took 5 h 19 min; on low-quality images an empty
  answer takes about 0.2 s.

Limits: one seed per training run; one reader prompt, chosen on 60 development images; a
multi-word entry is split with its box divided by character count; latency on a shared machine.

## 5. Development split for Phase 2 (COMPLETE)
`phase1/dev_split/` (README.md there): 500 SA-Text crops from 500 sources, 1,050 word instances
(1,014 usable), fixed low-quality inputs, exclusion list for Phase-2 configs
(`phase2_exclude_ids.txt`, `ids_sha256` aa93c302...). Caveats: (1) these images were in the training
pool of all six existing runs, so the split is held out only for runs trained with the new list;
(2) its degradation is the training degradation with fixed seeds, about as hard as SA-Text level 3;
no level-2 degradation config was found on disk; (3) the trainer's built-in validation set is
unchanged by the new list. RealCE is not usable as a second development set as it stands
(line-level annotation, roughly aligned pairs); `REALCE_NOTE.md`.

## 6. Review record and blockers

### 6.1 Independent reviews

Every piece of code that produced a number in this report was reviewed before it ran by Codex
(gpt-6.3-astra, reasoning effort xhigh, read-only), the other model family than the authors (the
planning session wrote the spec, Opus subagents wrote the code). Fix rounds went back to the same
implementer. Prompts and answers of every round: `phase1/review/gate*_{prompt,out}_r*.md`.

| what | rounds | final verdict |
|---|---|---|
| plan (spec) | 2 | PASS at round 2 |
| Diagnostic A (section 3) | 5 | PASS at round 3; after the strict-float32 change PASS at round 5 |
| Diagnostic B (section 1) | 3 | PASS at round 3 |
| native reader (section 4) | 7 | PASS at round 7 |
| OSEDiff harness (section 2) | 4 | PASS at round 3; after the attention-kernel change PASS at round 4 |
| development split (section 5) | 1 | PASS |

Two GPU runs stopped at their own acceptance checks after the review had passed. Each led to a
ruling of the planning session, and the change was reviewed again before the run was repeated:
Diagnostic A (TF32 noise on word crops -> strict float32) and the OSEDiff sensitivity check (torch
2.0.1's default attention kernel is not repeatable in half precision -> the math kernel for
inference).

Minor notes of the last review rounds that were left as they are (documentation and wording, no
number affected; listed in the last answer of each workstream): Diagnostic A round 5 (five),
Diagnostic B round 3 (two), OSEDiff rounds 3 and 4 (five), native reader round 7 (one; its wording is used in section 4.1), development
split round 1 (four, in its README and RealCE note).

NOT reviewed: the planner's tabulations in section 1.2 that are marked as such (made from reviewed
reading files, outside the reviewed harness); the evaluation of the OSEDiff checkpoints and the
trainer for several cards (both being written, neither has run).

### 6.2 Blockers and open items

- No Phase-2 mechanism has been tested. Phase 1 stops here for the Gate Review; the only training
  under way is the two OSEDiff runs of section 2.5.
- OSEDiff 2x2: no result before the two runs end and their evaluation has been reviewed and run. A
  stopped run cannot be continued. Open protocol items: Stable Diffusion 2.1 base from a mirror
  (VAE byte-equal to a local copy; UNet and text encoder match a second mirror only); the
  regularizer's LoRA is not released and starts fresh; the recorded departures from upstream
  (section 2.2).
- Every result is from one seed per run and one independent recognizer (`microsoft/trocr-base-str`).
- The development split's images were in the training pool of all six existing runs; it is held
  out only for runs trained with `phase1/dev_split/phase2_exclude_ids.txt`. No second development
  set (RealCE is not usable as it stands).
- The planner looked at 2 of the 39 contact sheets of lost words (section 1.2).
- The Phase-1 code is not committed or pushed: it is untracked in the worktree
  `/work/ScaleSR-p1`. This report, the spec and the diagnostic summaries were
  published on 27 Dec, at the user's request, as `experiments/phase1/` of the public repository
  (a cleaned copy: personal information replaced, as in the rest of that repository).
