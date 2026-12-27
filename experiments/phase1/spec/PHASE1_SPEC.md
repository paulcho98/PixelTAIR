# PixelTAIR Phase 1 — spec (contracts, estimands, cells, acceptance)

Written 2026-12-26 22:25 KST by the planning session; revised the same evening after the plan check (round 1: eight corrections, `review/gate1_out_r1.md`; round 2: PASS with two wording notes, applied, `review/gate1_out_r2.md`). Changed later that evening by the user's decision: in section D the OSEDiff arms are conditioned on RAM + DAPE tags of the low-quality input (primary), with empty and fixed-sentence prompts as diagnostics, and a prompt-policy sensitivity check on the development split is added (previous text: `PHASE1_SPEC.r2.md`). Lightweight on purpose: it fixes what is
measured and what counts as done, not how the code looks. Source of intent: the user's Phase-1
brief and `pixeltair_research_plan.md` (v3.1), steps 2 to 5.

Phase 1 is DIAGNOSTIC AND SETUP ONLY. No new PixelTAIR method training. The only training-like
compute is the 50-step OSEDiff smoke (workstream D). Everything stops at the Gate Review.

## 0. Shared ground rules

Paths
- Code of record for this phase: git worktree `/work/ScaleSR-p1`, branch
  `pixeltair-p1` (from `pixeltair-c1`, commit 1e69541). `weights` there is a symlink to
  `/work/ScaleSR/weights` (never `git add` it; never `git add -A`).
- New code goes under `ScaleSR-p1/scripts/phase1/<workstream>/` and
  `ScaleSR-p1/tests/phase1/<workstream>/`. NOTHING under `ScaleSR-p1/scalesr/` is edited: the
  package stays byte-identical to the code the six runs were trained and scored with, so that
  restorations made here can be checked bit for bit against the scored ones. Instrumentation is
  done from outside (forward hooks, wrapper functions, subclasses in the new scripts).
- OSEDiff upstream clone: `/work/OSEDiff` (commit cdd3b7b). Upstream files are
  not edited; the harness lives in `ScaleSR-p1/scripts/phase1/osediff_2x2/` and imports from both.
- All outputs, logs, launch scripts: `/work/pixeltair_runs/phase1/<workstream>/`
  (`diag_a`, `diag_b`, `native_reader`, `osediff_2x2`, `dev_split`, `logs`, `review`).
- Never touch: `/work/ScaleSR` (in place), `pixeltair_runs/train_tree_r20*`,
  `pixeltair_runs/train/*`, any running `.sh`, any existing file under `pixeltair_runs/` outside
  `phase1/` and `tmp/phase1/` (read-only use of `manifests/`, `trained_scores/`, `oracle/`,
  `train/<run>/weights/` is the point).
- Environment for workstreams A, B, C and E (everything that runs the ScaleSR model or its
  scoring): `/envs/scalesr/bin/python` (python 3.10, torch
  2.11.0+cu128, transformers 4.57.1, peft 0.20.0; no diffusers, no pytest, no matplotlib; INSTALL
  NOTHING THERE). Spotters run through the existing evaluation harness and its own pythons (see
  `pixeltair_runs/diagnosis/score_trained.sh`). EXCEPTION, workstream D only: the OSEDiff harness
  runs in its own new uv venv under `/work/envs/` and imports the ScaleSR data and
  OCR-loss modules from the worktree into that environment (same source files, another torch
  version; the versions are recorded).
- Always export `TMPDIR=/work/pixeltair_runs/tmp/phase1/tmp`,
  `HF_HOME=/work/pixeltair_runs/tmp/phase1/hf`,
  `TORCHINDUCTOR_CACHE_DIR=/work/pixeltair_runs/tmp/phase1/inductor`,
  `UV_CACHE_DIR=/work/pixeltair_runs/tmp/phase1/uv`, `PYTHONDONTWRITEBYTECODE=1`.
  The root disk is full and the HF_HOME inherited from the shell belongs to another user.
- Downloads go through the native Hugging Face Xet client (`hf download` /
  `huggingface_hub.snapshot_download`), never hand-rolled HTTP. Keep more than 30 GB free on
  `/mnt/nvme1n1`.

EXCEPTION for the spotters' shared locks (planner's ruling after the code reviews): the
evaluation harness serializes spotter passes of this login through lock files
`/tmp/pixeltair_eval_<spotter>_<uid>.lock` (`scripts/eval/run_eval.py::spotter_lock`; scratch
folders are private, the lock exists so that heavy spotter stages take turns). Phase-1 spotter
passes use these SAME locks exactly as the unmodified harness does, also in runners of their own,
so that a Phase-1 pass and the live scoring chain never run the same spotter side by side. This
is the only permitted touch of a file outside the Phase-1 trees. A pass holds the lock for its
duration (minutes); a live evaluation reaching that spotter waits meanwhile, and vice versa.

Compute discipline (a training run is live on cards 0-3 until about 09:00 on 27 Dec)
- Implementers do NOT use any GPU and do NOT launch scoring. CPU work is limited to small
  targeted unit tests of the new code: `nice -n 10`, `OMP_NUM_THREADS=4`, no full suites
  (`tests/pixeltair/run_cpu.py`), no mutation sweeps, nothing longer than about two minutes.
- GPU jobs are launched only by the planning session, one at a time, on a card it has coordinated,
  after the Codex review of the code that produces the numbers. Every GPU entry point therefore
  takes `--device`, has a `--limit N` (first N items) smoke mode, writes into a NEW output folder
  (refuses a non-empty one), writes a `run.json` with inputs, hashes and code hash, and ends its
  log with one anchored line `PHASE1_<NAME>_DONE exit=0` (or a non-zero code).
- Every launcher is a new file under `pixeltair_runs/phase1/<workstream>/`; a script is never
  edited while an instance of it runs.

Names: descriptive run names only (`no_text`, `no_text_ocr_loss`, `bind`, `bind_ocr_loss`,
`sentence`, `sentence_ocr_loss`; conditions "no text", "bind", "sentence"). Coded names
(`a0l1`, `C4`, ...) exist on disk; map them silently in tables and reports.

Benchmarks are for confirmation only. Any design choice made in Phase 1 (reader prompt wording,
parsing rules, thresholds other than official ones) is made on the development split of
workstream E, then applied once to Real-Text.

Run facts used below (all step-5,000 averaged weights, `train/<run>/weights/ema-step-5000.safetensors`;
Real-Text = `manifests/realtext.jsonl`, 847 images, 1,857 ground-truth words; LQ 128x128, restored
to 512x512; existing restorations in `trained_scores/<run>/step-5000/oracle/realtext/<C0|C4>/<id>.png`
with C0 = no text, C4 = bind; existing spotter outputs and crop reads under
`trained_scores/<run>/step-5000/eval/realtext/`).

## A. Diagnostic A — objective-glyph sensitivity (no retraining)

Question: do the current training objectives penalize a character-changing glyph defect more
than a harmless appearance change of the same pixel magnitude, or not?

Test set (synthetic, deterministic from a seed, saved to disk with exact masks)
- Base items: text rendered glyph by glyph at fixed origins with system TrueType fonts onto a
  512x512 canvas, so that every character has an exact pixel mask and replacing one glyph moves
  nothing else. Factors: string class (ordinary words; alphanumeric strings matched to the words
  in length and letter case pattern, e.g. random letters and digits), text height (16, 24, 32,
  48 px cap height), font (at least 6 distinct faces spanning sans, serif and mono; the system
  has only the DejaVu families and Google Sans, so faces may also be taken from the TeX Gyre
  OpenType files under `/work/texlive/.TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre/`),
  background (flat colour; a
  natural patch cut from SA-Text training images outside every text polygon), ink/background
  contrast. The reference is kept only if the frozen PARSeq reads it exactly (the same rule as
  `loss.ocr.require_gt_readable`).
- Character-changing defect (CC): one character is replaced, in place, by a confusable partner
  from a curated list of stroke-removal and stroke-closure pairs (examples: E to F, Q to O, R to
  P, e to c, h to n, 8 to 3, G to C as removals; the reverse directions as closures/additions).
  A (font, pair) is admitted only if the smaller glyph lies inside the larger one numerically
  (containment of its mask in the 1-px dilated larger mask at least 0.9), so the edit really is
  the removal or addition of a stroke. The defect mask is the exact set of changed pixels. The
  truth of the edited image is the new string; no recognizer is used to accept or reject a CC
  item (that would select on the outcome).
- Harmless variants (H) of the SAME character in the same cell, each matched to its CC partner:
  (H-weight) stroke-weight change of the unchanged glyph, changed pixels spread along the whole
  outline, same sign of ink change, changed area within 10 % and L2 norm equal; (H-photo) ink
  intensity change over the whole glyph, L2 equal; (H-shade) a smooth low-frequency shading patch
  in the cell background that touches no ink, area within 10 %, L2 equal. "L2 equal" means
  ||x_variant - x_ref||_2 over the image equals that of the CC partner within 1 % (by amplitude
  scaling).
- Planner's ruling of 26 Dec (late evening), before any measurement (the build showed that equal area AND
  equal L2 force the stroke-weight change into dashes along the outline and the shading into a
  small strong spot that can look like a dot or an accent, i.e. variants that are matched but not
  clearly harmless): two harmless families are measured and NEVER pooled. Family "strictly
  matched" = the three types above (shading spots drawn in the ink colour are flagged and also
  reported without). Family "L2-matched, natural" = an even stroke-weight change over the whole
  outline and a broad shading, both with equal L2 and free area, plus the same ink-intensity
  change. Every estimand is reported per harmless type. The verdict per objective is given per
  family; "under-penalized" (or "not under-penalized") is stated for the objective as a whole
  only if both families agree, otherwise the read-out is "depends on the harmless comparator"
  with both families shown. A natural background may be a whole SA-Text training image with the
  word placed outside every annotated polygon.
- Planner's rulings after the first code review, also before any measurement. (R1) The primary
  population for the two-family decision is the groups that contain the character-changing
  variant and ALL FIVE distinct controls; available-case estimates are reported separately with
  the missingness by height, direction and pair. (R2) Decision per harmless TYPE: the tie-adjusted
  probability and the difference of means both clear of neutral on the same side with their 95 %
  intervals, on at least 30 distinct references; per FAMILY: definitive only if its three types
  agree, otherwise "mixed within the family"; per OBJECTIVE: definitive only if both families give
  the same definitive decision, otherwise "depends on the harmless comparator". No inferential
  decision on smoke runs. Admissions are geometric only, never by a recognizer: a character
  change must have the net ink sign of its label and at least 60 % of its change energy in that
  direction; both stroke-weight controls must keep the topology and stroke continuity of the
  final image; the broad shading is tapered, with a peak of at most half the ink contrast, and
  may extend over the word's box (not only the character's cell), because inside the cell the
  same L2 would need a peak near the ink contrast; the ink-intensity control must keep local
  contrast and polarity on every ink pixel. The summary prints, per objective, the numerical
  floor of the measurement (the largest deviation in the direct comparisons with the unmodified
  loss code) and marks rows whose median sensitivity is below ten times that floor; the mark is
  descriptive and changes no decision. The tolerances of the direct comparisons are set by the
  planner from the smoke run and recorded.
- Planner's ruling on precision, after the first smoke on the GPU (27 Dec): HaarDISTS is measured
  in STRICT float32, with TF32 switched off for matrix products and for cuDNN in every HaarDISTS
  computation (totals, components, word crops, gradients, direct comparisons). Evidence (a probe
  on six groups of the built set): with TF32 as the trainer has it, the batched total and the
  one-image `forward` differ by up to 6.6e-06 on the canvas and 3.6e-03 on word crops, although
  a repeated call is bit-identical; in strict float32 they differ by at most 2.5e-07 and 7.1e-06.
  Strict canvas sensitivities there have a median of 9.6e-04 and crop sensitivities of 4.2e-02
  (minimum 3.3e-03), so TF32 is implementation noise of up to two thirds of the smallest crop
  sensitivity. The diagnostic asks what the objective penalizes, so it measures without that
  noise; the trainer's setting is reported as a descriptive line (median and maximum deviation
  of the trained total under the trainer's TF32 flags from the strict value, on the directly
  checked groups) and changes no decision. The recognizer objectives already forbid TF32.
- Target size: at least 2,000 matched groups after filtering, balanced over string class and text
  height. Saved: images, per-character masks, defect masks, a table with every factor.

Measurements, per variant v of reference r (target = the clean reference, prediction = variant)
- (a) HaarDISTS exactly as trained (`scalesr.losses.perceptual.HaarDISTS`, the configured
  ConvNeXtV2-H weights, `haar_weight` 1.0, window 16/8): the total, and every component's texture
  and structure reading from `_component_readings` (raw_rgb, raw_l0..2, haar_ll_l0..2,
  haar_hf_l0..2). Two totals: the trained one (structure weight 0 on haar_hf_l0..2) and the
  counterfactual with structure weight 1 on them. Evaluated on the full 512x512 canvas (as in
  training) and, secondarily, on a tight crop around the word (what a text-weighted, unreduced
  variant would see).
- (b) teacher-forced autoregressive PARSeq cross-entropy, exactly `Recognizer.ce` on the rectified
  32x128 crop with the ORIGINAL string: CE(v) - CE(r).
- (c) context-free non-autoregressive PARSeq cross-entropy: decoder context is the start token
  only, all positions are queried at once (the `decode_ar=False` branch of `PARSeq.forward`), no
  refinement iteration, same averaging as (b): CE(v) - CE(r).
- (d) PARSeq feature matching exactly as in `OCRLoss`: mean |features(v) - features(r)|.
- Pixel L2 as the calibration row (ratio 1 by construction).
- Each also in training-loss units (perceptual 3.0, CE 0.05, feature 0.1).
- Secondary: for (a) total, (b), (c), (d) the gradient with respect to the variant image: the
  share of squared gradient inside the defect mask and inside the character mask, and the
  directional derivative towards the reference.

Estimands: for each objective, over matched (CC, H) pairs: mean and median sensitivity of each,
the ratio of means, the median paired log-ratio, and P(sensitivity(CC) > sensitivity(H)) + 0.5 x P(sensitivity(CC) =
sensitivity(H)) (called "the probability" below), with bootstrap 95 % intervals over base items. Sensitivities can be zero or
negative (a CE difference is signed): the paired log-ratio is taken over pairs in which both
sensitivities are strictly positive, and the number of excluded pairs is reported per cell; the
ratio of means is reported only where the harmless mean is positive, in the point estimate and in
each bootstrap replicate (replicates with a non-positive denominator are counted and reported);
the probability and the means are defined for all pairs and are the primary read-out; split by string class, text height, removal versus
closure, character position (first / middle / last), harmless type. For (b) against (c): the
same on words versus alphanumeric strings and by position (does teacher-forced context hide the
defect). Read-outs of the frozen PARSeq and of the independent recognizer on CC and H images are
reported as descriptive statistics only.

Acceptance: generator unit tests (determinism, containment, L2 and area matching, masks inside
the character cell); pixel-L2 ratio is 1 within 1 %; feature(r, r) is 0 and HaarDISTS(r, r) is 0
within an absolute tolerance that is measured and stated (its statistics are not exactly 0 on
identical inputs in float32), and the trained total equals `HaarDISTS.forward` on the same pair;
tight crops for HaarDISTS have at least 32 pixels on each side; (b) equals `Recognizer.ce`; the
context-free CE of a clean reference is finite and its argmax decoding equals PARSeq run with
`decode_ar=False, refine_iters=0`.
Outputs: `phase1/diag_a/` test set, `results.jsonl`, `summary.md` (tables with intervals and the
verdict per objective: under-penalized or not), one contact sheet of examples.

## B. Diagnostic B — pre-/post-VES and the compact lost-instance audit (inference only)

VES (`scalesr/models/ves.py`): output = detail + sum over four frequency bands of
coefficient_b * band_b(observation - detail), where `detail` is the head's image and
`observation` is the upscaled low-quality input. Question: does this step turn correctly restored
glyphs into wrong ones?

B1 instrumented restoration on Real-Text (847 images), step-5,000 averaged weights:
`bind_ocr_loss` under bind, `no_text_ocr_loss` under no text, and `no_text` under no text (the
control needed by the audit). `detail` is captured with a forward hook (no edit of `scalesr/`);
per image are saved: the post-VES output finished exactly as the pipeline does, the pre-VES
`detail` finished by the same function with the same options, and the 4x16x16 VES coefficients.
Acceptance: the post-VES image of every one of the 847 images is bit-identical to the existing
scored PNG of that run and condition; if not, the differences are quantified (count of images,
max absolute difference, PSNR) and the cause is named before anything else is read from the run.

B2 transition tables. Unit: a ground-truth word that the OCR loss's own eligibility accepts
(`OCRLoss.usable`), cropped from the pre-VES and the post-VES image with `rectified_crops` on the
ground-truth polygon. Readers: the frozen PARSeq (`Recognizer.read`, 32x128) and one independent
recognizer of another architecture and training set (first choice `microsoft/trocr-base-str`
through transformers, on a larger rectified crop; the HQ-crop accuracy of both is reported as
calibration). Correct = equality under the rule of the existing crop score
(`evalcommon.normalize_text`: lower-case, ASCII letters and digits only), which is the primary
rule; raw string equality (case and punctuation kept) is reported next to it. Per run
and reader: the 2x2 table {correct, wrong} before x {correct, wrong} after, the rate "correct
before, wrong after", its reverse, and an exact McNemar test. Third view: TESTR end to end on the
pre-VES images with the official protocol, matched per ground-truth instance against the
existing post-VES result (detected / exact-read transitions). Also: mean VES coefficient per band
inside ground-truth text polygons versus outside, per run.

B3 lost-instance audit, `no_text` against `no_text_ocr_loss`, Real-Text, no text, official TESTR
threshold as the primary:
- per ground-truth instance: retained / gained / lost / missed by both, for exact end-to-end
  reads and separately for detection, from the existing spotter outputs with the official
  matching. Acceptance: the per-run totals reproduce the official score files (`scores/testr/C0.json`,
  `results.none.totals`): exact end-to-end hits 853 and 837, detection hits (matched ground-truth
  words) 1,405 and 1,037 out of 1,857; the numbers of predictions, 1,792 and 1,200, are checked
  separately as counts of detections, not as transitions. The list is saved as `phase1/diag_b/lost_instances.json`
  (image id, instance index, text, polygon, category) for workstream C;
- for the lost instances: aligned crops (low-quality input, ground truth, `no_text` output,
  `no_text_ocr_loss` before and after VES) as contact sheets, and fixed-crop reads by PARSeq and
  the independent recognizer on each, i.e. how many lost words are still readable on the fixed
  crop (lost by detection) and how many are not (glyphs gone);
- TESTR confidence sweep: one spotter pass with a low inference threshold on the two runs'
  outputs, then detection and end-to-end precision / recall / F1 and the recovery of the lost
  instances across thresholds. Acceptance: filtering the low-threshold pass at the official
  threshold (0.4 in the loaded configuration) reproduces the official numbers exactly; the
  evaluator's own formatting cut-off (score above 0.1) is kept, so the sweep covers thresholds
  from just above 0.1 upwards, and per-instance matches are taken from the official matching
  before it is reduced to per-image counts;
- the pre-/post-VES reads of B2 restricted to the lost instances.

Outputs: `phase1/diag_b/` images, tables as CSV and `summary.md`, contact sheets.

## C. Stage-2 feasibility probe — native SenseNova-U1.5 reader (inference only)

C1 reading-capable loader: one model instance that keeps the language-model head and the prompt
modules (`release_prompt_weights` is not applied) and can both restore (generation stream with a
merged ScaleSR LoRA) and read (native understanding stream). Acceptance: its restoration of a
fixed set of images equals the standard pipeline's output for the same weights and condition bit
for bit; the understanding stream's weights are unchanged by the LoRA merge (the LoRA targets
only `_mot_gen` modules; assert by comparing tensors with a freshly loaded base).
If one instance cannot do both, two instances are used and that is reported as a blocker for the
latency claim.

C2 native reading and localization on Real-Text for three inputs: (a) the raw low-quality image,
(b) the `no_text` step-5,000 restoration, (c) the `no_text_ocr_loss` step-5,000 restoration (both
exist on disk). Input (a) is given to every reader as the 128x128 file upscaled x4 with
`scalesr.infer.resize_input` (Lanczos) to 512x512, exactly what the restoration model receives, so
all three inputs and all coordinates live in the 512x512 frame; for the spotters it is written
as a 512x512 PNG that the evaluation harness accepts (the harness refuses the 128x128 JPEG). Prompt wording, output format, decoding settings and the parsing of words and
boxes are developed on the development split only and frozen before Real-Text is touched.
Scores per input: word recall / precision / F1 by string (multiset per image; under the crop
score's rule, and under raw string equality), end-to-end recall / precision / F1 with localization (predicted region matched
to the ground-truth polygon by the spotters' official rule), recall on the lost-instance words of
B3, share of unparseable answers. External reader baseline on the same three inputs with the
same matching: TESTR (official threshold; results for (b) and (c) exist, (a) is new) and ABCNet
v2.
Latency of the simplest read-then-restore system on one card, per image, medians over at least
100 images after warm-up, with CUDA synchronization: preview restoration + reading and
localization + text conditioning + final restoration + everything else, and the total; peak VRAM
(allocated, reserved, and as seen by nvidia-smi).

Planner's rulings on the reader protocol, all fixed on the development split before any Real-Text
image was read (27 Dec). Prompt: the word-level JSON prompt `words_json_read_all`, empty system
message, the answer started with an empty thinking block (without it the model reasons for 70 to
85 s per image), greedy decoding, 768 new tokens. Image size for reading: 1024x1024 (decided by
the pre-stated rule on 60 development images: pooled low-quality and restored difference of
localized end-to-end F1, 1024 minus 512: -0.5 [-2.6, +1.6]; ground-truth input +15.0 [+5.6,
+24.6]); boxes are thousandths of the image and are mapped to the 512x512 frame. Answer grammar:
an UNFINISHED answer (token limit reached) contributes no words and is its own class; a FINISHED
answer must be the thinking prefix, then a bare JSON list or one fenced list, and nothing else;
entries are objects with exactly `bbox_2d` (four numbers within 0..1000, written as integers or
plain decimal fractions: exponent notation is not part of the grammar) and `text_content` (a
string); no NaN / Infinity, no repeated member names; anything else is unparseable with zero
words. A multi-word entry is split at white space with its box divided by character count.
Three classes are reported per input: parsed, unparseable, unfinished.

C3 hard-string Stage-2 baseline: the predicted strings and regions of each reader and input are
given to `bind_ocr_loss` (step 5,000) under bind, with the raw low-quality image as the
restoration input, and the result is scored by the standard harness on Real-Text. Cells: native
reader x {(a), (b), (c)}; TESTR as the reader x {(a), (b), (c)} when time allows, (a) first.
Reference rows that exist: no text 53.5, ground-truth bind 72.3, shuffled bind 42.5 (TESTR
end-to-end F1). Reported with detection and end-to-end P / R / F1 and exact word counts.

Outputs: `phase1/native_reader/` predictions per image (raw answer, parsed words and boxes),
score tables, latency table, `summary.md`.

## D. Matched pixel (ScaleSR) versus one-step latent (OSEDiff) 2x2 — setup and smoke only

Cells: {OSEDiff, ScaleSR} x {task fine-tuning without OCR loss, the same plus the identical
PARSeq CE + feature OCR loss}; no scene transcription is given to either model. The ScaleSR half
exists (`no_text`, `no_text_ocr_loss`).

Matched protocol for the OSEDiff half (each line is verified against the recorded configuration
of the two ScaleSR runs and written into a protocol table with "matched / backbone-native / open"):
- data: `/mnt/sdb/text_restoration/tair_published/sa_text`, the same exclusion list
  (`configs/pixeltair/satext_test_ids.txt`, sha 92298eb9...) with source-level exclusion, 118,343
  images, one 512x512 view per image;
- degradation: the same class and file (`scalesr.data.degradation.Degradation`,
  `configs/degradation.yaml`), low-quality image at 512x512 as the model input;
- exposure: 5,000 optimizer steps x 16 images; seed 123;
- conditioning (USER'S DECISION of 26 Dec, late evening). Principle: match what information the models can
  access, and keep each model's established conditioning interface; do not force identical
  prompt formats at the cost of one pretrained model. Rule for all four cells: no ground-truth
  transcription, no ground-truth localization and no clean-image-derived caption is supplied as
  a conditioning input (ground-truth images and text labels remain training supervision).
  ScaleSR keeps its fixed restoration prompt. OSEDiff, PRIMARY policy, both arms, training and
  evaluation: frozen RAM + DAPE tags extracted from the actual low-quality input through
  upstream's own test-time tagger (`test_osediff.py::get_validation_prompt`), i.e.
  x_hat = G(y, T(y)). This follows the paper's formulation (tags from the low-quality image) and
  the released inference path; it DIFFERS from the public training script, which tags the clean
  target: that difference is documented, and excluding clean-image tags is a deliberate
  restriction of this experiment, not a claim that upstream is wrong. Safeguards:
  (i) the tags come from the very low-quality realization the restorer receives in that step
  (same degradation draw, same crop); nothing is cached across realizations;
  (ii) the tagger is frozen and logged: checkpoint files and hashes, preprocessing, the emitted
  tags and the final prompt string passed to the text encoder, per image; the baseline arm and the
  OCR-loss arm receive identical prompts for identical input realizations;
  (iii) ground-truth words are never used to filter or alter tags; the overlap of tags with
  annotations is logged as an analysis only. The claim is "no ground-truth transcription
  supplied", not that no tag ever coincides with visible text;
  (iv) the negative prompt and the regularizer's guidance scale are pinned to upstream's README
  training command (the non-empty negative prompt, `cfg_vsd` 7.5), identical in both arms and
  recorded; the argument parser's empty default is not used;
  (v) cost: the tagger's time and memory are reported separately AND inside OSEDiff's
  end-to-end totals; the OCR loss's increment is measured against the same pipeline without it.
  The empty string and one fixed sentence (the first sentence of ScaleSR's prompt: "Faithfully
  restore and enhance the degraded image with high realism and fidelity.") stay available as
  DIAGNOSTIC policies behind the same required switch; under them RAM and DAPE are neither
  imported nor loaded. Note for the record: with an empty positive prompt the guidance
  difference of the regularizer's frozen teacher carries no image content (and is zero if the
  negative prompt is empty too); the teacher's prediction and the distribution-matching loss do
  not vanish, the regularization target changes;
- start: the released OSEDiff weights (`preset/models/osediff.pkl`), the analogue of the released
  ScaleSR weights; the regularizer's LoRA is not released and starts fresh (recorded as open);
- OCR loss: the same code object (`scalesr.losses.ocr.OCRLoss` and `load_recognizer` imported
  from the worktree), the same checkpoint (`weights/parseq-bb5792a6.pt`), ce 0.05, feat 0.1, crop
  32x128, `require_gt_readable: true`, `max_instances: 16`, sum over supervised instances divided
  by the number of images, applied to the decoded output in [-1, 1] against the clean target, with
  the same instance polygons;
- checkpoint selection: step 5,000, averaged weights with decay 0.998 (added to the harness, as
  ScaleSR reports averaged weights);
- backbone-native and therefore not matched: base objective and its weights, optimizer settings,
  precision. They are listed, not hidden.
Parity check of the existing pixel half: from the two runs' recorded configurations and logs,
state what is identical between them apart from the OCR weights, and anything (resume, reseeding,
split hash) that would make them unfit as the pixel half.

Planner's rulings after the reviews and the first GPU trial (27 Dec). (1) Updates skipped by the
fp16 gradient scaler are REPLAYED on the same 16 images until they succeed (at most 20 attempts per
phase), so that "5,000 optimizer steps x 16 images" is exact and the data stream stays aligned
with the ScaleSR runs; upstream drops such an update while consuming its data (a deliberate,
recorded departure). (2) Attention kernel: with torch 2.0.1 in half precision the default
choice of `scaled_dot_product_attention` (the memory-efficient kernel) is not repeatable from
call to call (the UNet output on an identical latent differs by about 7.5e-04; encoder, seeded
sampling and prompt are bit-identical), which turned into up to 4 to 8 grey levels in about 9 %
of the output values between two runs with one seed. INFERENCE (the sensitivity check, later
evaluations, and the pictures and reload check at the end of a training run) therefore uses the
math kernel only, under which two calls are bit-identical and which differs from the default by
a comparable magnitude (8.1e-04 against the default's own 7.5e-04 on the one latent probed, an
inference observation); the three prompt policies then differ in the prompt only. TRAINING steps keep upstream's default kernel choice (backbone-native).

Prompt-policy sensitivity check (inference only, authorized by the user, run BEFORE the smoke):
the released OSEDiff weights on the 500 development images under the three policies (tags from
the low-quality input; empty; the fixed sentence), with identical preprocessing (the 128x128
development input upscaled x4 with Lanczos to 512x512, as everywhere in this project) and
controlled randomness (the same generator seed per image for every policy; any sampling in the
VAE encoder is seeded or its use is stated). Read-outs per policy and as paired differences
between policies with bootstrap 95 % intervals over images: word accuracy and character error
rate on ground-truth-polygon crops by the frozen PARSeq and by the independent recognizer (rule of
the crop score), PSNR and LPIPS against the clean image, plus the tagger's emitted tags, time and
memory. It is a description of the starting behaviour and a check of the tagger and
preprocessing; it presupposes no direction and selects nothing on a benchmark.

Smoke: 50 optimizer steps each of the OSEDiff baseline and OSEDiff + OCR loss on one card, under
the primary policy. Recorded: peak VRAM (absolute, the tagger's share, and the increment of the
OCR loss), seconds per step after warm-up (absolute, the tagger's share, and the increment),
finite losses, OCR eligible / supervised counts above zero, a gradient on the trainable weights
from the OCR term, identical prompts in both arms for the same inputs, a checkpoint that reloads,
a few output images. Then STOP: no 5,000-step run.
Outputs: `phase1/osediff_2x2/` protocol table, smoke logs and numbers, launch command for the
full runs (not run).

## E. Development split for Phase 2

A fixed, source-disjoint development split for design and weight selection: 500 SA-Text crops
from 500 distinct source images, chosen by a seeded hash order from the training pool (which
already excludes every source of the SA-Text test set), one crop per source, at least one
eligible text instance. Saved under `phase1/dev_split/`: the ids, the sources, a manifest in the
format of `manifests/realtext.jsonl` with low-quality inputs made once with fixed seeds, the
exclusion list for Phase-2 training (test ids + every crop of the development sources) with its
sha256, and a README stating plainly that these images were in the training pool of all six
existing runs and were never held out from them (each complete 5,000-step run draws 80,000 presentations
from 118,343 images, so not every one was necessarily seen), so the split is held out only for runs trained
with the new exclusion list, and what that means for the
trainer's built-in validation set. A quick look at RealCE (`/mnt/sdb/text_restoration/RealCE`)
reports whether an English, word-annotated real subset could serve as a second development set
that no existing checkpoint has seen (counts only, no build).

## Report

`phase1/REPORT.md`: exact numbers, artifact paths, blockers, and for each diagnostic the decision
it enables. Then stop for the Gate Review.
