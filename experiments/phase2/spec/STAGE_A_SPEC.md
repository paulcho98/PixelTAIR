# PixelTAIR Phase 2, Stage A — spec (contracts, estimands, acceptance)

Written 27 Dec 2026 by the planning session ("pixeltair"); amended 18:40 after the Codex plan check, round 1
(`phase2/review/gate1_stage_a_out_r1.md`: eight findings, all accepted) and 18:38 after round 2, the last
(`gate1_stage_a_out_r2.md`: the eight resolved; two new points, both corrected here without another round). Background and the reasons for every locked
decision: the research plan v4 (`~/.gemini/antigravity-cli/brain/<id>/pixeltair_research_plan.md`),
`pixeltair_runs/HANDOFF.md`, `pixeltair_runs/phase1/REPORT.md`, `phase1/HANDOFF_PHASE1.md`.
This file fixes WHAT is built and how it is accepted; it does not simulate code.

## 0. Rules for everything in Stage A

- Code: git worktree `/work/ScaleSR-p2` (branch `pixeltair-p2`, from `pixeltair-c1` 877f3e6),
  uncommitted; no commit, no push. Outputs, logs, launchers, reviews: `pixeltair_runs/phase2/`. Temporary
  files, `TMPDIR`, `HF_HOME`, `TORCHINDUCTOR_CACHE_DIR`: under `pixeltair_runs/tmp/phase2/`.
- Never written: `/work/ScaleSR`, `ScaleSR-p1*`, `train_tree_r20*`, `pixeltair_runs/train/*`,
  anything under `pixeltair_runs/phase1/`, any script of another session, another user's files.
  Phase-1 code and artifacts are READ only (`PYTHONDONTWRITEBYTECODE=1`), or copied into ScaleSR-p2 with
  the source sha256 recorded.
- Python: `/envs/scalesr/bin/python` (install nothing). Spotters through the
  unmodified harness (`scripts/eval/run_eval.py`, envs `TESTR_tair`, `abcnet_tair`, `mvr`). One exception to
  the write boundary, as in Phase 1: the harness takes its shared lock files
  `/tmp/pixeltair_eval_<spotter>_<uid>.lock`, so that evaluations of all sessions take turns.
- Cards: nothing on cards 0-1 while the OSEDiff runs live; a job on cards 4-7 runs under a guard that
  ends it when another user's process appears on its card. One GPU job of ours at a time per card.
  Implementers start NO GPU job; the planning session starts reviewed launchers.
- CPU: until the two OSEDiff runs have ended (about 21:40 on 27 Dec) no full CPU suite and no mutation
  sweep; targeted tests only, `nice -n 19`, at most 4 threads.
- Names: descriptive (`partial_all_ocr`, `text_only_kv`, ...), never coded labels, in files that the
  user reads and in run names.
- Review: Codex (gpt-6.3-astra, xhigh, read-only) before anything is executed for a result. Pass
  criterion: (1) a wrong, mislabelled or stale number, (2) concrete harm through the documented commands
  (a card in use, a live run, another user's files). Forged inputs, planted links and new code calling
  internals are out of scope. At most two rounds on infrastructure findings, then the small executed check.

## 1. Track A1 — three matched partial-guidance training runs

### 1.1 Definitions (per image b of a micro-batch; j indexes the image's annotated instances)

- K_b: instances kept by `drop_instances` (existing: with probability `text.prompt_dropout` none, else
  each with probability 1 - `text.instance_dropout`), generator `random.Random(origin_seed + 777767777)`.
- H_b (hinted): the instances the model is actually conditioned on =
  `select_instances(K_b, config.text, grid)` — the very function the conditioner applies (eligible text,
  region on the image, first `text.max_instances` = 32 of the kept ones).
- E_b (common OCR set): what `OCRLoss` supervises today = usable AND read correctly by PARSeq on the clean
  crop, capped at `loss.ocr.max_instances` = 16 by the existing generator
  `random.Random(origin_seed + 888878888)`. E_b does not depend on the model or on the gate.
- G_b = E_b ∩ H_b (guided subset).
- Supervised set S_b by the new option `loss.ocr.gate`:
  - `all` (default; `partial_all_ocr`): S_b = E_b. Bit-identical to the present code.
  - `hinted` (`partial_cond_gate`): S_b = G_b.
  - `random_matched` (`partial_random_gate`): S_b = a uniform random subset of E_b with |S_b| = |G_b|,
    drawn per image by a THIRD generator `random.Random(origin_seed + 999989999)`; which words are
    hinted does not enter, only their number.
- Loss terms unchanged: sum over the supervised instances of the micro-batch divided by its number of
  images, times `loss.ocr.ce` = 0.05 and `loss.ocr.feat` = 0.1. Every other loss term keeps its present
  spatial coverage and is not affected by the gate.
- The gate is passed by the trainer to `OCRLoss.__call__` as an optional argument whose absence means
  `all`; validation keeps calling it without a gate. A gate other than `all` with `text.mode: none` is
  refused at configuration time.

### 1.2 The three configurations (`configs/pixeltair/partial_{all_ocr,random_gate,cond_gate}.yaml`)

Identical to `a1l1.yaml` (bind, OCR loss, released ScaleSR start, seed 123) except:
`text.instance_dropout: 0.4` and `text.prompt_dropout: 0.2` (PROPOSED: the user confirms the two rates before
the runs are launched; they are plain configuration values), `data.exclude_ids` = a byte copy of
`phase1/dev_split/phase2_exclude_ids.txt` inside the worktree, `data.exclude_ids_sha256:
aa93c3020056944c77a8dfecb4a2e0d7d2ee72341b5ba18293462726817eedde` (117,784 training images, 1,711 excluded),
`loss.ocr.gate`, and the output folder. The three files differ from each other ONLY in `loss.ocr.gate` and
`paths.output_dir`. Launch layout as in Stage 1: 2 processes x 1 image x accumulation 8 = 16 images per
optimizer step, 5,000 steps.

Consequence that must hold: at every micro-batch the three runs see the same images, the same K_b, H_b and
E_b; only S_b differs. This holds for UNINTERRUPTED runs only: a resume reseeds the loader and restarts the
micro-batch index (`scalesr/trainer.py`), so a resumed run no longer matches the others step by step. The
three runs are therefore run without interruption; a run that stops is repeated from the start, or, if the
user prefers to resume it, the report says from which step the matching is lost (`compare_audits.py` shows
it).

### 1.3 Audit record

Every process appends one line per micro-batch to `OUTPUT/ocr_audit/rank-<r>.jsonl`: optimizer step,
micro-batch index, rank, image ids, and per image the instance indexes of K_b, H_b, E_b, S_b and the
eligible count before the cap. No new configuration key; written whenever the OCR loss is on; draws no
random numbers; a write failure never stops training; a fresh start refuses a folder that has one.
Scalar counts in the log: `ocr_eligible`, `ocr_set` (|E|), `ocr_hinted` (|G|), `ocr_count` (|S|).

### 1.4 Acceptance

CPU (miniature model): `all` reproduces the old loss values and random draws exactly; E_b equal under the
three gates; `hinted` supervises no instance outside H_b; `random_matched` has |S_b| = |G_b| per image and,
over many draws, picks hinted and unhinted members of E_b at the same rate; validation is not gated; the
existing suite and the mutation sweep pass with the catalogue extended for the new branches.

GPU smoke (real model, released weights, Phase-2 exclusion list, the launch layout, 3 optimizer steps per
cell, three cells):
- S1 finite losses and gradients, trained tensors moved, the existing recorder checks pass;
- S2 per micro-batch the tokens visible to the generator are exactly those of H_b (recorder, model side)
  and the supervised crops are exactly S_b of the audit (trainer side);
- S3 `hinted`: S_b = E_b ∩ H_b for every image (no unhinted word in the OCR loss); `random_matched`:
  |S_b| = |E_b ∩ H_b| and S_b ⊆ E_b; `all`: S_b = E_b;
- S4 across the three cells the audit lines agree in ids, K_b, H_b, E_b line by line;
- S5 reported: totals of the four counts, seconds per step, peak memory per card.

Launcher for the user: `phase2/launch/train_partial.sh <run> <cards> [--resume]`, modelled on
`train_here.sh` (never edited): frozen tree `phase2/train_tree_<tag>`, output `phase2/train/<run>/`, ports
29570 / 29580 / 29590, W&B entity `wandb-entity` project `PixelTAIR` with the user's key file exported and
never printed, `validation.every=250`, `PRINT_ONLY=1`. `train.save_every` is decided with the user (disk).

### 1.5 Read-out fixed before any Stage-A checkpoint exists

Checkpoint: step 5,000, averaged weights. Sets: Real-Text and SA-Text level 2 (levels 1 and 3 secondary).
Conditions per checkpoint (section 3): `complete_oracle`, `no_text`, `partial_oracle_half`,
`native_reader_candidates` (Real-Text), `noisy_strings`. Never end-to-end F1 alone: always words read
exactly, detections, detection and end-to-end P / R / F1, fixed-crop accuracy by PARSeq and by the
independent recognizer (`microsoft/trocr-base-str`), by word size, background invariance and fidelity.
Decision rule of the plan: keep the condition gate only if, on UNHINTED words of partially guided images,
`partial_cond_gate` keeps more independently readable words (TrOCR fixed crops, TESTR exact words, TESTR
detections) than BOTH `partial_all_ocr` and `partial_random_gate` (paired bootstrap over images, 95 %
interval), while hinted words stay strong (PROPOSED margin: hinted-word TrOCR accuracy not more than 2
points below `partial_all_ocr`; the user confirms).

## 2. Track A2 — zero-training diagnostics on `bind_ocr_loss` (step 5,000, averaged weights), Real-Text

### 2.1 Per-word trace of 937 -> 883 (CPU, existing Phase-1 artifacts only)

937 = words the native reader reads exactly and in place on the `no_text_ocr_loss` restoration; 883 = words
TESTR reads exactly in `bind_ocr_loss` restorations conditioned on those reader words (raw low-quality input).
Per ground-truth word (1,857), one row with: native reader exact-and-localized on the preview; TESTR
exact / detected on the same preview (837 / 1,037 totals); candidate status (given with the right string /
given with a wrong string / not given, and why: not output, no region, repeated, not eligible, over the
32-word limit); overlap of the given box's cells with the word's cells; in the hard-string restoration:
TESTR detected / exact, ABCNet v2 exact, PARSeq fixed-crop correct. The fixed-crop readings of the
hard-string restoration are NOT saved (that cell ran only the spotters): they are made new, by one PARSeq pass
over the saved PNGs with the existing checkpoint and the harness's own crop code (`scripts/eval/crops.py`),
on the CPU (about 1,850 crops). Tables: for the 937 words, the FINAL OUTCOME in the hard-string restoration,
mutually exclusive: (b) not given (by reason), (c) given but mislocalized, (d) given and localized but not
read exactly by TESTR in the output, split by the fixed-crop reading (restoration loss vs spotter miss),
(e) read exactly by TESTR; cross-tabulated against a separate flag (a) "TESTR does not read the word on the
SAME preview" (evaluator disagreement at the source). The same table for the words outside the 937.
In both tables the classes are assigned in this order of precedence, so that they cannot overlap: a word
that TESTR reads exactly in the output is (e), whatever was given (22 words of nine images without any
candidate are read); the remaining words are (b), else (c), else (d).
Acceptance: the script reproduces 937, 883, 837, 1,407 words given and the official score files exactly, or
stops.

### 2.2 Four-arm grounded word KV probe

Fixed across arms: weights; restoration input = raw low-quality image; candidates = the frozen file
`phase1/native_reader/hard_strings/native_low_quality/predicted.jsonl` (847 rows, 1,216 words used: strings,
boxes, order, filtering as they are); bind visibility = cells of the candidate's box; the generation prompt
prefix. Only the keys and values of the candidate words' tokens differ:

1. `text_only_kv`: the stock path (each word encoded alone as ` "{text}"` after the think start).
2. `matched_context_blank_image_kv`: as arm 3 with a uniform grey image in place of the low-quality image.
3. `correct_image_grounded_kv`: the reader's own recorded answer (`reading/low_quality/raw/<id>.json`:
   prompt, answer prefix, `token_ids`) is teacher-forced through the understanding stream on the image it
   was read from (frozen protocol: x4 Lanczos, then 1024x1024, native float32 rotary frequencies, no
   autocast); the keys and values of each candidate word's token span are taken at every layer.
4. `wrong_image_grounded_kv`: as arm 3 with the low-quality image of another Real-Text id (fixed
   derangement; the donor shares no normalized string with the target's candidates or ground truth).

Token span of a candidate. The word's CHARACTER INTERVAL is its characters inside its `text_content`
literal, after JSON unescaping (a multi-word entry is split exactly as `protocol.entry_words` splits it).
Two span rules, both implemented, fixed before any result:
- `quoted` (PRIMARY): every token of the recorded answer that overlaps the character interval, plus, for the
  first word of an entry, the token that holds the literal's opening quote, and, for the last word of an
  entry, the token that holds its closing quote. It mirrors the stock template ` "{text}"` (stock tokens of
  `NO`: ` "`, `NO`, `"`; over the 1,216 candidates 4,503 stock tokens, 4,421 `quoted`, 2,112 `word`). For
  1,153 of the 1,216 candidates it includes the position from which the reader predicts the word's first
  token; not for the 21 whose opening quote shares a token with the word's start and the 42 later words of
  a multi-word entry.
- `word` (SECONDARY, a sensitivity row): only the tokens that overlap the character interval.
A token may hold neighbouring characters (`Beans,` is recorded as tokens that decode to `Beans,"`): the
check is that the interval is covered and that its text equals the candidate string, not that the decoded
tokens equal it. All tokens of the span give keys and values. The reconstruction of the candidate list
from the raw answers must equal `predicted.jsonl` for all 847 images, and every used candidate must have a
span (100 %), or the run stops. Stock and grounded spans have different numbers of tokens per word (4,503
stock tokens against 2,112 word-overlapping answer tokens over the 1,216 candidates): the arms differ in
the keys and values AND in the number of columns per word; the set of image cells that sees a word does not.

Position: cached keys carry their rotary position. PRIMARY: each word's keys are moved from the temporal
index they had in the reading to the indexes the stock path gives a word (`attach`, `attach + 1`, ...;
spatial index (0, 0), as `text.position` is false): un-rotated with the frequencies of the reading, rotated
with the rotary modules of the restoration path. Values are not rotated. A flag keeps the native index
(secondary, not run without a ruling). Every token of a word's span is visible to exactly the cells of
that word's box, and to no other cell.

Checks before any Real-Text score (on a drawn image and the first 16 images with candidates), all recorded:
- U1 the rebuilt prompt has the recorded `prompt_tokens` and `image_tokens`, the image has the recorded hash;
- U2 teacher-forced on the correct image (arm 3), over the checked cases together, the recorded token is the
  most probable next token or tied with it at 99 % of the positions or more AND the strict most probable one
  at 98 % or more; both shares reported for arms 2 and 4 too, where they are expected lower; arm 1 has no
  answer sequence and no such number. (RULING of 27 Dec 19:03, after the first run of the checks on the real
  model and before any Real-Text score: the first wording, 99 % strict, was set without a measurement; the
  run gave 98.56 % strict and 99.35 % top-or-tied on the correct image, 76 % and 79 % on the blank and the
  wrong image; forcing the whole answer in one pass is not bit-identical to token-by-token generation in
  bfloat16 (answer keys differ by 1.0 % on average while the prompt cache is bit-identical), so near-ties
  flip. The checks record the logit margin of every disagreement.)
- U3 the character interval of every candidate is covered by its span and its text equals the candidate
  string; tokens that belong to two candidates are counted and reported;
- U4 rotary: un-rotation then rotation to the same index returns the key (bfloat16 tolerance); the same
  sequence run with all temporal indexes shifted by a constant gives the same un-rotated keys (tolerance);
- U5 injection: the stock keys and values passed through the injection path give a restoration bit-identical
  to the stock path;
- U6 the set of visible image cells of every candidate equals that of the stock path, arm by arm, and each
  token column is visible to the cell set of its own candidate only (the number of columns may differ);
- U7 `text_only_kv` restorations are bit-identical to `hard_strings/native_low_quality/restored` (16 images
  in the checks, all 847 in the run); an image without candidates is bit-identical in all arms.

Read-out per arm (all 847 images): TESTR (primary) and ABCNet v2 words read exactly, detections, detection
and end-to-end P / R / F1; fixed-crop accuracy by PARSeq and TrOCR on eligible ground-truth words, all and
split into words with a candidate at their place / without; the wrong-candidate subset (candidate at the
place of a ground-truth word with another normalized string): share reading the ground truth, share reading
the candidate, by both recognizers; outside-box PSNR against the no-text output of the same weights
(invariance) and against the clean image (fidelity); paired bootstrap differences 3-1, 3-2, 3-4, 2-1.
Reference rows: no text (53.5 F1, 813 words) and Phase-1's hard-string cell (54.9 F1, 869 words), which arm 1
must reproduce. Interpretation rule: a compatibility diagnostic, not a veto on learned grounding.

## 3. Shared evaluation module (`scripts/phase2/evaluation/`)

A CONDITION is a folder `<condition>/{run.json, C4/<id>.png, hints.jsonl, COMPLETE}`: the restorations of
one set by one weights file, and per image the instances that were given to the model. Restoration of
ground-truth-derived conditions: the unmodified `scripts/oracle_text.py`, cell C4, on a per-condition
manifest; scoring: `run_eval.py --external` (spotters), per-word official matching, both crop readers,
background errors twice (against the no-text output and against the clean image).

Per ground-truth word, keyed `(id, instance_index)`: group `hinted` / `unhinted` (a hint at its place:
for ground-truth-derived conditions the word itself was given; for reader candidates a candidate matches
it by the official localization rule), whether the word is CONDITIONABLE at all (`select_instances`:
printable ASCII, 1 to 25 characters, on the image, within the first 32; SA-Text level 2 has 2,206 words of
which 2,168 are conditionable) and whether it is scorable on fixed crops (`OCRLoss.usable` and not empty
after normalization) — two different filters, both kept as columns; every ground-truth row stays in the
table. Hint string status (`right` / `wrong` / `none`), size stratum
(below 16, 16-24, 24-32, 32-48, 48 px and above), TESTR detected / exact, ABCNet v2 exact, PARSeq and TrOCR
fixed-crop reading and correctness. Group metrics are recall-type only (a spotter detection belongs to no
ground-truth word, so precision is reported per condition, not per group).

Conditions for the Stage-A checkpoints (fixed seeds, built once per set, reused for every checkpoint):
`complete_oracle` (all conditionable words), `no_text`, `partial_oracle_half` (each conditionable word
hinted with probability 0.5 by sha256 of salt, id and index; a word that is not conditionable is never
hinted and is reported as its own group, outside the hinted / unhinted comparison), `native_reader_candidates` (Real-Text: the frozen file of
2.2), `noisy_strings` (all conditionable words' boxes; each word's string gets one same-class character substitution with
probability 0.3; corrupted words reported as: reads the ground truth / reads the corrupted string).
Summary: one table per set and condition, hinted and unhinted rows, the same unhinted words under
`no_text` and `complete_oracle` side by side, bootstrap intervals over images (10,000 resamples, the
harness's seed), invariance and fidelity as separate columns.
