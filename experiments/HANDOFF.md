# pixeltair handoff (state rewritten 2026-12-27 11:00 KST: STAGE 1 IS COMPLETE: all six runs finished and scored on all four test sets; nothing of this session is running)

Read this first after a cleared session. "State right now" is what to act on; the rest is
reference. Older, longer states: `tmp/HANDOFF.before_rewrite_2020_26dec.md` (it has the
full history of how the sixth run was prepared), `..._0900_26dec.md`, `..._2035.md`,
`..._1255.md`, `..._0250.md`.

## State right now (27 December, 11:00 KST, machine clock)

RUNS (six in all; names and settings in "Names" and "Training plan")
- ALL SIX RUNS ARE FINISHED AND SCORED on all four test sets (Real-Text, SA-Text levels 1
  to 3; final averaged weights; text scores and image quality; everything reported to the
  user; tables in the "What ... shows" sections and the CORRECTION section below):
  `bind_ocr_loss` (24 Dec 19:06 to 25 Dec 08:05), `sentence` (25 Dec 08:06 to 20:24), `bind`
  (25 Dec 20:27 to 26 Dec 08:48), `no_text` and `no_text_ocr_loss` (26 Dec 08:52 to 19:40
  and 20:02), `sentence_ocr_loss` (26 Dec 20:04 to 27 Dec 08:38; code copy
  `train_tree_r20_sentence_ocr_loss`; its recorded recognizer digest, code digest and
  starting weights are those of `bind_ocr_loss`). Each: 5,000 steps, five averaged-weights
  files, complete W&B record, no error. The resume states of steps 1,000 to 4,000 of the
  first three were deleted by the user on 26 Dec; the last three still have theirs (46.8
  GB in all, deletable by the user).
- NO JOB OF THIS SESSION IS RUNNING since 27 Dec 10:50 (the last scoring chain ended with
  `CHAIN_END exit=0`: `logs/score_sentence_ocr_loss_all_sets.log`). It was the last run of
  the stage 1 plan. Follow-ups named to the user, NONE DECIDED: a sweep of the OCR-loss
  weights against the detection drop, repeats with other seeds, a longer run, stage 2
  design, the baselines' restored images.
- NOTHING IS QUEUED. All queue windows of `session_run` are finished and idle.

SCORING DONE (for the record): 26 Dec 20:06 to 27 Dec 06:09, `score_after_no_text_runs.sh`
(the two no-text runs on the two main sets, then SA-Text levels 1 and 3 for the released
weights and five runs); 27 Dec 08:43 to 10:50, `score_run_all_sets.sh sentence_ocr_loss 6
"C0 C1"`. Both on card 6, one job at a time. `python3 -I diagnosis/summary_all_sets.py`
prints the whole F1 table (six runs and released, four sets) and the paired differences.

HOW THE SIXTH RUN WAS PREPARED (26 Dec, 11:00 to 14:30; details in the older state file):
an Opus implementer added the config, tests, the GPU smoke cell and docs WITHOUT touching
`scalesr/` or `train.py`; Codex failed round 1 on one gap in the tests (a cell pointing to
another recognizer checkpoint would not be noticed), which was fixed; round 2 PASSED
(`ScaleSR/reports/pixeltair/gate2t_asl1_out_r2.md`; tree `frozen_r23`; 142 CPU tests, 412
mutations); the GPU smoke passed (`logs/smoke_r23_asl1.log`). Kept as known limits of the
tests: G2T-ASL1-R2-01 (the negative config regression depends on the literal YAML text),
R2-02 (the pairwise helper no longer asserts equal key sets), R2-03 (the dropout regression
has no micro-batch with every prompt dropped). R1-01: a resumed run reseeds its loader, so
say so when reporting a run that was interrupted. The launcher `train_here.sh` knows the
name `sentence_ocr_loss` (port 29560, four cards); the old launcher is
`tmp/train_here.before_sentence_ocr_loss.sh`.

STANDING NOTES
- GITHUB (user's requests of 26 Dec, 17:05 to 17:25): one PUBLIC repository,
  https://github.com/paulcho98/PixelTAIR , holds the code and the small experiment files
  (history from ScaleSR 1.0.0, tag `scalesr-1.0.0`, our work on top). The user wants it
  public so that their planning session can read it, with personal information hidden.
  HOW IT IS MADE: (1) `ScaleSR/experiments/export_from_runs_folder.sh` copies an allow-list
  of small files from this folder into the working repository; commit on the local branch
  `pixeltair-c1` (full records, never pushed). (2) `publish/make_public_copy.py <working
  repository> <public folder>` writes a cleaned copy into the separate folder
  `PixelTAIR_public` (branch `public` of the same repository): names, addresses, personal
  folders and account names replaced by placeholders, review records cut down to the
  reviewer's final answer, bullets marked as private notes dropped. (3) scan the public
  folder (`publish/scan_public_copy.sh`: it must end with SCAN_CLEAN), commit there with
  the no-reply author address, push only that branch as `main`. FIRST PUSH DONE on 26 Dec
  at 17:36 (commit 9cb8a3a, export of 17:30), after Codex's audit of the cleaned copy
  passed in its second round (`publish/audit_out_r2.md`; round 1 had found a session
  folder path, a tmux name with initials and sentences about credentials on this machine).
  TO UPDATE after new results: repeat (1) to (3). Not in git: checkpoints (final averaged
  weights 0.8 GB per run: other storage, undecided), restored images, validation
  pictures, per-image score records, raw review transcripts, figures.
- CPU LOAD MATTERS: the two no-text runs went from 7.0 / 7.4 to about 7.8 to 8.5 s per step
  between 10:10 and 11:40 while one scoring job and the implementer's CPU tests ran. Do not
  stack jobs. The implementer's two rounds of CPU tests (11:00 to 12:25 and 12:50 to
  13:50) cost more; at 13:50 the runs were at 8.0 s per step and their ends at about 20:05
  (`no_text`) and 20:17 (`no_text_ocr_loss`), a little earlier if the speed recovers.

CARDS (user's rulings): 0-3 the training runs; 4-5 the user's other session "other-session"
(coordinate by message; it ran jobs there on the afternoon of 26 Dec and wrote about 13 GB
an hour into `/work/tair-agent-runs`); 6-7 this session, for scoring and
short jobs. Check `nvidia-smi` before every use; the machine is shared. Never edit
`train_tree_r20` or `train_tree_r20_sentence_ocr_loss`.
CARDS 0 AND 1 ARE IN USE SINCE 27 DEC 09:58 by that other session (see CARD 7 below): two
OSEDiff training runs of 5,000 steps (baseline on card 0, with the OCR loss on card 1,
about 36 GB each, about 8 s per step, expected end about 21:00 to 21:30 on 27 Dec). By
its message the user gave the go-ahead in its session; this session did not verify that
and has no say over cards 0-3. THEY CANNOT BE RESUMED IF STOPPED: do not stop them and do
not start anything on cards 0 and 1; if a card is needed, ask the user. Logs:
`phase1/logs/osediff_full_baseline.log` and `osediff_full_ocr_loss.log` (last line
`PHASE1_OSEDIFF_FULL_<CELL>_DONE exit=<code>`). Its handoff: `phase1/HANDOFF_PHASE1.md`;
its results: `phase1/REPORT.md`. Cards 2 and 3 are free. Scoring here beside those runs:
one job at a time, at low CPU priority (the image-quality scorer takes 17 cores).
CARD 7 IS SHARED SINCE 26 DEC 22:15 with another session of the user, "PixelTAIR Phase-1
diagnostics and OSEDiff 2x2 setup" (it asked by message; this session agreed): it runs
short inference jobs on card 7, one at a time, from about 01:00 on 27 Dec, works in the
worktree `/work/ScaleSR-p1` (branch `pixeltair-p1`) and writes only under
`pixeltair_runs/phase1/` and `pixeltair_runs/tmp/phase1/`; it reads manifests,
`trained_scores/` and run weights. THIS SESSION SCORES ON CARD 6 ONLY. It was told: one
job at a time at nice 10 with capped threads (the training run is CPU-sensitive), to
watch the disk, not to edit the scripts in use, and not to push from its worktree.
It confirmed, and expects to write 15 to 20 GB until the morning of 27 Dec (a Python
environment and models under `/work/{envs,OSEDiff}`, outputs under
`phase1/`); it stops if free space nears 40 GB. Its heavy CPU stages are a few TESTR
passes over Real-Text, one at a time.
Its TESTR / ABCNet v2 passes take the SAME spotter lock files as the harness
(`/tmp/pixeltair_eval_<spotter>_<uid>.lock`), so they take turns with the scoring here:
an evaluation of ours that prints "waiting for another testr run" in its log
(`logs/eval_*.log`) is waiting for one of its passes (2 to 5 minutes each, about a
dozen in the night). The wait has no time limit: if it lasts much longer, look at that
session's process on card 7 and ask it by message; do not stop its process yourself.

AFTER A CLEAR: NOTHING OF THE OLD SESSION KEEPS WATCHING. Its timers and waiters are gone
(the training run and the testing chain are not: they live in tmux and detached).
FIRST run `bash /work/pixeltair_runs/status.sh` (read-only: every run, the
scoring, the reports that exist, cards, disk) and tell the user where things stand. To be
woken at an event, run in the background `bash diagnosis/wait_for_events.sh chain_end`
and `bash diagnosis/wait_for_events.sh run_end` (read-only; they also fire when the disk
drops below 30 GB). Then the new session should:
1. NOTHING IS OWED on the runs or the scoring. Tell the user where things stand and ask
   what comes next (see "Open decisions for the user"); start nothing on your own.
2. Still open in the records: the image-quality rows of SA-Text levels 1 and 3 are in
   `iqa_unit/<weights>/satext_lv1|satext_lv3/` but not tabulated in this file; the
   explainer page has no table for levels 1 and 3.
3. KEEP THE RECORDS IN STEP after each of these: the explainer page (artifact slug
   private-page-id with edit_version, and the same edit in
   `figures/explainer_page/index.html`; since 20:15 on 26 Dec it says five runs finished,
   the sixth running; since 11:00 on 27 Dec all six finished, the correction on the OCR
   loss without text, and the sentence-against-bind comparison), and the public GitHub
   repository (see GITHUB above; last push 27 Dec 11:00 with all of this; the user said
   "okay" on 26 Dec to updating it as results arrive).
4. THE BASELINES' EXACT IMAGE-QUALITY NUMBERS (the user wants them): their restored images
   are not on this machine. The evaluation suite's registry
   (`/work/TAIR_eval/TESTR/adet/data/builtin.py`) names them on the lab
   machine labmachine under `projects/data/tair_result/`:
   `CVPR26_FINAL_BENCHMARK_RESULTS/realtext/dit4sr-baseline__vlm-ques2-qwenvl-7b-cfg1` (and
   `-cfg8`), `.../realtext/dreamclear`, `result_val_terediff/realtext/terediff_pred_tsmprompt`
   (also `terediff_nullprompt`, `terediff_gtprompt`), and the old system's own runs
   (`.../realtext/stage2__FINAL-vlm-qwenvl-7b-correct-10-20__cfg1` and siblings; candidates
   for the old preprint row). This session cannot reach labmachine (no ssh host; other users'
   folders, other `/home` directories and `/media` are off limits by a hook). The user was
   asked on 25 Dec 02:20 to copy them to `pixeltair_runs/baseline_outputs/realtext/<method>/`
   or to give access; no answer yet. Then score each with `scripts/iqa/unit_iqa.py`.
5. Commit and push only when the user asks (see GITHUB above: updates of the public
   repository are asked for).

DISK: 51 GB free on /mnt/nvme1n1 at 10:50 on 27 Dec (this session plans nothing more;
the resume states of steps 1,000 to 4,000 of `no_text`, `no_text_ocr_loss` and
`sentence_ocr_loss`, 46.8 GB, can be deleted by the user if space is needed). Before:
110 GB at 22:03 on 26 Dec (root disk 2.4 GB: the runs do not
write there, the Claude sessions' config folder does). The sixth run writes 23.5 GB, the
testing about 12 GB. A full disk crashes a run when it saves: check it.

MISTAKES OF THE EARLIER SESSION TO AVOID REPEATING
- A frozen copy made from the REPO must exclude the weights: `rsync -a
  --exclude=__pycache__ --exclude=weights <repo>/ <copy>/` and then
  `ln -s /work/ScaleSR/weights <copy>/weights`. In the repo `weights/` is a
  real 38 GB folder. A wrong brief made three full copies (113 GB), and the session first
  blamed other users for the disk drop. Fixed, space recovered.
- Two scoring jobs beside a training run slowed it from 8.2 to about 10 s per step (CPU).
- The user asked "are we good for the next run?" meaning the queued automatic start; the
  session planned an extra test launch nobody asked for and had to cancel it. Answer the
  question that was asked.

## CORRECTION (27 Dec 09:10): the F1 gains WITHOUT text are fewer detections, not more words read

The end-to-end F1 mixes two things: how many words are read exactly (recall) and how many
detections the spotter makes (precision). In WORDS READ EXACTLY / DETECTIONS (TESTR, no
lexicon, final averaged weights; `scores/testr/<condition>.json`, "totals"):

| tested without text | Real-Text (1,857 words) | SA-Text level 1 (2,206) | level 2 | level 3 |
|---|---|---|---|---|
| released | 826 / 1,815 | 525 / 1,634 | 462 / 1,728 | 335 / 1,751 |
| `no_text` | 853 / 1,792 | 542 / 1,700 | 481 / 1,733 | 357 / 1,759 |
| `no_text_ocr_loss` | 837 / 1,200 | 536 / 956 | 474 / 858 | 357 / 666 |
| `bind` | 851 / 1,739 | 546 / 1,615 | 484 / 1,709 | 353 / 1,626 |
| `bind_ocr_loss` | 813 / 1,183 | 513 / 963 | 447 / 807 | 327 / 624 |
| `sentence` | 848 / 1,730 | 537 / 1,622 | 481 / 1,623 | 354 / 1,523 |

| tested with its text | Real-Text | level 1 | level 2 | level 3 |
|---|---|---|---|---|
| released, bind | 959 / 1,838 | 713 / 1,659 | 662 / 1,737 | 561 / 1,769 |
| `no_text`, bind | 936 / 1,795 | 684 / 1,698 | 642 / 1,746 | 523 / 1,748 |
| `no_text_ocr_loss`, bind | 877 / 1,249 | 627 / 1,010 | 565 / 917 | 481 / 786 |
| `bind`, bind | 1,183 / 1,873 | 925 / 1,824 | 888 / 1,889 | 805 / 1,885 |
| `bind_ocr_loss`, bind | 1,343 / 1,856 | 1,255 / 1,916 | 1,281 / 1,942 | 1,214 / 1,961 |
| released, sentence | 1,059 / 1,899 | 771 / 1,749 | 739 / 1,826 | 632 / 1,876 |
| `sentence`, sentence | 1,089 / 1,848 | 849 / 1,747 | 814 / 1,827 | 719 / 1,764 |

WHAT THIS CHANGES:
- WITHOUT TEXT INPUT NO TRAINING VARIANT READS MORE WORDS: 813 to 853 of 1,857 on Real-Text
  for every weights (recall 44 to 46 %), and the same flat picture on SA-Text. The runs with
  the OCR loss make a third to half fewer detections (1,200 against 1,800 on Real-Text), so
  precision rises (46 -> 70 %) and with it the F1 (45.0 -> 54.8). The "F1 gain of the OCR
  loss without text" (+8.0, +6.2, +6.5, +6.9) and the "detection drop" are ONE effect: text
  regions the spotter no longer detects, almost all of them ones it did not read correctly
  before. Earlier wording in this file and to the user ("the OCR loss gains 6 to 8 points
  of reading even with no text input") was wrong in what it implied; the F1 numbers stand.
- The same holds for a model trained with the OCR loss and no text, tested with bind: its
  F1 is above `no_text` (56.5 against 51.3 on Real-Text) but it reads FEWER words (877
  against 936). So "the OCR loss alone adds 5.2 / 3.7 points with bind" was precision too.
- WITH THE TEXT INPUT IT WAS TRAINED WITH, THE GAINS ARE WORDS READ, at an unchanged number
  of detections: bind, Real-Text 959 -> 1,183 (`bind`) -> 1,343 (`bind_ocr_loss`), recall
  52 -> 64 -> 72 %; SA-Text level 2 662 -> 888 -> 1,281, recall 30 -> 40 -> 58 %. The
  sentence run: 1,059 -> 1,089 and 739 -> 814.
- The synergy of bind and the OCR loss is stronger in words read than in F1: on Real-Text,
  against `no_text` tested with bind (936), bind alone +247, the OCR loss alone -59, both
  +407; on SA-Text level 2 (642): +246, -77, +639.
The user's Phase-1 diagnostics session found the same from its own per-word tables
(`phase1/REPORT.md`: without text the OCR loss loses detections, exact reads unchanged, an
independent recognizer flat).

## What the first run shows (bind + OCR loss, finished; all diagnostic, one run)

VALIDATION (152 held-out crops, 311 words; words read exactly, character error rate in
brackets; low-quality input 21.5 %, ground truth 94.2 %):

| step | trained, with text | averaged, with text | trained, no text | averaged, no text |
|---|---|---|---|---|
| 0 | 37.0 (53.9) | 37.0 (53.9) | 20.6 (77.5) | 20.6 (77.5) |
| 250 | 52.1 (37.9) | 40.8 (47.4) | 18.0 (91.0) | 20.3 (77.8) |
| 500 | 53.7 (37.8) | 48.9 (40.1) | 19.0 (92.3) | 20.3 (78.0) |
| 750 | 58.8 (25.8) | 55.9 (34.9) | 20.3 (84.5) | 21.5 (80.5) |
| 1,000 | 57.9 (29.9) | 58.5 (32.4) | 19.0 (88.4) | 21.2 (84.5) |
| 1,500 | 62.7 (23.6) | 64.0 (24.0) | 20.6 (82.3) | 19.9 (87.4) |
| 2,000 | 61.7 (24.2) | 65.0 (23.3) | 21.9 (75.9) | 20.3 (83.1) |
| 3,000 | 69.1 (21.5) | 66.2 (23.1) | 20.6 (76.7) | 20.6 (77.4) |
| 4,000 | 71.1 (21.1) | 70.4 (17.9) | 20.6 (76.9) | 20.6 (73.1) |
| 5,000 (final) | 65.0 (20.3) | 70.4 (16.7) | 21.5 (76.7) | 21.9 (76.6) |

Without text the accuracy is flat; the character error rate rose in the first 2,000 steps
and is back at its start by the end.

TEST SETS, AVERAGED WEIGHTS (TESTR end-to-end F1 without lexicon; reports in
`trained_scores/bind_ocr_loss/step-<1000|5000>/eval/<set>/effects.md`; made by
`diagnosis/score_trained.sh bind_ocr_loss <step> <set> <card>`):

| | released | step 1,000 | step 5,000 (final) |
|---|---|---|---|
| Real-Text (847), no text | 45.0 | 49.3 | 53.5 |
| Real-Text, bind | 51.9 | 68.5 | 72.3 [69.8, 75.0] |
| Real-Text, bind with shuffled strings | 46.4 | 46.9 | 42.5 |
| SA-Text level 2 (1,000), no text | 23.5 | 26.9 | 29.7 |
| SA-Text level 2, bind | 33.6 | 53.3 | 61.8 [59.2, 64.3] |
| SA-Text level 2, bind with shuffled strings | 27.6 | 29.8 | 30.8 |

ABCNet v2 with bind: 49.7 -> 66.0 -> 71.3 and 31.9 -> 50.3 -> 60.1. Recognizer on the
annotated boxes with bind: 65.5 -> 82.3 -> 89.2 % and 38.2 -> 57.9 -> 69.6 %. The model
writes the shuffled-in string in 10.8 % / 7.3 % of shuffled boxes at step 1,000 and 23.4 % /
16.9 % at the end (0.4 / 0.5 % with the released weights).
TWO CAVEATS THAT GREW WITH TRAINING: (1) WITHOUT TEXT, detection F1 fell (TESTR): Real-Text
75.4 -> 75.3 -> 67.6, SA-Text 66.6 -> 61.5 -> 47.6, although the end-to-end F1 without
text still rose (through precision only: see CORRECTION): the model leans on the text input (matters for stage 2). (2) With bind,
the image outside the text boxes differs more from the no-text output: 50.4 -> 46.9 ->
43.9 dB on Real-Text, 46.5 -> 43.1 -> 38.3 dB on SA-Text.

AGAINST UniT (arXiv 2512.08922; same benchmarks and spotter; TESTR end-to-end F1 without
lexicon): Real-Text input 47.1, clean images 74.5, UniT with its own text 53.8, UniT's
ground-truth-text upper bound 59.7; ScaleSR with ground-truth text: released 56.4 (sentence)
and 51.9 (bind), step 1,000 68.5, final 72.3 (bind). SA-Text level 2: input 20.5, clean 75.9,
UniT 30.1, no UniT upper bound; ScaleSR 36.7 / 33.6 released, 53.3 at step 1,000, 61.8 final. NOT LIKE FOR LIKE:
bind gives boxes as well as words; one checkpoint; a system comparison needs stage 2.

IMAGE QUALITY WITH THE UniT DEFINITIONS (rows "ScaleSR step ..." are the first run, bind + OCR loss; `iqa_unit/<weights>/<set>/<condition>.csv`; PSNR,
SSIM, LPIPS, DISTS, NIQE, MANIQA, MUSIQ, CLIPIQA):

| Real-Text (847) | PSNR | SSIM | LPIPS | DISTS | NIQE | MANIQA | MUSIQ | CLIPIQA |
|---|---|---|---|---|---|---|---|---|
| TeReDiff (printed) | 23.00 | 0.7764 | 0.2848 | 0.2386 | 7.639 | 0.5019 | 62.02 | 0.6441 |
| DreamClear (printed) | 24.34 | 0.7749 | 0.2936 | 0.2328 | 6.848 | 0.3929 | 49.09 | 0.5066 |
| DiT4SR (printed) | 22.75 | 0.7352 | 0.3079 | 0.2342 | 7.752 | 0.4651 | 62.83 | 0.6370 |
| old UniT row (printed, preprint) | 21.84 | 0.5648 | 0.4657 | 0.2841 | 8.463 | 0.5373 | 63.62 | 0.6976 |
| group's current system (REPRODUCED) | 24.09 | 0.7892 | 0.2718 | 0.2210 | 7.447 | 0.4191 | 58.33 | 0.5706 |
| ScaleSR released, no text | 25.00 | 0.7929 | 0.2847 | 0.2416 | 6.851 | 0.5260 | 66.82 | 0.6819 |
| ScaleSR released, sentence | 25.05 | 0.7960 | 0.2791 | 0.2391 | 6.843 | 0.5245 | 66.71 | 0.6779 |
| ScaleSR released, bind | 25.01 | 0.7934 | 0.2840 | 0.2412 | 6.853 | 0.5268 | 66.85 | 0.6822 |
| ScaleSR step 1,000, no text | 25.42 | 0.8120 | 0.2559 | 0.2180 | 6.552 | 0.4868 | 64.34 | 0.6086 |
| ScaleSR step 1,000, bind | 25.43 | 0.8127 | 0.2540 | 0.2169 | 6.582 | 0.4889 | 64.43 | 0.6133 |
| ScaleSR step 5,000 (final), no text | 25.40 | 0.7988 | 0.2791 | 0.2222 | 6.732 | 0.4704 | 62.11 | 0.6282 |
| ScaleSR step 5,000 (final), bind | 25.35 | 0.7997 | 0.2729 | 0.2180 | 6.708 | 0.4744 | 62.42 | 0.6343 |
| sentence run step 5,000 (final), no text | 25.46 | 0.8044 | 0.2625 | 0.2107 | 6.605 | 0.4584 | 61.66 | 0.6089 |
| sentence run step 5,000 (final), sentence | 25.51 | 0.8069 | 0.2572 | 0.2070 | 6.558 | 0.4553 | 61.29 | 0.6046 |
| bind run step 5,000 (final), no text | 25.27 | 0.7934 | 0.2798 | 0.2209 | 6.800 | 0.4696 | 62.00 | 0.6280 |
| bind run step 5,000 (final), bind | 25.30 | 0.7944 | 0.2777 | 0.2193 | 6.790 | 0.4710 | 62.07 | 0.6297 |
| no_text run step 5,000 (final), no text | 25.36 | 0.8021 | 0.2733 | 0.2200 | 6.977 | 0.4688 | 62.03 | 0.6225 |
| no_text run step 5,000 (final), bind | 25.37 | 0.8026 | 0.2728 | 0.2197 | 6.984 | 0.4693 | 62.08 | 0.6259 |
| no_text_ocr_loss run step 5,000 (final), no text | 25.61 | 0.8114 | 0.2587 | 0.2104 | 6.565 | 0.4540 | 60.90 | 0.5998 |
| no_text_ocr_loss run step 5,000 (final), bind | 25.61 | 0.8119 | 0.2576 | 0.2101 | 6.555 | 0.4554 | 61.02 | 0.6009 |

| SA-Text level 2 (1,000) | PSNR | SSIM | LPIPS | DISTS | NIQE | MANIQA | MUSIQ | CLIPIQA |
|---|---|---|---|---|---|---|---|---|
| group's current system (REPRODUCED) | 20.77 | 0.5913 | 0.2492 | 0.1609 | 4.745 | 0.4862 | 69.89 | 0.6493 |
| ScaleSR released, no text | 21.35 | 0.5964 | 0.2490 | 0.1737 | 4.234 | 0.5416 | 74.40 | 0.7094 |
| ScaleSR released, sentence | 21.38 | 0.5974 | 0.2478 | 0.1724 | 4.251 | 0.5423 | 74.42 | 0.7040 |
| ScaleSR released, bind | 21.36 | 0.5968 | 0.2485 | 0.1732 | 4.239 | 0.5426 | 74.42 | 0.7072 |
| ScaleSR step 1,000, no text | 21.69 | 0.6078 | 0.2420 | 0.1587 | 4.286 | 0.4964 | 72.60 | 0.6215 |
| ScaleSR step 1,000, bind | 21.71 | 0.6085 | 0.2408 | 0.1578 | 4.290 | 0.4993 | 72.72 | 0.6251 |
| ScaleSR step 5,000 (final), no text | 21.73 | 0.6045 | 0.2453 | 0.1579 | 4.350 | 0.4979 | 71.61 | 0.6439 |
| ScaleSR step 5,000 (final), bind | 21.70 | 0.6057 | 0.2391 | 0.1547 | 4.350 | 0.4991 | 71.87 | 0.6469 |
| sentence run step 5,000 (final), no text | 21.71 | 0.6109 | 0.2317 | 0.1527 | 4.256 | 0.4938 | 71.85 | 0.6319 |
| sentence run step 5,000 (final), sentence | 21.74 | 0.6116 | 0.2308 | 0.1517 | 4.263 | 0.4954 | 71.91 | 0.6314 |
| bind run step 5,000 (final), no text | 21.70 | 0.6091 | 0.2334 | 0.1524 | 4.277 | 0.4957 | 72.02 | 0.6373 |
| bind run step 5,000 (final), bind | 21.72 | 0.6098 | 0.2322 | 0.1517 | 4.276 | 0.4977 | 72.09 | 0.6371 |
| no_text run step 5,000 (final), no text | 21.70 | 0.6096 | 0.2319 | 0.1523 | 4.313 | 0.4985 | 72.02 | 0.6424 |
| no_text run step 5,000 (final), bind | 21.72 | 0.6100 | 0.2314 | 0.1520 | 4.309 | 0.4991 | 72.04 | 0.6425 |
| no_text_ocr_loss run step 5,000 (final), no text | 21.77 | 0.6102 | 0.2448 | 0.1566 | 4.278 | 0.4916 | 71.27 | 0.6162 |
| no_text_ocr_loss run step 5,000 (final), bind | 21.77 | 0.6107 | 0.2434 | 0.1559 | 4.276 | 0.4932 | 71.42 | 0.6186 |

"REPRODUCED" = our scorer re-scored the group's own saved outputs
(`DiT4SR/result_val/agentic_v2/headline_qwen3/<set>/hl3__agentctx`) and matched every
per-image record. "printed" = values from the paper tables; their images are not here, so
they are NOT verified (see TO DO 2). The old preprint row is from the older system; every
saved Real-Text run on this machine lands at the current level, none at the old one.

## What the sentence run shows (finished; all diagnostic, one run)

TEST SETS, AVERAGED WEIGHTS, FINAL STEP (reports in
`trained_scores/sentence/step-5000/eval/<set>/effects.md`; made by
`CELLS="C0 C1" diagnosis/score_trained.sh sentence 5000 <set> 6`):

| TESTR end-to-end F1 without lexicon | released | sentence run, step 5,000 |
|---|---|---|
| Real-Text (847), no text | 45.0 | 47.3 [43.8, 50.9] |
| Real-Text, sentence | 56.4 | 58.8 [55.4, 62.2] |
| SA-Text level 2 (1,000), no text | 23.5 | 25.1 [22.7, 27.7] |
| SA-Text level 2, sentence | 36.7 | 40.4 [37.6, 43.2] |

Sentence minus no text, same weights: +11.5 [9.2, 13.9] and +15.2 [13.3, 17.2] (released
+11.4 and +13.2). ABCNet v2 with the sentence: 54.3 -> 57.7 and 35.0 -> 39.5. Recognizer on
the annotated boxes with the sentence: 71.0 -> 73.8 % and 41.6 -> 46.9 %. WITHOUT TEXT THE
DETECTION F1 DID NOT FALL (TESTR): Real-Text 75.4 -> 77.4, SA-Text 66.6 -> 68.5 (the first
run fell to 67.6 and 47.6). Image outside the text boxes, sentence output against no-text
output: 40.1 -> 39.5 dB and 38.0 -> 37.3 dB (about unchanged; the sentence is visible
everywhere, so this was already lower than for bind before training).
READING: training with the sentence and no OCR loss gained +2.4 / +3.7 points with text,
against +20.4 / +28.2 for bind with the OCR loss. The two runs differ in both the text
input and the OCR loss; the bind run without the OCR loss separates them. Early sign on the
validation crops (monitoring only): the bind run without the OCR loss reads 47.3 % at step
1,750 (averaged weights), like the sentence run (46.0 %) and far below the first run at
that point (64 to 65 %), which points at the OCR loss as the main source of the first run's
gain. Wait for its final test-set scores before saying so.

## What the bind run shows (bind, no OCR loss; finished; all diagnostic, one run)

TESTR end-to-end F1 without lexicon, averaged weights, step 5,000 (reports in
`trained_scores/bind/step-5000/eval/<set>/effects.md`):

| | released | sentence run | bind run | first run (bind + OCR loss) |
|---|---|---|---|---|
| Real-Text, no text | 45.0 | 47.3 | 47.3 | 53.5 |
| Real-Text, with its text input | 56.4 sentence / 51.9 bind | 58.8 | 63.4 [60.2, 66.7] | 72.3 |
| Real-Text, bind shuffled | 46.4 | - | 46.9 | 42.5 |
| SA-Text level 2, no text | 23.5 | 25.1 | 24.7 | 29.7 |
| SA-Text level 2, with its text input | 36.7 sentence / 33.6 bind | 40.4 | 43.4 [40.6, 46.1] | 61.8 |
| SA-Text level 2, bind shuffled | 27.6 | - | 27.3 | 30.8 |

PAIRED DIFFERENCES over images (quick calculation outside the reviewed harness,
`diagnosis/paired_differences_{sentence,bind}_run.py`; reproduces every reported score):
bind run minus released, with bind: +11.5 [9.1, 13.9] and +9.8 [8.0, 11.6]. WHAT THE OCR
LOSS ADDS TO BIND (first run minus bind run, with bind): +8.9 [6.8, 11.1] on Real-Text,
+18.4 [16.3, 20.5] on SA-Text level 2; without text +6.2 and +4.9. Bind run minus sentence
run, each with its text: +4.6 [2.7, 6.7] and +3.0 [1.5, 4.6]; without text 0.0 and -0.4.
Sentence run minus released: +2.4 [0.6, 4.3] and +3.7 [2.3, 5.1] with the sentence.
OTHER: ABCNet v2 with bind 62.2 and 42.0; recognizer on the annotated boxes 79.5 % and
50.3 %. Detection F1 WITHOUT TEXT DID NOT FALL: 76.7 and 66.9 (released 75.4 and 66.6; the
first run 67.6 and 47.6), so that cost comes with the OCR loss. Image outside the text
boxes, bind against no-text output: 46.1 and 42.7 dB (released 50.4 and 46.5, first run 43.9
and 38.3). Writes the shuffled-in string in 5.3 % / 3.5 % of shuffled boxes (first run 23.4 /
16.9 %, released 0.4 / 0.5 %).
READING: bind alone gains about 10 to 11 points from training, the sentence 2 to 4; the
OCR loss adds 9 (Real-Text) to 18 (SA-Text, the training domain) on top of bind. The
validation crops had bind and sentence close (51.4 against 48.2 %); the test sets separate
them. The session told the user on 26 Dec 01:30 and 09:00 "bind alone ends close to the
sentence run" from validation; corrected at 11:10 and 11:45.

## What the two no-text runs show (finished; all diagnostic, one run each)

TESTR end-to-end F1 without lexicon, final averaged weights, TRAINED WEIGHTS x TEST
CONDITION (Real-Text / SA-Text level 2; reports in
`trained_scores/<run>/step-5000/eval/<set>/effects.md`; the no-text runs were tested with
no text and with bind, because the harness needs a second condition):

| trained | tested without text | tested with bind | detection F1 without text |
|---|---|---|---|
| released weights | 45.0 / 23.5 | 51.9 / 33.6 | 75.4 / 66.6 |
| `no_text` | 46.8 / 24.4 | 51.3 / 32.5 | 77.0 / 68.7 |
| `no_text_ocr_loss` | 54.8 / 30.9 | 56.5 / 36.2 | 67.8 / 48.7 |
| `bind` | 47.3 / 24.7 | 63.4 / 43.4 | 76.7 / 66.9 |
| `bind_ocr_loss` | 53.5 / 29.7 | 72.3 / 61.8 | 67.6 / 47.6 |

PAIRED DIFFERENCES over images, 95 % intervals (`diagnosis/paired_differences_no_text_runs.py`):
- training alone (no text, no OCR loss), against released, without text: +1.8 [0.5, 3.0]
  and +0.9 [-0.1, 1.9];
- THE OCR LOSS WITHOUT ANY TEXT INPUT (`no_text_ocr_loss` minus `no_text`, without text):
  +8.0 [6.3, 9.7] and +6.5 [5.1, 7.9] IN F1, WHICH IS PRECISION ONLY: the words read stay
  the same and the detections fall by a third to a half (see CORRECTION above). The same
  F1 effect is the whole no-text gain of the first run: `bind_ocr_loss` minus `no_text_ocr_loss`, both without text, is -1.3 [-2.6, 0.0]
  and -1.3 [-2.6, -0.1];
- THE DETECTION DROP COMES WITH THE OCR LOSS, with or without text input: detection F1
  without text, `no_text_ocr_loss` against released, -7.6 [-10.7, -4.5] and -17.9 [-20.5,
  -15.2] (the first run: -7.9 and -19.0); `no_text` +1.6 and +2.1;
- training WITH bind, tested with bind: `bind` minus `no_text` +12.2 [9.6, 14.7] and +10.9
  [9.1, 12.7]; with the OCR loss, `bind_ocr_loss` minus `no_text_ocr_loss` +15.9 [13.1,
  18.6] and +25.6 [22.9, 28.3]. So the OCR loss and bind together give more than their
  sum, strongly on SA-Text level 2 (tested with bind, against `no_text`: bind alone +10.9,
  OCR loss alone +3.7, both +29.3) and mildly on Real-Text (+12.2, +5.2, +21.0);
- a model trained without text still responds to bind at test time, a little less than
  the released one: bind minus no text +4.5 [3.4, 5.7] and +8.1 [6.8, 9.4] for `no_text`,
  +1.7 [0.6, 2.9] and +5.2 [4.1, 6.4] for `no_text_ocr_loss`, +6.9 and +10.1 released.
OTHER: recognizer on the annotated boxes, no text / bind: `no_text` 60.3 / 65.3 % and 28.3 /
37.3 %; `no_text_ocr_loss` 64.0 / 66.9 % and 31.8 / 37.3 %. Image outside the text boxes,
bind against no-text output: 51.3 and 47.3 dB (`no_text`), 53.3 and 48.8 dB
(`no_text_ocr_loss`).
READING SO FAR (one seed per run; see CORRECTION above for words read): bind alone gains
about 10 to 12 points from training, the sentence 2 to 4; without text input the OCR loss
does not make more words readable, it removes detections (F1 up 6 to 8 points through
precision, detection F1 down); with bind it adds real reads and multiplies with bind. Open: does it
lift the sentence form as well (the sixth run; its validation at step 750 is 51.1 %
against 44.1 % for the sentence run at that step).

## What SA-Text levels 1 and 3 show (scored 26 Dec 22:04 to 27 Dec 06:09; all diagnostic, one run each)

TESTR end-to-end F1 without lexicon, final averaged weights (`python3 -I
diagnosis/summary_all_sets.py` prints this table and the paired differences for all four
test sets; reports in `eval/satext_lv1|satext_lv3/effects.md` for the released weights and
`trained_scores/<run>/step-5000/eval/satext_lv1|satext_lv3/effects.md`):

| trained, tested as | Real-Text | SA-Text level 1 | level 2 | level 3 |
|---|---|---|---|---|
| released, no text | 45.0 | 27.3 | 23.5 | 16.9 |
| released, sentence | 56.4 | 39.0 | 36.7 | 31.0 |
| released, bind | 51.9 | 36.9 | 33.6 | 28.2 |
| `no_text`, no text | 46.8 | 27.8 | 24.4 | 18.0 |
| `no_text_ocr_loss`, no text | 54.8 | 33.9 | 30.9 | 24.9 |
| `sentence`, sentence | 58.8 | 43.0 | 40.4 | 36.2 |
| `bind`, bind | 63.4 | 45.9 | 43.4 | 39.4 |
| `bind_ocr_loss`, bind | 72.3 | 60.9 | 61.8 | 58.3 |
| `bind_ocr_loss`, no text | 53.5 | 32.4 | 29.7 | 23.1 |
| detection F1 without text: released | 75.4 | 68.7 | 66.6 | 57.7 |
| detection F1 without text: `no_text_ocr_loss` | 67.8 | 53.6 | 48.7 | 38.2 |
| detection F1 without text: `bind_ocr_loss` | 67.6 | 53.5 | 47.6 | 36.9 |

THE RANKING OF LEVEL 2 HOLDS AT EVERY LEVEL. Paired differences (Real-Text, level 1, 2, 3):
training with bind +11.5, +9.0, +9.8, +11.1; the OCR loss on top of bind +8.9, +15.0,
+18.4, +18.9 (it grows with the degradation); the sentence run against released +2.4,
+4.0, +3.7, +5.3; bind against sentence, each with its text, +4.6, +3.0, +3.0, +3.1; the
OCR loss without text +8.0, +6.2, +6.5, +6.9 (F1 through precision only: see CORRECTION); training alone +1.8, +0.4, +0.9, +1.1;
detection without text under the OCR loss -7.6, -15.1, -17.9, -19.5 (`no_text_ocr_loss`)
and -7.9, -15.2, -19.0, -20.8 (`bind_ocr_loss`). With bind and the OCR loss the reading
score barely falls with the degradation (60.9, 61.8, 58.3): the model writes what it is
given. Image quality per level: `iqa_unit/<weights>/satext_lv1|satext_lv3/`, not tabulated
here yet. REPORTED to the user on 27 Dec 08:30.

## What the sentence run WITH the OCR loss shows (the comparison the user asked for; one run)

TESTR end-to-end F1 without lexicon, final averaged weights (reports in
`trained_scores/sentence_ocr_loss/step-5000/eval/<set>/effects.md`; scored 27 Dec from
08:43 to 10:50; all four sets reported to the user by 11:00):

| with its own text input | Real-Text | SA-Text level 1 | level 2 | level 3 |
|---|---|---|---|---|
| released, sentence | 56.4 | 39.0 | 36.7 | 31.0 |
| `sentence` | 58.8 | 43.0 | 40.4 | 36.2 |
| `sentence_ocr_loss` | 64.9 | 53.9 | 51.7 | 45.4 |
| `bind` | 63.4 | 45.9 | 43.4 | 39.4 |
| `bind_ocr_loss` | 72.3 | 60.9 | 61.8 | 58.3 |

PAIRED DIFFERENCES (Real-Text, level 1, level 2; level 3 in the last bullet), 95 % intervals:
- the OCR loss on the sentence (`sentence_ocr_loss` minus `sentence`, with the sentence):
  +6.2 [3.3, 9.1], +11.0 [9.1, 13.0], +11.4 [9.3, 13.3]. On bind it was +8.9, +15.0, +18.4.
- BIND + OCR LOSS STAYS AHEAD OF SENTENCE + OCR LOSS: +7.4 [5.0, 10.0], +6.9 [5.1, 8.8],
  +10.0 [8.0, 12.1]. Without the OCR loss bind was ahead by +4.6, +3.0, +3.0: the loss
  widens the gap.
- WORDS READ EXACTLY / DETECTIONS, with the sentence: Real-Text released 1,059 / 1,899,
  `sentence` 1,089 / 1,848, `sentence_ocr_loss` 1,231 / 1,934 (`bind_ocr_loss` with bind
  1,343 / 1,856); SA-Text level 2: 739 / 1,826, 814 / 1,827, 1,103 / 2,059 (1,281 / 1,942).
  So the gain is words read, as for bind.
- without text it behaves like every run with the OCR loss: F1 54.2, 34.6, 30.3 through
  fewer detections (829 reads of 1,203 detections on Real-Text), detection F1 68.8, 54.3,
  49.1 (-6.7, -14.4, -17.5 against released); against `no_text_ocr_loss` -0.6, +0.7, -0.7.
OTHER (Real-Text / level 2, with the sentence): ABCNet v2 64.4 / 51.1; recognizer on the
annotated boxes 81.6 % / 61.3 % (`bind_ocr_loss` 89.2 / 69.6); image outside the text
boxes against the no-text output 39.0 / 34.9 dB (`sentence` 39.5 / 37.3). Image quality,
PSNR SSIM LPIPS DISTS NIQE MANIQA MUSIQ CLIPIQA: Real-Text no text 25.39 0.7989 0.2808
0.2238 6.824 0.4743 62.38 0.6194, sentence 25.41 0.8020 0.2703 0.2184 6.725 0.4699 62.21
0.6194; level 2 no text 21.70 0.6050 0.2474 0.1582 4.429 0.5118 72.00 0.6410, sentence
21.70 0.6070 0.2406 0.1553 4.411 0.5111 72.22 0.6422.
- LEVEL 3: the OCR loss on the sentence +9.2 [7.3, 11.0]; bind + OCR loss ahead of sentence
  + OCR loss by +12.9 [10.8, 15.1]; without text F1 24.1, detection F1 38.9 (-18.8 against
  released). Words read / detections with the sentence: level 1 `sentence` 849 / 1,747,
  `sentence_ocr_loss` 1,128 / 1,976 (`bind_ocr_loss` with bind 1,255 / 1,916); level 3:
  719 / 1,764, 993 / 2,171 (1,214 / 1,961). Image quality on levels 1 and 3:
  `iqa_unit/sentence_ocr_loss_step_5000/`.
READING: the OCR loss lifts the sentence form by 6 to 11 points of real reads, but bind
with the OCR loss stays 7 to 13 points ahead on all four sets, and its lead grows with the
degradation (7.4, 6.9, 10.0, 12.9). One seed each; the
intervals exclude zero, the run-to-run spread is unknown.

## The evaluation scripts (full paths)

| what | script | notes |
|---|---|---|
| restore test images with given weights | `/work/ScaleSR/scripts/oracle_text.py` | reviewed; run from `frozen_r20` |
| text scores (TESTR, ABCNet v2, recognizer, background) | `/work/ScaleSR/scripts/eval/run_eval.py` | reviewed; calls `/work/TAIR_eval/{TESTR,ABCNetv2}`; `--weights-sha256` for trained weights |
| both of the above for a checkpoint | `pixeltair_runs/diagnosis/score_trained.sh <run> <step> <set> <card>` | conditions no text, bind, bind shuffled |
| image quality, UniT definitions | `/work/ScaleSR/scripts/iqa/unit_iqa.py` | reviewed (`frozen_r21c`); python `/envs/conda/dit4sr_env/bin/python`; CUDA card, TF32 on |
| the same for our folders | `pixeltair_runs/diagnosis/score_iqa_unit.sh <set> <card>` | add a line per new checkpoint folder |
| check against UniT's records | `ScaleSR/tests/pixeltair_iqa/compare_with_unit_records.py` | |
| UniT's own metric code (the reference) | `/work/DiT4SR/test/test.py`, column "Full" | env `dit4sr_env`, pyiqa 0.1.14.1 `psnr ssimc lpips dists niqe musiq maniqa clipiqa`, TF32 on; no FID |
| words in the eight validation pictures | `pixeltair_runs/figures/validation_pictures/words.md` | also W&B run `validation_picture_texts` (https://wandb.ai/wandb-entity/PixelTAIR/runs/wjcs8xjm) |

Spec of the image-quality scorer: `ScaleSR/reports/pixeltair/spec_iqa_unit_definitions.md`.
No more downloads: `/mnt/dataset1` is on the root disk (4.6 GB free).

## Reviews (Codex, other model family than the authors)

- Training code with W&B, validation, two processes: PASSED at round 3 on `frozen_r20`
  (`reports/pixeltair/gate2t_wandb_out_r3.md`; r1 and r2 failed). Full suite 140 of 140,
  mutation sweep 390 of 390. Known limits kept: G2T-REP-R3-01 (a run file that fails to
  read once and then reads as another destination lets the uploader start), G2T-REP-R3-02
  (a full disk for `upload.log` can stop the uploader's own timer; the trainer's 180 s
  limit holds).
- Image-quality scorer: plan check found two factual errors in the spec (fixed); code
  review PASSED at round 2 on `frozen_r21c` (`gate2_iqa_out_r2.md`; r1 failed on the
  acceptance checker only). Known limit kept: a malformed PNG with two headers passes the
  format check.
- What the reporting does: the training process never loads wandb; it writes
  `metrics.jsonl` and pictures; `scalesr/upload.py`, a separate process without GPU, sends
  them to W&B with the user's key; `train_here.sh <run> upload` sends what is missing. A
  fresh start refuses a folder with old outputs; a run stopped before step 1,000 cannot be
  resumed (move or delete `train/<run>/` and start again).

## Rules the user set (keep them)

- NO CODED LABELS with the user: never write a0l0, a1l0, asl0, C0..C4u and the like in
  messages, run names, tmux windows, folders or tables. Use the descriptive names in the
  "Names" section. (Config files and oracle folders keep their coded names on disk; map them
  silently.)
- Commit and push only when the user asks. On 26 Dec the user asked for the public GitHub
  repository (see GITHUB above): commits for it, and pushes of the cleaned public branch
  only, are what the user asked for; nothing else is pushed anywhere.
- The user launches training themselves, in tmux. They pointed the session at `session_run`
  (24 Dec 19:10) and asked it to queue the sentence run there (25 Dec 01:35). Type into
  that tmux only for what the user asked.
- W&B: entity `wandb-entity`, project `PixelTAIR`. The user's key is in a key file (never
  print it; it is the account `paulcho98`, a member of `wandb-entity`; a write test worked). A
  launch must export the user's key from that file (the launcher does).
- The Python environment `/envs/scalesr` is a collaborator's uv
  venv (no pip). On the user's instruction wandb 0.25.0 was added with
  `uv pip install --python <env python>` (12 packages added, none changed;
  `logs/scalesr_env_{before,after}_wandb.txt`). Install nothing else there.
- Review and delegation follow the user's orchestration profile: the main session plans and
  arbitrates, an Opus subagent implements, Codex (gpt-6.3-astra, xhigh) reviews before
  anything new is executed for real.
- Recursive deletes are blocked for the session (a hook says so). Standing convention: MOVE
  the thing into a fresh `mktemp -d` folder under `pixeltair_runs/tmp/` (reversible), then
  tell the user the folder to delete.
- Folders of other users, other `/home` directories and `/media` are off limits (hook).

## Names (descriptive name <-> what is on disk)

Training runs (launcher `train_here.sh`, output folders `train/<name>/`, tmux windows):

| name | text given to the model | OCR loss | config file |
|---|---|---|---|
| `no_text` | none | off | `configs/pixeltair/a0l0.yaml` |
| `no_text_ocr_loss` | none | on | `a0l1.yaml` |
| `bind` | each word with its box, seen only inside the box | off | `a1l0.yaml` |
| `bind_ocr_loss` | the same | on | `a1l1.yaml` |
| `sentence` | all words in one sentence in the prompt | off | `asl0.yaml` |
| `sentence_ocr_loss` | the same | on | `asl1.yaml` (code copy `train_tree_r20_sentence_ocr_loss`) |

Oracle conditions (released weights, no training; folders `oracle/<set>/<code>/`):
no text = C0; sentence = C1; per word, visible everywhere = C2; per word, visible in text
areas only ("focus") = C3; bind = C4; bind with strings shuffled (control) = C5; visible
everywhere + location tag = C6; bind + location tag = C7; bind attached at the user part of
the prompt = C4u.

## Goal

Adapt ScaleSR (one-step pixel-space super-resolution on SenseNova-U1.5) to text-aware image
restoration, following TeReDiff's stages. Stage 1 (now): give the model the ground-truth
text, two additions that can be switched on separately: text attention (words as extra
prompt tokens, optionally bound to their boxes) and an OCR loss (frozen PARSeq). Stage 2
(not designed): the understanding side of the model reads and locates the text in the
degraded image itself. Explainer page for the group (private artifact, reviewed by agy):
private-page-link ; source copy in
`figures/explainer_page/index.html` (keep it in step with any edit).

## Where things are

| what | where |
|---|---|
| code, branch `pixeltair-c1`, uncommitted | `/work/ScaleSR` |
| spec, every Codex prompt and output | `ScaleSR/reports/pixeltair/` |
| runbook | `ScaleSR/docs/PIXELTAIR.md` |
| runs, logs, figures, frozen copies | `/work/pixeltair_runs/` (this folder) |
| production code of record (oracle, evaluation, timing all ran from it) | `frozen_r10` |
| latest tree that passed review (tests and docs changed since r10, production identical) | `frozen_r17` |
| the code the runs train from: W&B through a separate uploader, validation, several processes (Codex passed, round 3) | `frozen_r20` |
| current tree = the repo: the same plus the image-quality scorer in `scripts/iqa/` and `tests/pixeltair_iqa/` (Codex passed) | `frozen_r21c` |
| training copy to launch from (never edit) | `train_tree_r20` |
| older training copy from the first launch plan (superseded, unused) | `train_tree_r16c` |
| launcher for the user (updated and test-launched; `PRINT_ONLY=1` shows the command) | `train_here.sh` |
| oracle outputs and evaluation reports | `oracle/{realtext,satext_lv2}/`, `eval/{realtext,satext_lv2}/effects.md` |
| wording test (diagnostic) | `diag_framed/`, `diag_framed_runs/` |
| figures sent to the user | `figures/` (`oracle_context_*`, `full/`, `token_areas/`, `oracle_examples_*`) |
| measurement scripts | `diagnosis/` |
| SA-Text train | `/mnt/sdb/text_restoration/tair_published/sa_text` |
| weights (base 33 GB, released ScaleSR LoRA, PARSeq, ConvNeXtV2-H, DINOv3) | `ScaleSR/weights/` |
| evaluation repos (read-only) | `/work/TAIR_eval/{TESTR,ABCNetv2}` |
| the user's other reviewer (Antigravity / Gemini, "agy") | CLI `agy`; notes in `~/.gemini/antigravity-cli/brain/<id>/` |

## Training plan (decided with the user)

- Five runs (table above), each 5,000 optimizer steps from the released ScaleSR weights on
  SA-Text (118,343 images), 16 images per step, seed 123, checkpoint every 1,000 steps
  (a checkpoint is 4.7 GB and nothing is pruned). No framed wording: the bind runs keep the
  plain quoted word. The sentence run keeps our own sentence, not TeReDiff's template.
- Run HERE (8 cards, RTX 5880 Ada 48 GB), not on the H100 node, one after another or partly
  side by side. The user wants each run to finish faster: TWO processes per run "for now":
  2 processes x 1 image x accumulation 8. Text runs take four cards (two generator cards,
  two cards with one copy of the understanding weights each); no-text runs take two cards.
- Measured with the real trainer (`diagnosis/time_real_training*.sh`,
  `logs/realtiming_*.steps`): one process does 0.97-1.11 images per second for all five
  runs (20-23 h per run); no-text scaling 1.98x on two cards (10.3 h) and 3.69x on four
  (5.5 h). Measured on two processes with the new code: bind + OCR loss 8.7 s per step
  (about 13 h with validation), sentence 7.7 s (about 12 h), no text 7.3 s (about 10.5 h);
  bind without the OCR loss was not timed.
  Memory at one image: 40-42.6 GB without text; 37 GB + 17.5 GB (understanding weights)
  with text, which is why a text process needs a second card on these 48 GB cards.
- Suggested order on eight cards (not confirmed by the user): first bind (4 cards) with
  no_text and no_text_ocr_loss (2 cards each); then sentence and bind_ocr_loss (4 cards
  each). About 12 h per half.
- W&B with validation inside the trainer (the user's choice over a side process).
  Validation as briefed: before training, every 250 steps and at the end, on the 152 SA-Text
  crops that training already excludes as siblings of test images; averaged and raw weights;
  recognizer word accuracy and character error rate, PSNR, loss terms, a few pictures; for
  text runs with and without the text. Per step: every loss term averaged over the step.
- Check the step-1,000 checkpoints early: in short tests the raw trained weights reacted
  less to text than the averaged ones (0.010-0.022 against 0.019-0.023).

## The launch commands (for reference)

In `/work/pixeltair_runs`, each in its own tmux window or pane:

```bash
bash train_here.sh bind 4,5,6,7              # text run: train, train, understanding, understanding
bash train_here.sh bind 4,5,6                # or three cards: both understanding copies on the third
bash train_here.sh no_text 6,7               # no-text run: two cards
bash train_here.sh no_text_ocr_loss 6,7
bash train_here.sh <run> <cards> --resume    # continue a stopped run (needs a checkpoint)
bash train_here.sh <run> upload              # send to W&B what it is missing
bash queue_next_run.sh <running run> <next run> <cards> <tmux pane>   # start the next when one ends
python3 watch_run.py <run>                   # readable progress view
```

Outputs in `train/<run>/` (`train.log`, `metrics.jsonl`, `validation/`, `weights/` every
1,000 steps, `state/` to resume, `upload.log`), `train/<run>.out`, `train/<run>.tree`.
The validation crops are a health dashboard only; the checkpoint that is reported should be
fixed in advance (open decision for the user), not picked by test scores.

## Results so far (ground-truth text, released weights, no training)

TESTR end-to-end F1 without lexicon, %:

| | no text | sentence | per word, everywhere | focus | bind | bind, shuffled | everywhere + tag | bind + tag | bind at user part |
|---|---|---|---|---|---|---|---|---|---|
| Real-Text (847 images) | 45.0 | 56.4 | 51.0 | 50.5 | 51.9 | 46.4 | 50.7 | 51.7 | 50.6 |
| SA-Text test Lv2 (1,000) | 23.5 | 36.7 | 31.2 | 31.4 | 33.6 | 27.6 | 31.2 | 33.7 | 32.4 |

- Text helps a lot (+11.4 / +13.2 as a sentence, +6.0 / +7.7 per word), in reading, not in
  detection, mostly at text heights of 16-48 px. Focus changes nothing but keeps the
  background. Bind adds +1.4 / +2.2 over focus and +0.9 / +2.4 over "everywhere". The
  location tag does nothing. Shuffled strings lose 7.8 / 9.9 points of correct reads on the
  shuffled boxes and are almost never written (0.4-0.5 %).
- Wording test: bind with each word as ' The image features the text "{text}".' gives
  +1.2 [0.2, 2.2] and +1.8 [0.9, 2.7] over plain bind (53.1 and 35.3). Not adopted.
- Per box: 511 of 1,857 and 1,194 of 2,165 boxes are unreadable in every condition (452 of
  the 1,194 are under 16 px). Under bind a box reaches a median of 6 of the 256 cells with 4
  tokens; a third (Real-Text) to over half (SA-Text) of boxes share a cell with a neighbour.
- Checks on the outputs: no image in any text condition equals its no-text output; the
  shuffled condition equals bind bit for bit on every unshuffled image.
- Cost at inference: one image 77 ms without text, 171 ms sentence, 165 ms bind; eight
  images 342 / 1,255 / 483 ms (per-word text is encoded for all images in one pass).
- Noise floor: the no-text score here (44.99) against the collaborator's images (45.23):
  the images differ at rounding level, so a few tenths of a point mean nothing.
- Papers: ScaleSR's whole training was 5,000 steps x 16 views on two A100s. TeReDiff trains
  three stages of 100,000 iterations at batch 128 on four H100s; our runs are its stage 1.

## State of the review (Codex)

- Spec gate: passed. Evaluation harness: passed, frozen.
- Training part: passed in every round; the sentence run's change passed at round 2 on
  `frozen_r17` (`reports/pixeltair/gate2t_asl0_out_r2.md`; two minor notes left open,
  test-only, since fixed). The W&B / validation / multi-process change failed rounds
  1 (`frozen_r18c`) and 2 (`frozen_r19`) and PASSED at round 3 on `frozen_r20`
  (`gate2t_wandb_out_r3.md`), two notes kept as known limits.
- Inference part: production code has had no finding since round 6 and is byte-identical
  to `frozen_r10`. What kept failing through round 14 is the GPU acceptance test script
  (ways it could miss an injected fault). The loop was stopped at round 14; the script was
  fixed once more and frozen (`frozen_r15`), passes on the real model (62 of 62 checks),
  and those last fixes are unreviewed. CLOSED BY THE USER'S RULING (2026-12-24 15:35):
  the gate is closed with the remaining gaps recorded as known limits, no further Codex
  round on that script. This is a ruling, not a Codex pass: say so if asked. The
  implementer was asked to write the limits into `docs/PIXELTAIR.md` ("Known limits of the
  GPU acceptance script") as part of its current change; check that section exists when it
  reports. Sources: its last list plus sections C/D of `gate2a_out_r14.md`.

## Open decisions for the user

- Whether a sentence run with the OCR loss settles bind against sentence: one seed each, so a gap of 2 or 3 points would not.
- Which checkpoint is the one that gets reported (suggested: fix it in advance, step 5,000,
  averaged weights), so that test scores of earlier checkpoints stay diagnostics.
- How to get the baselines' restored images (labmachine) for exact baseline numbers.
- Stage 2 design; a first probe of whether the understanding side can read degraded text
  was suggested and not run. Tonight's sign that matters for it: without text the trained
  model detects text worse on SA-Text.
- Whether to put the words into the validation picture captions in a later tree.
- When to commit.

## Gotchas

- NEVER EDIT A SHELL SCRIPT IN PLACE WHILE AN INSTANCE OF IT RUNS (bash reads scripts as
  it goes): `train_here.sh` is running for hours under each training run, and the scoring
  wrappers under a chain. Write the new version to another file and `mv` it over the old
  one (the running instance keeps the old file).

- Any edit under `scalesr/` changes the code hash stored in checkpoints: train from a copy
  and do not touch it while runs are going; a resume needs the identical command plus
  `--resume`.
- Root filesystem is full: set `TMPDIR`, `HF_HOME`, `TORCHINDUCTOR_CACHE_DIR` under this
  folder (the launcher does).
- The machine is shared: check `nvidia-smi` before using cards and only stop processes this
  work started. The CPU suite takes about 20 minutes and the mutation sweep about 15 when
  the machine is busy.
- Training-speed numbers from `diagnosis/time_training.sh` (the test launcher) are inflated
  by test bookkeeping; use the `realtiming_*` ones.
- `setsid nohup ... &` prints "Done" at once for the setsid parent; the Codex child keeps
  running. Check the output file.
- Subagents survive a clear; background waiters of the old session do not.
- Leftovers the user may delete: `smoke_r20/` (9.2 GB), `diag_framed_runs/` (2 GB, the
  wording test's outputs), `train_tree_r16c`, `train_tree_r19` (unused training copies),
  `tmp/launchtest_r20`, `tmp/queue_test`, `tmp/iqa_mutation`; and, of a FINISHED run, the
  older `state/step-XXXX/` folders (3.9 GB each; only needed to resume from that step).
