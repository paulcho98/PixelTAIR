# pixeltair handoff (state rewritten 2026-12-26 09:00 KST: three runs finished, the last two running)

Read this first after a cleared session. "State right now" is what to act on; the rest is
reference. Older, longer states: `tmp/HANDOFF.before_rewrite_0900_26dec.md`,
`..._2035.md`, `..._1255.md`, `..._0250.md`.

## State right now (26 December, 09:00 KST, machine clock)

RUNS (five in all; names and settings in "Names" and "Training plan")
- FINISHED: `bind_ocr_loss` (bind + OCR loss). 24 Dec 19:06 to 25 Dec 08:05, 5,000 steps,
  five checkpoints, W&B record complete (https://wandb.ai/wandb-entity/PixelTAIR/runs/e0ff846f).
  Its final weights are scored (text scores and image quality; tables below).
- FINISHED: `sentence`. 25 Dec 08:06 to 20:24, 5,000 steps, five checkpoints, W&B record
  complete ("delivered: 5021 lines", https://wandb.ai/wandb-entity/PixelTAIR/runs/3d2b3a18).
  Validation with the sentence: 40.8 % at step 0, 48.2 % at step 5,000 on the averaged
  weights (trained weights 47.6 %); without text flat at about 20 %. Its final weights are
  scored (conditions no text and sentence) and reported to the user; numbers in "What the
  sentence run shows" and the image-quality tables.
- FINISHED: `bind` (no OCR loss). 25 Dec 20:27 to 26 Dec 08:48, 5,000 steps, five
  checkpoints, W&B record complete ("delivered: 5021 lines",
  https://wandb.ai/wandb-entity/PixelTAIR/runs/a412ee58). Validation with text: 37.0 % at
  step 0, 51.4 % at step 5,000 on the averaged weights (trained weights 50.8 %; the first
  run ended at 70.4 %, the sentence run at 48.2 %); without text 20.6 % -> 22.2 %. ITS FINAL
  WEIGHTS ARE SCORED (26 Dec 10:11 to 11:36 on card 6, `logs/score_bind_step5000_chain.log`
  ends in `CHAIN_END exit=0`), conditions no text, bind, bind shuffled; reported to the
  user at 11:45; numbers in "What the bind run shows" and the image-quality tables.
- RUNNING, SIDE BY SIDE, both started by their queues on 26 Dec in tmux session `session_run`,
  code `train_tree_r20`, upload clean ("0 lines are there already") at 08:57:
  `no_text`: command typed 08:52:07 into pane `%122` (window 0), cards 0,1; step 21 at
  08:57, 7.0 s per step, DONE ABOUT 19:00. W&B
  https://wandb.ai/wandb-entity/PixelTAIR/runs/19cac25e .
  `no_text_ocr_loss`: command typed 08:51:53 into pane `%130` (window `no_text_ocr_loss`),
  cards 2,3; step 21 at 08:57, 7.4 s per step, DONE ABOUT 19:40. W&B
  https://wandb.ai/wandb-entity/PixelTAIR/runs/879ccd25 .
  Validation at step 0 for both: 20.6 % (no text input exists in these runs). View:
  `python3 watch_run.py <run>`.
- NOTHING IS QUEUED: these are the last two of the five runs. The queue windows
  (`queue_bind`, `queue_no_text`, `queue_no_text_ocr_loss`) are finished and idle.

IN PROGRESS SINCE 26 DEC 11:00 (user requests of 26 Dec, about 10:45 to 11:00)
- A SIXTH RUN, `sentence_ocr_loss` (the sentence WITH the OCR loss, config `asl1.yaml` =
  the sentence config plus the bind config's OCR weights 0.05 / 0.1), for a fair comparison
  with bind + OCR loss. The user said yes to preparing it and wants it run. State at 12:30:
  (1) DONE: the Opus implementer added the config, tests (141 CPU tests ok, 402 of 402
  mutations killed: `logs/cpu_suite_r22.log`, `logs/mutations_r22.log`), the GPU smoke
  cell and docs in the repo; `scalesr/` and `train.py` are untouched (same code hash as
  the other runs); the tree is saved as `frozen_r22`.
  (2) Codex review round 1 FAILED at 12:37 on ONE MAJOR, a gap in the tests, not a defect:
  config, production path and launcher were found correct
  (`ScaleSR/reports/pixeltair/gate2t_asl1_out_r1.md` from line 26849). G2T-ASL1-R1-02: the
  tests would not notice a cell that points to another recognizer checkpoint (the config
  comparison runs after fixture paths are substituted; the smoke pins the LoRA digest but
  not PARSeq's). The planner confirmed it in the code and accepted it, with the minors
  R1-03 (dropped-prompt OCR regression also for the sentence) and R1-07 (runbook). Sent
  back to the same Opus implementer at 12:45; fixed by 13:50 in tests and runbook only (142
  CPU tests ok, 412 of 412 mutations killed: `logs/cpu_suite_r23.log`,
  `logs/mutations_r23.log`), verified by the planner, tree saved as `frozen_r23`. CODEX
  CONFIRMATION ROUND PASSED at 13:56 (`gate2t_asl1_out_r2.md` from line 5001: every
  round-1 finding resolved, no blocker or major). Kept as KNOWN LIMITS of the tests, not
  fixed (confirmation round; none touches the experiment): G2T-ASL1-R2-01 (minor: the
  negative config regression depends on the literal YAML text), R2-02 (note: the pairwise
  helper no longer asserts equal key sets), R2-03 (note: the dropout regression has no
  micro-batch with every prompt dropped, the case of the local micro-batch size of one;
  production was read and probed as correct in round 1).
  RIGHT AFTER THE REAL RUN STARTS compare the recognizer digest in its experiment record
  with the one of `bind_ocr_loss` (bb5792a6...cd00): the tests pin it in the smoke only.
  Done outside the repo: R1-06 (`watch_run.py` help names the sixth run). R1-05: queue
  behind the run that ends last. R1-01 (note): a resumed run reseeds its loader, so say
  so when reporting a run that was interrupted.
  (3) GPU SMOKE PASSED at 14:00 on cards 6-7 from `frozen_r23`: `logs/smoke_r23_asl1.log`
  ends with `ok     asl1` and `SMOKE_R23_EXIT 0` (three steps, OCR terms connected in every
  supervised micro-batch, effect of the text 0.0705, share left after reloading 1.02 in
  bfloat16 and 0.9986 in float32). Its output `smoke_r23/` (4.6 GB) can be deleted.
  (4) IN PLACE since 14:27: the training copy `train_tree_r20_sentence_ocr_loss`
  (= `train_tree_r20` plus the one config file) and the launcher `train_here.sh` with the
  run name `sentence_ocr_loss` (port 29560, four cards; moved over the old file by rename,
  the old one is `tmp/train_here.before_sentence_ocr_loss.sh`; the commands of the five
  other names are unchanged).
  (5) QUEUED at 14:27 (user's decision of 26 Dec about 14:20: "start the sentence + OCR run
  first, testing beside it on 6-7"): window `queue_sentence_ocr_loss` of `session_run` runs
  `queue_next_run.sh no_text_ocr_loss sentence_ocr_loss 0,1,2,3 %122`, log
  `train/queue_sentence_ocr_loss_after_no_text_ocr_loss.log`. It waits for
  `no_text_ocr_loss` (the run that ends last, about 20:00), then up to 10 minutes for all
  four cards to be empty, then types the command into pane `%122`. About 13 hours, so it
  should end about 09:30 to 10:00 on 27 Dec. If `no_text` should end more than 10 minutes
  AFTER `no_text_ocr_loss`, the queue writes NOT STARTED (cards not empty): then type the
  command by hand once cards 0-3 are empty.
- TESTING BESIDE IT, ON CARD 6, ONE JOB AT A TIME (the same decision; one job at a time
  because two at once slow the training by up to 20 % and the training run is the last
  thing to finish): `diagnosis/score_after_no_text_runs.sh 6` is running DETACHED since
  14:28 (log `logs/score_after_no_text_runs.log`). It waits until both no-text runs have
  finished properly, then scores: Real-Text and SA-Text level 2 for `no_text` and
  `no_text_ocr_loss` (conditions no text and bind: the harness needs a second condition),
  then SA-Text level 1 and level 3 for the released weights and all five runs, with the
  image quality after each test set. About 10.5 hours, so until about 07:00 on 27 Dec; the
  2x2 on the two main sets is complete about 22:30. Over when the log ends with
  `CHAIN_END exit=<code>` (0 = all done, 2 = not started and why; otherwise the failed
  step is in the log; it can be started again and skips what exists). NEVER EDIT that
  script while it runs.
- WHEN THE HAND-OVER HAS HAPPENED (about 20:00 to 20:15): check both no-text runs as in
  step 1 below; check the start of `sentence_ocr_loss` like a hand-over (validation line
  `152 images, 311 words, inputs adbde87f10d4f5d8`, step lines, `upload.log` with "0 lines
  are there already"); COMPARE THE RECOGNIZER DIGEST in
  `train/sentence_ocr_loss/wandb_run.json` with `train/bind_ocr_loss/wandb_run.json`
  (bb5792a6...cd00) and the code digest (f7af3ae9...384f); update the explainer page
  (it still says the bind run is not scored and knows nothing of the sixth run).
- AFTER THE SIXTH RUN: `bash diagnosis/score_run_all_sets.sh sentence_ocr_loss <card> "C0
  C1"` (the user will want it; ask or offer), and report the scores of the two no-text
  runs and of levels 1 and 3 (not reported yet).
  Scripts: `diagnosis/score_released.sh <set> <card>`, `score_trained.sh` and
  `score_iqa_unit.sh` (know all four sets; the image-quality list skips folders that are
  not there yet), `score_levels_chain.sh <card>` (one card, one job at a time, about 6 h:
  not used), `score_run_all_sets.sh <run> <card> "<conditions>"`,
  `score_all_runs_all_sets.sh <six cards>` (parallel lanes; written for the other order,
  not used).
- DISK (26 Dec 17:00): /mnt/nvme1n1 fell from 129 GB free (13:56) to 75 GB (16:57): in
  those three hours this work wrote 14.8 GB and the user's other session's folder
  `/work/tair-agent-runs` 38.9 GB. The user then deleted `smoke_r20`,
  `smoke_r23`, `diag_framed_runs` and the resume states of steps 1,000 to 4,000 of the
  three finished runs (bind_ocr_loss, sentence, bind: their final state and every
  averaged-weights file remain; they can no longer be resumed from an earlier step).
  Tonight this work still writes about 55 GB (two runs' last checkpoints 19, the sixth run
  23.5, testing about 12). WATCH THE DISK: a full disk crashes a run when it saves.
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
  folder (the scan in `publish/`), commit there with the no-reply author address, push
  only that branch as `main`. Codex audited the first cleaned copy (`publish/audit_*`).
  TO UPDATE after new results: repeat (1) to (3). Not in git: checkpoints (final averaged
  weights 0.8 GB per run: other storage, undecided), restored images, validation
  pictures, per-image score records, raw review transcripts, figures.
- CPU LOAD MATTERS: the two no-text runs went from 7.0 / 7.4 to about 7.8 to 8.5 s per step
  between 10:10 and 11:40 while one scoring job and the implementer's CPU tests ran. Do not
  stack jobs. The implementer's two rounds of CPU tests (11:00 to 12:25 and 12:50 to
  13:50) cost more; at 13:50 the runs were at 8.0 s per step and their ends at about 20:05
  (`no_text`) and 20:17 (`no_text_ocr_loss`), a little earlier if the speed recovers.

CARDS (user's rulings): 0-3 the training runs; 4-5 the user's other session "other-session"
(coordinate by message; it was idle at 08:57); 6-7 this session, for short jobs. Check
`nvidia-smi` before every use; the machine is shared. Never edit `train_tree_r20`.

AFTER A CLEAR: NOTHING OF THE OLD SESSION KEEPS WATCHING. Its timers and waiters are gone.
So the new session should:
1. CHECK THE TWO RUNNING RUNS when it is alive around their end (about 19:00 and 19:40 on
   26 Dec), or whenever it starts after that. For each of `no_text`, `no_text_ocr_loss`:
   `train/<run>/state/step-5000/complete`, `weights/ema-step-5000.safetensors`, last
   validation row for step 5000 in `metrics.jsonl`, `upload.log` ending in "delivered",
   never "upload refused" / "upload failed", no process with
   `paths.output_dir=.../train/<run>`. If one crashed, start nothing and tell the user (a
   run stopped after step 1,000 can be resumed with the same command plus `--resume`: the
   user decides). No run follows. Then update the explainer page status (artifact slug
   private-page-id with edit_version, and the same edit in
   `figures/explainer_page/index.html`; since 09:00 on 26 Dec it says three runs finished
   and the last two are running, with the test-set scores of the first run and the
   sentence run and the bind run's validation reading).
2. SCORING: the first run and the sentence run are scored. The bind run's final weights
   are the next to score (finished 26 Dec 08:48), ONLY WHEN THE USER ASKS: `diagnosis/score_trained.sh bind 5000
   <set> <card>` (default conditions no text, bind, bind shuffled; a sentence-trained
   model needs `CELLS="C0 C1"` in the environment), then add its folders to
   `diagnosis/score_iqa_unit.sh`. One scoring job at a time, on card 6 or 7 (two at once
   slowed training by 20 %; one slows it by about 3 %). The whole chain for one run took
   62 minutes with two conditions.
3. THE BASELINES' EXACT IMAGE-QUALITY NUMBERS (the user wants them): their restored images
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
4. Commit and push only when the user asks (see GITHUB above for what exists locally).

DISK: 177 GB free on /mnt/nvme1n1 at 08:57 on 26 Dec (root disk 4.4 GB). Each run writes
23.5 GB of checkpoints; the two running runs need about 47 GB.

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
75.4 -> 75.3 -> 67.6, SA-Text 66.6 -> 61.5 -> 47.6, although end-to-end reading without
text still rose: the model leans on the text input (matters for stage 2). (2) With bind,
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

- Whether to score the bind run's final weights now (card 6 or 7; about an hour).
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
