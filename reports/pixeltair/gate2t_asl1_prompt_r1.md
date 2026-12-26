You are the Gate 2 reviewer for the TRAINING part (PART T) of PixelTAIR, change set "asl1":
a sixth training cell, the sentence in the prompt WITH the OCR loss. You are read-only: do
not modify files. Do not use a GPU and do not load the 33 GB base model into a model. You
may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 /envs/scalesr/bin/python`
and `TMPDIR=/work/pixeltair_runs/tmp` (the root disk is full). The machine is
running two real training runs that slow down under CPU load: use targeted probes only, one
at a time; do NOT run the full CPU suite or the mutation sweep (both were run on this tree,
logs below).

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1 (nothing
committed). Contract: reports/pixeltair/spec_c1_localized_text.md. Runbook:
docs/PIXELTAIR.md. The tree under review is saved as
/work/pixeltair_runs/frozen_r22 (identical to the repository now). The tree
of the last passed review is /work/pixeltair_runs/frozen_r21c.
OUT of scope: scripts/eval/, scripts/iqa/, tests/pixeltair_eval/, tests/pixeltair_iqa/, and
the GPU acceptance script of the inference part (gpu_conditioning.py, forward.py, and
checks.py apart from the reload functions).

## Why this cell exists
Five cells have been trained for 5,000 steps each from the released ScaleSR LoRA: a0l0 (no
text), a0l1 (no text + OCR loss), a1l0 (bind), a1l1 (bind + OCR loss), asl0 (sentence in the
prompt, text.mode global_seq). On the test sets the OCR loss adds 9 to 18 points of
end-to-end reading F1 on top of bind, and bind alone beats the sentence by 3 to 5 points.
The user wants the missing comparison: the sentence WITH the OCR loss (asl1) against a1l1.
The number that will be reported is a test-set score of the weights this cell trains, so a
config or launch that does not train what its name says corrupts a scientific result. That
is the risk to review for.

## The change set
1. NEW config configs/pixeltair/asl1.yaml. Intended: asl0.yaml plus exactly the OCR weights
   of a1l1.yaml (loss.ocr.ce 0.05, loss.ocr.feat 0.1), and its own output folder.
     diff configs/pixeltair/asl0.yaml configs/pixeltair/asl1.yaml
     diff configs/pixeltair/a1l1.yaml configs/pixeltair/asl1.yaml
2. Tests and runbook, against frozen_r21c (the planner verified by recursive diff that
   exactly these six files differ and that the config is the only new file):
     diff -u /work/pixeltair_runs/frozen_r21c/docs/PIXELTAIR.md docs/PIXELTAIR.md
     diff -ruN /work/pixeltair_runs/frozen_r21c/tests/pixeltair tests/pixeltair
   (gpu_training.py, mutations.py, test_data.py, test_reports.py, test_trainer.py)
   By the implementer's statement: test_data.py compares the cells in pairs on their
   flattened settings (a0l0/a0l1, a1l0/a1l1, asl0/asl1 may differ only in loss.ocr.ce and
   loss.ocr.feat; a1l0/asl0 and a1l1/asl1 only in text.mode, text.visibility, text.slot; the
   output folder is checked separately against the cell name); test_trainer.py has a CPU
   cell check for asl1 with OCR terms above zero, five injected faults on sentence + OCR
   (text dropped, text not passed to the model, ce detached, feat detached, OCR terms
   detached on micro-batches that do not synchronise) and nine refused overrides for asl1;
   test_reports.py includes a sentence_ocr_loss run in the report/validation/resume/
   two-process tests; gpu_training.py gains the smoke cell asl1; mutations.py gains 12
   mutations; recording.py is unchanged because check_interventions always runs both
   check_text and check_ocr.
3. PRODUCTION CODE IS NOT CHANGED, on purpose: scalesr/ and train.py are byte-identical to
   the copy the five runs were trained from (/work/pixeltair_runs/train_tree_r20),
   so the code hash stored in the checkpoints stays the same (scalesr/experiment.py:57).
4. The launch (outside the repository, in /work/pixeltair_runs):
   - a training copy for the new run, train_tree_r20_sentence_ocr_loss = train_tree_r20
     plus the one file configs/pixeltair/asl1.yaml (train_tree_r20 itself must never be
     edited; `diff -rq train_tree_r20 train_tree_r20_sentence_ocr_loss`);
   - a DRAFT of the launcher with one more run name, not yet in place because the launcher
     is being executed by the two running runs:
       diff train_here.sh tmp/train_here.with_sentence_ocr_loss.sh
     `PRINT_ONLY=1 bash tmp/train_here.with_sentence_ocr_loss.sh sentence_ocr_loss 0,1,2,3`
     prints the command it would run and starts nothing (you may run that);
   - the run will be started by queue_next_run.sh (unchanged) typing
     `bash train_here.sh sentence_ocr_loss 0,1,2,3` into a tmux pane once the running runs
     have ended; progress is read with watch_run.py (unchanged).

## Evidence from runs on this tree (CPU only; no GPU run has been made yet)
- CPU suite: 141 tests ok, 0 failed, exit 0: /work/pixeltair_runs/logs/cpu_suite_r22.log
- Mutation sweep: 402 of 402 killed: /work/pixeltair_runs/logs/mutations_r22.log
- The GPU smoke of the new cell (`tests/pixeltair/gpu_training.py --cell asl1 --prompt-device
  cuda:1 data.batch_size=1`, two 48 GB cards) will be run from frozen_r22 only AFTER this
  review, and the real run only after that smoke passes.

## Pass criterion
FAIL if there is at least one BLOCKER or MAJOR. A BLOCKER or MAJOR is something that would
make the asl1 run train something other than "asl0 plus the OCR loss of a1l1" from the
released weights with the production code of the other five runs, or would make its
launch, logging, validation, checkpoints or resume wrong or not comparable with the other
runs, or a gap in the tests or the smoke through which such a fault would pass unseen in a
way these tests exist to catch (not every fault that could be injected: report those as
notes). Reviewer findings are checked against the primary fact before anything is changed,
so give file:line and a concrete scenario for each.

## Do this
A. The config. Load asl0, a1l1 and asl1 the way the trainer does (scalesr/config.py) and
   compare the RESOLVED configurations, including defaults and anything derived: is asl1
   exactly asl0 with the OCR weights of a1l1? Anything else that differs or that is taken
   from a different place for this combination (for example loss.ocr.max_instances 16
   against text.max_instances 32, require_gt_readable, crop, the recognizer checkpoint and
   its hash in the experiment record)?
B. The unchanged production code under this new combination. Read the path a micro-batch
   takes with text.mode global_seq AND OCR weights above zero (scalesr/trainer.py,
   losses/ocr.py, losses/objectives.py, data/satext.py, instances.py, models/text.py,
   validation.py, logbook.py, upload.py, experiment.py, checkpoint.py). Is there any place
   that silently assumes OCR only with mode none/branch, or the sentence only without OCR?
   In particular: an image whose sentence is dropped by text.prompt_dropout (0.2) is still
   OCR-supervised, as in a1l1 (the implementer says trainer.py:144-148, :252-259: confirm
   or refute, and say whether the two random streams are independent of the mode); the
   instances the OCR loss supervises are the same set a1l1 would supervise for the same
   image; validation with and without text and the metric names; two processes with
   text.prompt_device on separate cards; save, resume and the experiment check.
C. The tests. Could the new and changed tests pass while asl1 is wrong (the config trains
   bind, trains without the OCR loss, or the sentence does not reach the model)? Is
   anything that frozen_r21c's tests checked no longer checked, weakened or made
   vacuous by the rewrite of the pairwise comparison in test_data.py or by the edits in
   test_trainer.py / test_reports.py? Are the 12 new mutations meaningful, and is each
   killed by the test it names for the right reason? For the GPU smoke cell asl1
   (gpu_training.py, recording.py, checks.py reload functions): by reading, will the text
   check and the OCR check both run and both be meaningful for a cell without regions
   (asl0's "prompts longer by exactly the tokens of their sentences" together with "every
   supervised OCR term has a gradient ... and reaches the output")? Could the smoke pass
   for asl1 with the sentence or the OCR loss not in effect? Could it reject a correct asl1
   run (say what you cannot settle without a GPU)?
D. The launch. Launcher draft: the name-to-config mapping, the port (unique among the
   runs?), the per-run default of the code copy and its interaction with TREE, `--resume`
   and `upload` (train/<run>.tree), the four-card and three-card forms. Could the new entry
   change what any of the five existing run names do (the planner checked that the printed
   command for `sentence 0,1,2,3` is identical)? Does queue_next_run.sh tell
   `sentence_ocr_loss` apart from `sentence` in its process patterns, in both directions?
   Does watch_run.py show such a run correctly (text columns and OCR terms together)? Is
   the training copy exactly train_tree_r20 plus the one config, with the same code hash?
E. Notes (MINOR), if any, including the runbook text.

## Output format
Sections A-E with findings as id (G2T-ASL1-R1-nn), severity (BLOCKER, MAJOR, MINOR, NOTE),
file:line, what is wrong, a concrete scenario, the smallest fix; one line per section on
what you checked and found correct, and what you could not verify without a GPU; then the
LAST line exactly, without the leading spaces, PASS or FAIL:
    GATE2T_ASL1_R1_VERDICT: PASS
