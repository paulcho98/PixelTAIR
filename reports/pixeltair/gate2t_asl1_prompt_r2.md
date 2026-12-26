You are the Gate 2 reviewer for the TRAINING part (PART T) of PixelTAIR, change set "asl1"
(the sentence in the prompt WITH the OCR loss), round 2: a CONFIRMATION pass on the change
set that answers your round-1 findings. It touches the runbook and four files under
tests/pixeltair/ only. You are read-only: do not modify files. Do not use a GPU and do not
load the 33 GB base model into a model. You may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 /envs/scalesr/bin/python`
and `TMPDIR=/work/pixeltair_runs/tmp`. Two real training runs are going and
slow down under CPU load: targeted probes only, one at a time; do NOT run the full CPU suite
or the mutation sweep (both were run on this tree, logs below).

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1 (nothing
committed). The tree under review is saved as /work/pixeltair_runs/frozen_r23
(identical to the repository now). The tree you reviewed in round 1 is
/work/pixeltair_runs/frozen_r22 (not edited since). Scope and out-of-scope
as in round 1 (reports/pixeltair/gate2t_asl1_prompt_r1.md).

Your round-1 answer: reports/pixeltair/gate2t_asl1_out_r1.md from line 26849: config,
production path and launcher correct; FAIL on G2T-ASL1-R1-02 (MAJOR, recognizer identity
not covered by the config comparison nor pinned in the smoke); R1-03, -05, -06, -07 MINOR;
R1-01, -04 NOTE. The planner checked each finding against the code and accepted all of
them; none was rebutted.

The change set, against frozen_r22:
  diff -u   /work/pixeltair_runs/frozen_r22/docs/PIXELTAIR.md docs/PIXELTAIR.md
  diff -ruN /work/pixeltair_runs/frozen_r22/tests/pixeltair tests/pixeltair
The planner verified by recursive diff that exactly five files differ: docs/PIXELTAIR.md
and tests/pixeltair/gpu_training.py, mutations.py, test_data.py, test_trainer.py; that
scalesr/ and train.py are byte-identical to the copy the finished runs trained from
(/work/pixeltair_runs/train_tree_r20); and that configs/pixeltair/asl1.yaml
is unchanged (sha256 57a3b66cd14f40c004ccec4e15161ddfbe324b320d5b9fcb0911c05456dc5935) and
identical to the one in the training copy train_tree_r20_sentence_ocr_loss. The launcher
draft (pixeltair_runs/tmp/train_here.with_sentence_ocr_loss.sh) is unchanged since round 1.

What it does, by the implementer's statement:
- G2T-ASL1-R1-02 (a), tests/pixeltair/test_data.py: `PAIRS_OF_CELLS` (202-210) lists each
  pair of cells and the settings that may differ; besides the five pairs of round 1 it adds
  a0l0/a1l0 and a0l1/a1l1 (text.mode, text.visibility, text.prompt_dropout), so all six
  cells are linked. `check_pairs` (213) compares every flattened key, only the output folder
  exempt. `committed_settings` (223) is DEFAULTS merged with the raw YAML, with no fixture
  substitution. New test `test_cells_name_the_same_files` (229) checks the six committed
  files and then refuses copies of asl1.yaml and a1l1.yaml with only loss.ocr.checkpoint,
  train.init_weights or data.degradation changed, naming the key. The resolved comparison
  stays (286) and uses `check_pairs` too.
- G2T-ASL1-R1-02 (b), tests/pixeltair/gpu_training.py:108, :328: `RECOGNIZER` holds the
  SHA-256 of weights/parseq-bb5792a6.pt (bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00,
  the digest you hashed in round 1); `smoke_config` checks it with `file_sha256` for every
  cell with OCR loss (a0l1, a1l1, asl1, a1position) before the trainer starts and refuses
  with "is not the released recognizer". test_trainer.py:862-876: the real constant is
  asserted in full; for all four OCR cells a moved copy is accepted and a changed file
  refused; a0l0, a1l0, asl0 are not affected by a changed file.
- G2T-ASL1-R1-03, test_trainer.py:370-397: the dropout regression runs for bind and for
  global_seq, requires that some image has no prompt at all, and that every micro-batch
  supervises both of its images with both OCR terms.
- G2T-ASL1-R1-04 (your note), test_trainer.py:684-711: the equal-length word substitution
  also runs with the OCR loss, which gets the same target word each time, so a change of
  the gradient can only come from the sentence (4.7 %; 4.3 % for the existing variant). One
  forward and backward pass through the real OCRLoss, not a full trainer step.
- G2T-ASL1-R1-07, docs/PIXELTAIR.md:13, :17 (142 tests, 412 mutations, about half an hour),
  :40-41 (the smoke's recognizer check), :167-170 (micro-batch against optimizer step: the
  files give 2 processes x 2 images x 4 = 16, the local launch 2 x 1 x 8 = 16).
- Ten new mutations (mutations.py:490-499): two faults in asl1.yaml (another recognizer,
  other initial weights); the raw comparison left out, or its checkpoint or initial weights
  replaced first; the recognizer check switched off, applied without OCR loss, applied to
  bind only, or a wrong digest pinned; dropout hiding a sentence's words from the OCR loss.
- Outside the repository, by the planner: R1-06 (pixeltair_runs/watch_run.py:150 names the
  sixth run); R1-05 (the run will be queued behind the run that ends last, checked when it
  is queued); R1-01 noted for reporting. The implementer adds a limit you should know: the
  digest pin lives in the smoke only; a real run records the recognizer's hash but does not
  compare it with other runs, which would need a production change. The planner will
  compare `loss.ocr.checkpoint` in the experiment record of sentence_ocr_loss with that of
  bind_ocr_loss right after the run starts.

Evidence from runs on the final tree (CPU only):
- CPU suite: 142 tests ok, 0 failed, exit 0: /work/pixeltair_runs/logs/cpu_suite_r23.log
- Mutation sweep: 412 of 412 killed: /work/pixeltair_runs/logs/mutations_r23.log
- The GPU smoke of asl1 (two 48 GB cards, from frozen_r23, with --output) is run only after
  this review; the real run only after that smoke passes.

Pass criterion, unchanged from round 1. This is the confirmation round: the planner will not
open further rounds for gaps of the kind "an injected fault that the tests or the smoke do
not see"; report such gaps as notes.

Do this:
A. Disposition of G2T-ASL1-R1-02, -03, -04, -06, -07: RESOLVED, PARTLY or NOT RESOLVED, with
   file:line evidence. Repeat your own round-1 reproductions: the asl1-only checkpoint-path
   substitution against the pairwise assertions and against `check_definition` / the smoke
   configuration, and the replay with the dropped micro-batch's supervision removed.
B. Confirm or refute that exactly the five stated files changed against frozen_r22 and that
   production code, every config and the launcher draft are unchanged.
C. New defects introduced by this change set: can the new raw-YAML comparison or the new
   recognizer check reject a correct cell or smoke (a moved or symlinked copy of the
   checkpoint, a relative path, the hfaid cell, cells without OCR loss, a1position), or
   accept what they are meant to refuse? Is anything that round 1's tree checked no longer
   checked or made vacuous by the rewrite of test_training_configs? Are the allowed
   differences of the two added pairs (a0l0/a1l0, a0l1/a1l1) right?
D. Notes (MINOR), if any.

Output format: sections A-D with findings as id (G2T-ASL1-R2-nn), severity, file:line, what
is wrong, a concrete scenario, smallest fix; one line on what you checked and found correct
and what you could not verify without a GPU; then the LAST line exactly, without the
leading spaces, PASS or FAIL:
    GATE2T_ASL1_R2_VERDICT: PASS
FAIL if there is at least one BLOCKER or MAJOR under the criterion above.
