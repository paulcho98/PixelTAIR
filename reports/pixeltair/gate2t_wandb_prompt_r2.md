You are the Gate 2 reviewer for the change to the TRAINING code that adds reporting during
training (W&B logging and periodic validation) and several processes for text runs, round 2:
a CONFIRMATION pass on the change set that answers your round-1 findings G2T-REP-01..13.
This is production code; five full training runs (about 12 hours each) will be started from
it right after your review. You are read-only: do not modify files. Do not use a GPU and do
not load the 33 GB base model into a model. You may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`
(wandb 0.25.0 is installed there; use it OFFLINE only: `WANDB_MODE=offline`, a `WANDB_DIR`
under /tmp; never log online). Prefer targeted probes; the full CPU suite takes about 20 minutes.

THE TREE UNDER REVIEW is the frozen copy
  /work/pixeltair_runs/frozen_r19
(not edited after it was made; its `weights` is a symlink to the repository's weights). The
repository /work/ScaleSR (branch pixeltair-c1, base commit 722e4d1, nothing
committed) was identical to it when this prompt was written, but the implementer may still
be working there, so read and run from the frozen copy. Contract so far:
reports/pixeltair/spec_c1_localized_text.md (in the repository); runbook docs/PIXELTAIR.md
(section "Logging and validation" is rewritten). OUT of scope, unchanged: scripts/eval/,
tests/pixeltair_eval/, scripts/oracle_text.py, and the GPU acceptance script of the
inference part (tests/pixeltair/gpu_conditioning.py, forward.py, checks.py).

Your round-1 answer: /work/ScaleSR/reports/pixeltair/gate2t_wandb_out_r1.md
from line 11227 (FAIL: G2T-REP-01 BLOCKER; -02, -03, -05, -06, -07, -08, -09, -10 MAJOR;
-04, -11, -12, -13 MINOR). The planner checked every finding against the code and accepted
all thirteen; none was rebutted. Your round-1 prompt with the owner's contract (points 1-7)
and the pass criterion: reports/pixeltair/gate2t_wandb_prompt_r1.md. Both still apply.

The change set, against the tree round 1 reviewed (a frozen copy, not edited since):
  cd /work/pixeltair_runs
  diff -ruN --exclude=__pycache__ frozen_r18c/scalesr frozen_r19/scalesr
  diff -ruN --exclude=__pycache__ frozen_r18c/scripts frozen_r19/scripts
  diff -ruN --exclude=__pycache__ frozen_r18c/tests/pixeltair frozen_r19/tests/pixeltair
  diff -u frozen_r18c/docs/PIXELTAIR.md frozen_r19/docs/PIXELTAIR.md
The planner verified by recursive diff that exactly these differ from frozen_r18c:
scalesr/config.py, experiment.py, logbook.py, trainer.py, validation.py,
scalesr/models/training.py, the new scalesr/upload.py and
scripts/build_validation_inputs.py; in tests/pixeltair/ gpu_training.py, mutations.py,
recording.py, test_reports.py, test_trainer.py, tiny_training.py; docs/PIXELTAIR.md.
Byte-identical to frozen_r18c: train.py, every config, scalesr/data/, scalesr/losses/,
scalesr/models/{text,backbone,slr}.py, scalesr/instances.py, scalesr/pipeline.py,
scripts/oracle_text.py, scripts/eval/, tests/pixeltair_eval/, and
tests/pixeltair/{gpu_conditioning,forward,checks}.py. One new data file outside the tree:
weights/pixeltair_validation_inputs.safetensors (120 MB, read-only).

The owner's ruling for this fix round (the design you are confirming):
- The process that trains never imports or talks to wandb. It writes a local record only
  (OUTPUT/metrics.jsonl plus pictures). A separate process, scalesr/upload.py, started by
  the trainer with --follow and also runnable by hand on a finished or interrupted run,
  sends that record to W&B.
- The validation inputs are one fixed file with a checked digest; nothing is degraded at
  the start of a run any more.
- Validation results of an abandoned continuation are not reused after a resume.
- A reporting I/O error never stops training.
- Offline mode is kept for tests only; recovery is by re-running the uploader on the
  record, not by `wandb sync`.

What the change does, by the planner's reading of the diff (line numbers in frozen_r19):
- G2T-REP-01, -06: scalesr/trainer.py:13 sets `sys.modules["wandb"] = None` before
  accelerate is imported, so no code in the training process can import wandb.
  scalesr/logbook.py has no wandb import; `Logbook.start` (:163) starts
  `python -u scalesr/upload.py OUTPUT --follow` with `start_new_session=True`, a stdin
  pipe, `CUDA_VISIBLE_DEVICES=""` and its output in OUTPUT/upload.log. `Logbook.close`
  and `finish` (:175-200) write "finish" to the pipe, wait at most CLOSE_SECONDS = 180,
  then SIGTERM and SIGKILL the uploader's process group. The uploader (upload.py:62-90)
  also ends when its parent is gone (ORPHAN_SECONDS = 300, then it kills its own group).
- G2T-REP-02: every validation row carries `validation_of` = {images, weights setting,
  inputs digest, SHA-256 of the trained parameters} (validation.py:177, trainer.py:224-232);
  a resume appends a `{"resumed_from": step}` row (logbook.py:104-105); `validated`
  (logbook.py:141) drops the rows after the continued checkpoint and reuses a result only
  for an equal `validation_of`.
- G2T-REP-03: `load_inputs` (validation.py:64) reads the file and refuses another digest
  than `validation.inputs_sha256` (config.py:30-31, the one-thread digest
  adbde87f10d4f5d8... that round 1 reported), before the model is loaded (trainer.py:84-86);
  `Validation.__init__` refuses inputs whose names are not exactly the held-out crops
  (validation.py:157). `build_inputs` (validation.py:40) and
  scripts/build_validation_inputs.py make the file with one CPU thread and store 8-bit
  levels, asserting that they reproduce the degraded floats exactly.
- G2T-REP-04: the learning rate is read before `optimizer.step()` (trainer.py:279).
- G2T-REP-05: an explicitly empty `text.prompt_device` list is now counted and refused
  (scalesr/models/training.py:55-58).
- G2T-REP-07: `Logbook.attempt` (:110) turns a failed record write, uploader start or
  close into one warning; the record is appended behind a damaged last line (:126);
  `upload.read_rows` (upload.py:46) skips damaged lines; the run file is written
  atomically (upload.py:39); a failed picture write switches pictures off
  (validation.py:260-266); the step's record line is written after the checkpoint
  (trainer.py:296-310).
- G2T-REP-08, -10: line n of the record is logged as W&B history step n
  (upload.py:92-131); a later start asks the run for its step and continues behind it
  (:109); `python scalesr/upload.py OUTPUT` sends what is missing; a lock file prevents
  two uploads of one run (:144-152); OUTPUT/wandb_delivered.json notes a complete
  delivery.
- G2T-REP-09: `check_logging` (logbook.py:33-62) refuses a W&B sweep or launch context
  (upload.py:32-36, also refused by the uploader itself, :141), and on resume a changed
  entity or project against OUTPUT/wandb_run.json, which stores entity, project, id, name
  and the run's identity.
- G2T-REP-11: the three bitwise comparisons (test_reports.py:246-298) now run with
  validation and with the real wandb package uploading offline in the separate process
  while training runs; new tests from :408 to :600 and :736, :891.
- G2T-REP-12: tests/pixeltair/recording.py ignores forwards made without gradients;
  tiny_training.py checks the interventions also with validation on.
- G2T-REP-13: the dependency table lists the recognizer for every run with validation
  and the validation-inputs file (docs/PIXELTAIR.md, section 4).
- tests/pixeltair/mutations.py: the mutations of the removed thread code are replaced by
  mutations of the new code (list at :492-520).

Evidence (logs under /work/pixeltair_runs/logs/). Some of it was still being
produced when this prompt was written; read the files as they are and say what you saw:
- Targeted CPU tests and mutations on frozen_r19: cpu_affected_r19.log,
  mutations_affected_r19.log. The full suite and sweep follow (cpu_suite_r19.log,
  mutations_r19.log); round 1's tree had 131 tests and 359 mutations.
- A real launch on four RTX 5880 Ada cards from frozen_r19 with the owner's settings, W&B
  offline, 3 steps and a resume to step 4 (script diagnosis/launch_r19.sh; logs
  smoke_r19_launch.log, smoke_r19_launch_resumed.log, smoke_r19_launch_memory.log; outputs
  under /work/pixeltair_runs/smoke_r19/bind_ocr_loss_short/).
- The planner checked: the shared inputs file loads with the configured digest (152
  images of 3x512x512); after `from scalesr.config import load_config` and then
  `import scalesr.trainer` (the order of train.py) `sys.modules["wandb"]` is None and no
  wandb module is loaded.
- Not verified by anyone, and not verifiable in this review: W&B ONLINE (login, uploads,
  the value of `run.step` when an existing run is resumed, pictures). The first real run
  will be the first online use. Judge the online path from the installed wandb 0.25.0
  sources; say what would happen to TRAINING if it is wrong (the owner's requirement is
  that training is unaffected and the record can be sent later).

How the owner will launch (judge this configuration first): two processes, one image per
micro-batch, accumulation 8, `validation.every=250`, `logging.wandb=true` with
`logging.entity=wandb-entity logging.project=PixelTAIR logging.name=<run>`, the owner's key
exported as `WANDB_API_KEY` by the launcher (overriding the machine's), text runs with
`"text.prompt_device=[cuda:2,cuda:3]"` on four cards, no-text runs on two cards; 5,000
steps, a checkpoint every 1,000; each run in a tmux window, started through
`accelerate launch`; a stopped run is resumed with the same command plus `--resume`.

Pass criterion: as in round 1 (gate2t_wandb_prompt_r1.md, "Pass criterion"). This is the
confirmation round: the planner will not open further rounds for gaps of the kind "an
injected fault that the tests would not see" or for W&B conveniences; report those as
notes. BLOCKER or MAJOR is reserved for what can change or corrupt training, stop or stall
a run, lose a run's training results or its local record, send a run to another account,
or make a logged or validation number misleading.

Do this:
A. Disposition of G2T-REP-01..13: RESOLVED, PARTLY or NOT RESOLVED, each with file:line
   evidence. Repeat your own round-1 reproductions where they still apply: the retry draw
   during degradation (is there any path left by which the uploader, or anything reporting
   does in the training process, moves the Python, NumPy or Torch generators or the data
   stream?), the stale validation after a resume from an older checkpoint and after
   changed `validation.images` / `validation.weights`, the thread-count dependence of the
   validation inputs, the warm-up learning rates, `text.prompt_device=[]`, the exit that
   waits for the SDK, ENOSPC on the record and on pictures and a truncated record line,
   the inherited sweep context and a changed destination on resume.
B. The bitwise guarantee with the new design: reproduce on the miniature, for at least one
   text run with validation and the uploader on, that weights, EMA, both optimizers and the
   training samples equal those of a run with reports off, straight through and across a
   resume. Say whether test_reports.py compares what it claims.
C. New defects introduced by this change set. In particular:
   1. The uploader as a child of the main training process: the fork/exec from a process
      that holds CUDA and DDP state; the pipe that loader workers inherit; signals and
      Ctrl-C in a tmux window; `accelerate launch` and the second rank; can the child or
      its helpers ever touch a GPU, the training's files, or keep the launcher from
      returning; is every wait in `close`/`finish` bounded; what is left behind after a
      crash or a kill of the training; a resume started while an old uploader still holds
      the lock.
   2. `sys.modules["wandb"] = None`: can any import in the real launch path
      (train.py -> scalesr.config -> scalesr.trainer, accelerate launch, loader workers)
      load wandb before that line or fail because of it; does it change anything with
      everything off against frozen_r18c / frozen_r17 (accelerate used to import wandb
      there)?
   3. The record and the uploader: is "line n = history step n" kept across resumes,
      damaged lines, a restarted uploader and a by-hand upload; can rows be lost, sent
      twice or sent to another run; do the validation rows and pictures reach W&B with the
      right step; `run.step` on resume in wandb 0.25.0 (sources only).
   4. Validation: are the inputs in the file exactly what frozen_r18c computed with one
      thread (same digest, same order, same images as `held_out`); is `validated` with the
      parameter digest correct at step 0, at a checkpoint step after a resume, and at the
      last step; does computing the digest or the reordered `logbook.add` touch training?
   5. With everything off: is the tree behaviourally identical to frozen_r18c for
      training, resume and the smokes?
D. Notes (MINOR), if any.

Output format: sections A-D with findings as id (G2T-REP-R2-nn), severity, file:line, what
is wrong, a concrete scenario, smallest fix; one line on what you checked and found correct
and what you could not verify without a GPU or without going online; then the LAST line
exactly, without the leading spaces, PASS or FAIL:
    GATE2T_WANDB_R2_VERDICT: PASS
FAIL if there is at least one BLOCKER or MAJOR under the criterion above.
