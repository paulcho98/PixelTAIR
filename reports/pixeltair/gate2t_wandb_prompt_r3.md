You are the Gate 2 reviewer for the change to the TRAINING code that adds reporting during
training (W&B logging by a separate uploader process, periodic validation) and several
processes for text runs, round 3: a SHORT CONFIRMATION of the change set that answers your
round-2 findings G2T-REP-R2-01..09. It is small (about 320 changed diff lines of production
code in four files) and touches reporting code only. Five full training runs will be started
right after your answer, so be quick and targeted: a few CPU probes, not the full suite.
You are read-only: do not modify files. Do not use a GPU and do not load the 33 GB base
model into a model. CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`
(wandb 0.25.0 there; OFFLINE only: `WANDB_MODE=offline`, a `WANDB_DIR` under /tmp, synthetic
settings files under /tmp only; never log online).

THE TREE UNDER REVIEW is the frozen copy
  /work/pixeltair_runs/frozen_r20
(not edited after it was made; `weights` is a symlink to the repository's weights). Read
and run from it, not from the repository, where the implementer may still be working.

Your round-2 answer: /work/ScaleSR/reports/pixeltair/gate2t_wandb_out_r2.md
from line 11576 (FAIL: G2T-REP-R2-01..05 MAJOR, -06..09 MINOR; G2T-REP-01..06 and 10..13
RESOLVED; the bitwise guarantee, everything-off and the change-set boundary confirmed). The
planner checked all nine against frozen_r19 and accepted all nine; none was rebutted. The
contract and the pass criterion are those of gate2t_wandb_prompt_r1.md and
gate2t_wandb_prompt_r2.md in the same folder.

The change set, against the tree round 2 reviewed (a frozen copy, not edited since):
  cd /work/pixeltair_runs
  diff -ruN --exclude=__pycache__ frozen_r19/scalesr frozen_r20/scalesr
  diff -ruN --exclude=__pycache__ frozen_r19/tests/pixeltair frozen_r20/tests/pixeltair
  diff -u frozen_r19/docs/PIXELTAIR.md frozen_r20/docs/PIXELTAIR.md
The planner verified by recursive diff that exactly these differ from frozen_r19:
scalesr/logbook.py, trainer.py, upload.py, validation.py; in tests/pixeltair/ conftest.py,
gpu_training.py, mutations.py, run_cpu.py, test_reports.py, tiny_training.py;
docs/PIXELTAIR.md. Everything else is byte-identical, including train.py, scripts/, every
config, scalesr/config.py, experiment.py, data/, losses/, models/, instances.py,
pipeline.py.

What the change does, by the planner's reading of the diff (line numbers in frozen_r20):
- R2-01: before `wandb.init` the uploader builds the SDK's effective settings and refuses a
  sweep or launch context from settings files (upload.py:116-118); after `wandb.init` and
  before anything is logged it compares the run's entity, project and id with the run file
  and refuses a difference (upload.py:133-135); the delivered note records what the SDK
  opened (:154). A refusal is not retried (`Refused`, upload.py:71, :197).
- R2-02: a daemon thread started first thing watches the pipe and the parent whatever the
  SDK is doing, and ends the process LAST_SECONDS = 300 after "finish", a closed pipe or a
  dead parent (upload.py:75-99); the run file is read after the lock is held (:193); every
  pass of the loop checks, after reading the record and before logging, that the run file
  still names the same entity, project and id, else the upload stops (:102-109, :145).
- R2-03: a fresh start is refused, before the model is loaded, when the output folder holds
  train.log, metrics.jsonl, wandb_run.json or validation/ (trainer.py:100-108,
  logbook.py:22).
- R2-04: a validation never writes into a picture folder that exists: `step-0250`, then
  `step-0250.2`, ... (validation.py:228-240).
- R2-05: on resume an unreadable or damaged run file no longer stops the start
  (logbook.py:56-60); `Logbook.prepare` never replaces an existing run file and switches
  the upload off with one warning if it cannot be read (logbook.py:162-168); the search for
  the record on resume is inside the error boundary (logbook.py:108-112). A real change of
  entity or project is still refused.
- R2-06: the wandb import guard is also set first in the test entry points (conftest.py,
  run_cpu.py, gpu_training.py, tiny_training.py).
- R2-07: `x_disable_stats=True, x_disable_machine_info=True` in the uploader's settings
  (upload.py:129-131).
- R2-08: `validation/images` is uploaded with a validation row (upload.py:161-168).
- R2-09: a by-hand upload honours `WANDB_MODE=offline` (upload.py:179).
- New tests in tests/pixeltair/test_reports.py from :965 to the end (one per major point),
  new mutations in mutations.py; the runbook describes the new behaviour.

Evidence (logs under /work/pixeltair_runs/logs/; some may still be in
production, read them as they are): cpu_affected_r20.log, mutations_affected_r20.log,
smoke_r20_launch*.log (a real two-process launch with a resume on RTX 5880 Ada cards);
the full suite and sweep follow.

THIS IS THE LAST ROUND on reporting. The owner has capped it: after this answer the runs
start. So separate strictly:
- BLOCKER / MAJOR only for: something in THIS change set that can change or corrupt
  training, stop or stall a running training, lose training results or the local record
  (metrics.jsonl, pictures that a record line points to), or send a run to another W&B
  destination under the owner's ordinary use (the launch described in round 2: the owner's
  key exported, entity wandb-entity, project PixelTAIR, a tmux window per run, resume with the
  same command plus `--resume`); or a round-2 MAJOR that is still reproducible.
- Everything else (further hardening of the uploader, contrived environments, injected
  faults the tests would not see, online behaviour that cannot be verified here) is a NOTE.
  List notes briefly; they will be recorded as known limits, not fixed before the launch.

Do this:
A. Disposition of G2T-REP-R2-01..09: RESOLVED, PARTLY or NOT RESOLVED, with file:line.
   Repeat your own round-2 reproductions for R2-01 to R2-05 (the synthetic settings files
   with a sweep and with a launch; the uploader blocked inside the SDK when its training
   dies, the moved run file and the resumed row; the fresh start over a leftover run file;
   the overwritten picture after returning to an older checkpoint and after changed
   validation settings; the unreadable run file and the failing record check on resume).
B. New defects introduced by this change set, under the separation above. In particular:
   can the new fresh-start refusal or the new picture folders break an ordinary start or an
   ordinary resume; can the watcher thread end an upload that should go on, or leave the
   trainer's `close` unbounded; can the destination check refuse the owner's ordinary run
   (judge `run.entity`, `run.project`, `run.id` against the given strings from the 0.25.0
   sources; online cannot be tested); do `x_disable_stats` / `x_disable_machine_info`
   exist in 0.25.0 and leave logging intact; is training with reports on still bitwise
   equal to reports off, and reports-off still equal to frozen_r19 (one targeted
   comparison on the miniature is enough).
C. Notes, briefly.

Output format: sections A-C with findings as id (G2T-REP-R3-nn), severity, file:line, what
is wrong, a concrete scenario, smallest fix; one line on what you checked and found correct
and what you could not verify; then the LAST line exactly, without the leading spaces, PASS
or FAIL:
    GATE2T_WANDB_R3_VERDICT: PASS
FAIL if there is at least one BLOCKER or MAJOR under the separation above.
