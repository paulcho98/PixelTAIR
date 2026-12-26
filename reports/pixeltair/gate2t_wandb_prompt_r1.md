You are the Gate 2 reviewer for a change to the TRAINING code: reporting during training
(W&B logging and periodic validation) and several processes for runs that keep the
understanding weights on a separate card. This is production code; five full training runs
will be started from it right after your review. You are read-only: do not modify files. Do
not use a GPU and do not load the 33 GB base model into a model. You may run CPU-only probes
with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`
(wandb 0.25.0 is installed there; use it OFFLINE only: `WANDB_MODE=offline`, a `WANDB_DIR`
under /tmp; never log online). Prefer targeted probes; the full CPU suite takes about 20 minutes.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1
(nothing committed). Contract so far: reports/pixeltair/spec_c1_localized_text.md; runbook
docs/PIXELTAIR.md (sections "Several processes" and "Logging and validation" are new).
OUT of scope: scripts/eval/, tests/pixeltair_eval/, scripts/oracle_text.py, and the GPU
acceptance script of the inference part (tests/pixeltair/gpu_conditioning.py, forward.py,
checks.py); none of them changed.

The change set, against the tree your last pass confirmed (a frozen copy, not edited since):
  diff -ruN /work/pixeltair_runs/frozen_r17/scalesr scalesr
  diff -ruN /work/pixeltair_runs/frozen_r17/tests/pixeltair tests/pixeltair
  diff -u   /work/pixeltair_runs/frozen_r17/docs/PIXELTAIR.md docs/PIXELTAIR.md
The planner verified by recursive diff that exactly these differ from frozen_r17:
scalesr/config.py, scalesr/data/satext.py, scalesr/experiment.py, scalesr/models/training.py,
scalesr/trainer.py, the new scalesr/logbook.py and scalesr/validation.py; in tests/pixeltair/
gpu_training.py, mutations.py, test_trainer.py, tiny_training.py and the new test_reports.py;
docs/PIXELTAIR.md. Everything else is byte-identical, including train.py, scripts/, every
config, scalesr/models/{text,backbone,slr}.py, scalesr/losses/, scalesr/instances.py and
scalesr/pipeline.py. The final tree is saved as
/work/pixeltair_runs/frozen_r18c.

What the owner asked for (the contract of this change):
1. Everything off by default, and then the behaviour of frozen_r17 exactly.
2. THE HARD REQUIREMENT: with logging and validation switched on, the trained weights, the
   EMA, the optimizer state and the sequence of training samples are bitwise identical to a
   run with both switched off, also across a save and resume.
3. Per optimizer step: every loss term as the mean over the micro-batches of the step,
   learning rate, seconds per step, images per second, memory; `train.log` keeps its lines.
4. Validation at step 0, every `validation.every` steps and at the end, on the main process
   only, on the SA-Text crops that training excludes because they come from the same source
   photos as test images but are not test images themselves (152 images); their inputs are
   degraded with a fixed seed per image, identical for every run; with the EMA weights and
   with the raw trained weights; for text runs without text and with the run's own text
   form; word accuracy and character error rate of the frozen recognizer on the annotated
   boxes, PSNR, the generator loss terms that need no discriminator, a few pictures.
5. W&B must never stop or stall training: failures fall back to offline; a missing package
   or a missing account/project is reported before anything is loaded; a resume continues
   the same W&B run.
6. `text.prompt_device` may be given per process (a list), so that each process keeps its
   own copy of the frozen understanding weights on a card of its choice (copies may share a
   card; a process may not use another process's generator card). The old code refused
   `text.prompt_device` with more than one process (trainer.py:129 of frozen_r17).
7. The new settings are operational: not part of a run's identity, free to differ on resume.

What it does, by the implementer's statement (the planner read the trainer and placement
diffs and verified the file boundary and the logs):
- Config: `logging.{wandb,project,entity,name,offline}` and
  `validation.{every,images,weights,pictures}` (scalesr/config.py:17-36, checks at :78),
  left out of the identity (scalesr/experiment.py:24-32).
- Logging (scalesr/logbook.py): means over the micro-batches of the first process (:52-58);
  everything also to `metrics.jsonl` in the output folder; W&B calls in their own thread
  (:76); a failed start or upload switches to offline with one message (:110); a W&B that
  hangs is waited for at most 3 minutes at the start and at the end; a missing package
  stops training before anything is loaded (:22); the W&B run id is kept in `wandb_id.txt`.
- Validation (scalesr/validation.py; called at scalesr/trainer.py:214-222 and :315): on the
  first process only; a validation missed by an interruption is made up on resume;
  `untouched_random_state` keeps the global random state; buffers that a first forward
  creates are restored (validation.py:39), after a real two-process crash caused by them.
- Cards per process (scalesr/models/training.py:49-92; trainer.py:89): refusals before the
  model is loaded; the frozen understanding weights are left out of DDP's synchronisation
  (:90); every understanding forward still makes its own card current.
- Data (scalesr/data/satext.py:31-48, :84): image reading and degradation moved into
  functions that validation shares; `held_out` names the excluded sibling crops.
- The two minor notes of your last pass (G2T-ASL0-R2-01, -02) are fixed
  (tests/pixeltair/gpu_training.py:204, :245; test_trainer.py:817).

Evidence (logs under /work/pixeltair_runs/logs/):
- CPU suite on the final tree: 131 tests ok, exit 0 (cpu_suite_r18.log). Mutation sweep:
  359 of 359 killed (mutations_r18.log).
- The bitwise guarantee: tests/pixeltair/test_reports.py:188-216 compare runs with reports
  off and on for a run without text (with LoRA dropout), bind with the OCR loss (with
  loader workers) and the sentence form, straight through and stopped and resumed:
  weights, EMA, discriminator, both optimizers and schedulers, the saved random states, the
  step lines of train.log and every training sample. With two processes the same holds
  with reports (:237) and with per-process prompt devices against none, including the
  gradients of both processes (:652). With everything off the tree gave identical results
  to frozen_r17 on the three run types
  (/work/pixeltair_runs/diagnosis/defaults_r18.py). Stated limit: GPU
  training is not repeatable bit for bit, so this is proven on the CPU only.
- Real cards (RTX 5880 Ada 48 GB), released weights, logs smoke_r18_*.log, outputs under
  /work/pixeltair_runs/smoke_r18/: the smokes of bind with OCR loss and of
  the sentence form pass with one and with two processes (float32 share after reloading
  0.9985 to 0.9998; both processes log identical gradient norms; understanding weights
  unchanged; each copy on its own card); a two-process run resumed from step 10 to 12 on
  other cards; two-process runs with W&B offline and validation on wrote metrics.jsonl,
  the validation outputs and an offline W&B run. Speed: bind with OCR loss on two
  processes 8.7 s per step of 16 images; the sentence form 7.7 s; no text 7.3 s. One
  validation on the 152 images: about 187 s for a text run, 72 s without text, no higher
  peak memory. Validation at the starting weights: word accuracy 21 % for the input, 21 %
  restored without text, 37 % with text, 94 % for the ground truth.
- Not verified by anyone: W&B online (login, uploads, joining a resumed run; how
  `wandb sync` joins two offline parts with one id); four processes on six cards; a run
  longer than 12 steps; random draws that the wandb package makes in its own thread could
  change the saved Python random state (the implementer states that no weights or samples
  depend on that state).

How the owner will launch (so judge this configuration first): two processes, one image per
micro-batch, accumulation 8, `validation.every=250`, `logging.wandb=true` with entity and
project given, the key in `WANDB_API_KEY`; text runs with
`"text.prompt_device=[cuda:2,cuda:3]"` on four cards, no-text runs on two cards; 5,000 steps,
a checkpoint every 1,000.

Pass criterion:
- A defect in the production code that would change or corrupt training, make a documented
  run fail or stall, lose a run's results, or break the contract above under honest use is
  BLOCKER or MAJOR. This includes anything by which logging or validation can alter the
  weights, the EMA, the optimizer or the data stream, on the CPU or on GPUs.
- A defect that only makes a logged or validation number wrong or misleading is MAJOR if a
  reader would draw a wrong conclusion from the curves, otherwise MINOR.
- A gap in the TESTS is MAJOR only if you could NOT verify that the current implementation
  is correct for that behaviour; otherwise MINOR. Gaps of the kind "an injected fault that
  the tests would not see" are notes.
- Operating assumptions as before (one operator following docs/PIXELTAIR.md who may make
  ordinary mistakes; inputs not modified during a run).

Do this:
A. Can reporting change training? Go through every path by which the new code touches the
   model, the EMA, the optimizers, the gradient accumulation window, the random generators
   (torch on every device, numpy, Python, the dataloader workers), the dataset object, the
   recognizer and the perceptual network that training also uses, autocast and grad modes,
   CUDA state such as the current device, and memory. Include: validation with the EMA
   weights (how they are swapped in and restored, also on an exception), validation at step
   0 and right after a checkpoint, resume in the middle of a validation interval, two
   processes (what the other process does while the main one validates, timeouts,
   `wait_for_everyone`), and `.item()` or similar calls inside the accumulation window.
   Reproduce the bitwise comparison yourself on the miniature for at least one text run
   with validation on, and say whether the tests really compare what they claim.
B. Is the validation set what it claims: exactly the excluded sibling crops, disjoint from
   the training set and from both test sets, the same inputs for every run and every
   resume, independent of the training data stream? Are the logged quantities what their
   names say (means over the step; accuracy and error rate definitions; which weights;
   with or without text)?
C. Per-process cards: is the placement correct and safe for the owner's layout and for the
   variants in the runbook; can a process end up using another's card or the wrong copy;
   is leaving the frozen weights out of the synchronisation correct for save, resume, EMA
   and the checkpoint contents (is anything now missing from or duplicated in a
   checkpoint); does a single process with one name behave as before?
D. W&B: can any W&B behaviour stop, stall or crash a run (network loss in the middle, a
   full disk for the offline folder, a hung thread at the end, a resumed run whose id
   exists online or does not)? Is the user's key in `WANDB_API_KEY` what is used, and can a
   run log to another account by accident?
E. With everything off: is the tree behaviourally identical to frozen_r17 for training,
   resume and the smokes? Confirm or refute the change-set boundary.
F. Notes (MINOR), if any.

Output format: sections A-F with findings as id (G2T-REP-nn), severity, file:line, what is
wrong, a concrete scenario, smallest fix; one line on what you checked and found correct
and what you could not verify without a GPU or without going online; then the LAST line
exactly, without the leading spaces, PASS or FAIL:
    GATE2T_WANDB_R1_VERDICT: PASS
FAIL if there is at least one BLOCKER or MAJOR under the criterion above.
