You are the Gate 2 reviewer for the TRAINING part (PART T) of a small change set: one new
training cell and a corrected check in the training smoke. You are read-only: do not modify
files. Do not use a GPU and do not load the 33 GB base model into a model. You may run
CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.
The machine is under load; the full CPU suite takes about 20 minutes, so prefer targeted
probes.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1
(nothing committed; new files are intent-to-add). Contract:
reports/pixeltair/spec_c1_localized_text.md. Runbook: docs/PIXELTAIR.md.

Scope. PART T passed in every round up to round 14. This change set is on top of the tree
saved as /work/pixeltair_runs/frozen_r15. OUT of scope here: scripts/eval/,
tests/pixeltair_eval/, and the GPU acceptance script of the inference part
(tests/pixeltair/gpu_conditioning.py, forward.py and everything in checks.py except the
reload functions named below); that script is frozen at frozen_r15 and its open review is
a separate decision of the project owner. Do not review it again here.

The change set:
  diff -ruN /work/pixeltair_runs/frozen_r15/tests/pixeltair tests/pixeltair
  diff -u   /work/pixeltair_runs/frozen_r15/docs/PIXELTAIR.md docs/PIXELTAIR.md
  configs/pixeltair/asl0.yaml (new; compare with configs/pixeltair/a1l0.yaml)
The planner verified by recursive diff that exactly these differ from frozen_r15:
configs/pixeltair/asl0.yaml (new), docs/PIXELTAIR.md, and in tests/pixeltair/ checks.py,
gpu_training.py, mutations.py, test_data.py, test_trainer.py. scalesr/, scripts/ and
train.py are byte-identical to frozen_r10 (the production code of record) and the four
existing configs to frozen_r15. The final tree is saved as
/work/pixeltair_runs/frozen_r16c.

Part 1, the new cell. The oracle on the released weights showed that text written as one
sentence into the prompt (oracle cell C1: `text.mode: global_seq`, `slot: user`) beats the
per-instance bind form zero-shot. The project owner decided to add exactly one trained
run in that form, without the OCR loss, next to the 2x2: `asl0`. It is meant to be
identical to a1l0 except for the way the text is given: `mode: global_seq`,
`visibility: all`, `position: false`, `slot: user`; `prompt_dropout: 0.2` and everything
else as in a1l0. By the implementer's statement: the config (asl0.yaml:27-37); the cell in
the GPU smoke (gpu_training.py:48 and :59); CPU tests (test_data.py:97, :220-221, which
compares the text section with oracle cell C1 plus the dropout; test_trainer.py:153, :156,
:763, :783-791); seven mutations (mutations.py:460-466); the runbook. Mode-specific
behaviour the implementer reports, with the lines that do it: a dropped sample gets an
empty list (scalesr/instances.py:98); a micro-batch that is empty as a whole takes the
plain path (scalesr/models/backbone.py:109); next to a sample with text, a dropped sample
gets the released prompt's keys and values (scalesr/models/text.py:197); prompts of
different lengths are padded and the padding masked (text.py:201-214). The GPU smoke ran
one image per micro-batch, so mixed lengths in one micro-batch were exercised on the CPU
only.

Part 2, the reload check. The smoke's check that the text still acts after saving and
reloading (`compare_reload` in tests/pixeltair/checks.py, old limits 0.8 < share < 1.25)
failed for text cells at 10 steps (share 0.78 for a1l1, 0.738 for a1l0) after passing at 3
steps with 0.81 to 0.86. The planner asked the implementer to decide by measurement
between "the limit sits at the noise level" and "conditioning really weakens after
reloading" (a production matter). The implementer's result, on six sets of weights with
four inputs each (scripts and data: /work/pixeltair_runs/diagnosis/
reload_share*.py and *.pt; logs reload_share.log, reload_share_steps.log, a1l0_30steps.log
under /work/pixeltair_runs/logs/):
| measurement | result |
|---|---|
| float32 share, reloaded model against training forward, branch cells, 3, 10 and 30 steps | 0.991 to 1.003 |
| the same for asl0 | 0.992 to 1.000 |
| bfloat16 share as the smoke computed it, 3 rounding draws per input | 0.68 to 1.22 |
| bfloat16 training forward against itself, another rounding draw | 0.58 to 1.13 |
The a1l0 value 0.738 was reproduced exactly with the trainer's TF32 setting on; the same
weights and input with noise of 1e-3 added give 0.970 and 0.754; the old check reads 0.967
on a1l0 at 30 steps. Both sides of the comparison load the same EMA file
(gpu_training.py:178, :188, :212-214). Conclusion: rounding noise, nothing lost.
The fix (tests only): `in_float32` and `share_left` are new, `compare_reload` takes
`exact` and asserts 0.95 < float32 share < 1.05 and 0.4 < bfloat16 share < 1.6
(checks.py:193-241); a CPU regression (test_trainer.py:598) and four mutations
(mutations.py:456-459).
A separate observation the implementer reports, not a reload fault: after 10 and 30 smoke
steps of a1l0 (batch size 1, synthetic inputs) the TRAINED weights show a smaller text
effect (0.010 to 0.022) than the EMA weights (0.019 to 0.023), which have barely moved at
decay 0.998.

Evidence from runs on the final tree (logs under /work/pixeltair_runs/logs/):
- CPU suite: 109 tests ok, exit 0 (cpu_suite_r16.log). Mutation sweep: 330 of 330 killed
  (mutations_r16.log).
- GPU smokes from frozen_r16c on two 48 GB cards, one image per micro-batch, understanding
  branch on the second card: asl0 at 3 steps ok (bfloat16 share 1.04, float32 0.9987; text
  effect 0.0705; 12 micro-batches, 3 of them dropped, the others 9 to 22 extra tokens);
  a1l1 at 3 steps ok (0.908 / 0.9998); a1l1 at 10 steps ok (0.785 / 0.9999)
  (smoke_r16c_asl0.log, smoke_r16c_a1l1.log, smoke_r16c_a1l1_10steps.log). Peak memory
  with the float32 pass at the end of the smoke: 41 GB on the generator's card and 43 GB on
  the prompt card.

Pass criterion, as in earlier rounds (ruling of the project owner's planner):
- A defect in the production code that would make numbers wrong, make a documented run
  fail, or break the amended spec under honest use is BLOCKER or MAJOR.
- A gap in the TESTS is MAJOR only if you could NOT verify that the current
  implementation is correct for that behaviour; otherwise MINOR under
  "Test-coverage notes".
- A defect in the GPU smoke (tests/pixeltair/gpu_training.py and its helpers) that would
  make a correct implementation fail, or would let a wrong RESULT pass on the real model,
  is MAJOR. Weigh this as before for the training part: a wrong result is one that the
  smoke exists to catch (a cell that is not the cell it names, text or OCR loss that does
  not reach the optimizer, weights that do not reload to the same model), not every
  fault that could be injected.
- Operating assumptions unchanged (one operator following docs/PIXELTAIR.md who may make
  ordinary mistakes; inputs not modified during a run; no hand-edited result or
  checkpoint files).

Do this:
A. The cell. Is configs/pixeltair/asl0.yaml exactly the intended experiment (identical to
   a1l0.yaml except for how the text is given)? Does training in this mode, as the
   production code stands, do what the spec says for global_seq (section 4.1-4.3): the
   sentence in the user prompt in reading order, each sample's own prefix length as the
   temporal index, prompt dropout falling back to the released prompt, samples of
   different lengths in one micro-batch and across processes, saving and `load_model`
   restoring the text section? Any defect in the production code for this mode in
   training, including two processes and two images per GPU (the node configuration,
   which no GPU run has exercised)?
B. The smoke cell and its protections: can `--cell asl0` pass for a configuration that is
   not this cell, or fail for the correct one? Are the override allowlist and the cell
   definition check as tight for asl0 as for the other cells?
C. The reload check. Do you agree, from the data and by your own CPU probes, that the
   old failures were rounding noise and that no conditioning is lost on reload? Are the
   new limits sound: can the float32 limit reject a correct model (TF32, the prompt cache
   rebuilt in float32, the model converted in place and used afterwards), can the wide
   bfloat16 limit accept a model that lost its text? Is anything that the old check
   caught no longer caught?
D. The observation on trained against EMA weights: is there a defect in how text
   conditioning is trained (gradient paths to the LoRA through the instance or sentence
   tokens, prompt dropout, the learning-rate schedule in the smoke), or is a smaller text
   effect after a few steps at batch size 1 consistent with correct training? Say what
   you could establish and what you could not.
E. Confirm or refute the change-set boundary stated above.
F. Test-coverage notes (MINOR), if any.

Output format: sections A-F with findings as id (G2T-ASL0-nn), severity, file:line, what is
wrong, a concrete scenario, smallest fix; one line on what you checked and found correct
and what you could not verify without a GPU; then the LAST line exactly, without the
leading spaces, PASS or FAIL:
    GATE2T_ASL0_R1_VERDICT: PASS
FAIL if there is at least one BLOCKER or MAJOR under the criterion above.
