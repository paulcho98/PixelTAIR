You are the Gate 2 reviewer for the TRAINING part (PART T), round 2: a CONFIRMATION pass on
the change set that answers your round-1 findings G2T-ASL0-01..04. It touches the runbook and
three files under tests/pixeltair/ only. You are read-only: do not modify files. Do not use
a GPU and do not load the 33 GB base model into a model. You may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.
Prefer targeted probes; the full CPU suite takes about 20 minutes.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1
(nothing committed). Contract: reports/pixeltair/spec_c1_localized_text.md.
OUT of scope, as in round 1: scripts/eval/, tests/pixeltair_eval/, and the GPU acceptance
script of the inference part (tests/pixeltair/gpu_conditioning.py, forward.py, and
checks.py apart from the reload functions).

Your round-1 answer: reports/pixeltair/gate2t_asl0_out_r1.md from line 9459 (FAIL on
G2T-ASL0-01 and -02 MAJOR, both in the training smoke; -03 and -04 MINOR; no production
defect; the rounding-noise diagnosis of the reload check confirmed; the change-set boundary
confirmed). The planner checked the findings and accepted all four; none was rebutted.

The change set, against the tree round 1 reviewed (a frozen copy, not edited since):
  diff -ruN /work/pixeltair_runs/frozen_r16c/tests/pixeltair tests/pixeltair
  diff -u   /work/pixeltair_runs/frozen_r16c/docs/PIXELTAIR.md docs/PIXELTAIR.md
The planner verified by recursive diff that exactly four files differ: docs/PIXELTAIR.md and
tests/pixeltair/gpu_training.py, mutations.py, test_trainer.py. scalesr/, scripts/ and
train.py are byte-identical to frozen_r10, every config to frozen_r16c, and checks.py,
recording.py, gpu_conditioning.py and forward.py are unchanged. The final tree is saved as
/work/pixeltair_runs/frozen_r17.

What it does, by the implementer's statement:
- G2T-ASL0-01: `smoke_config` hashes `train.init_weights` with `file_sha256` (the function
  `experiment` uses) and refuses anything but the released file, for every SA-Text cell,
  before the trainer starts (gpu_training.py:85, :296). A copy of the identical file stored
  elsewhere is accepted. CPU test: a moved copy and a changed file for all six SA-Text
  cells (test_trainer.py:808-817).
- G2T-ASL0-02: in `compare`, each of the three model loads has to end with exactly the LoRA
  and VES tensors of the EMA file (gpu_training.py:186-193, :202, :219); for `load_model`
  this is checked before the LoRA is merged (:226-232); exactly three checked loads are
  required (:233). The two share checks are unchanged. CPU test: the non-EMA checkpoint on
  either side, and a skipped load (test_trainer.py:626).
- G2T-ASL0-03: new regression (test_trainer.py:651): two words that give prompts of equal
  length give different LoRA gradients for asl0, the same word an identical one (3.5 % on
  the miniature against a limit of 0.01 %).
- G2T-ASL0-04: the runbook lists a1l0, a1l1, asl0 and a1position among the two-card cases
  (docs/PIXELTAIR.md:24-26, :39), says that other initial weights are refused (:40), and
  that for asl0 the smoke checks the added columns, not the sentence itself (:44).
- Four new mutations (mutations.py:460-464). No assert was removed or changed, by the
  implementer's statement; the existing override test runs with the miniature's hash
  standing in for the released one, and a separate assert checks the real constant.
- Left alone on purpose, as you noted it in round 1 without a finding: a text effect halved
  in bfloat16 only still passes the wide bfloat16 share limit.

Evidence from runs on the final tree (logs under /work/pixeltair_runs/logs/):
- CPU suite: 111 tests ok, exit 0 (cpu_suite_r17.log). Mutation sweep: 334 of 334 killed
  (mutations_r17.log).
- GPU smokes from frozen_r17, two 48 GB cards, one image per micro-batch: asl0 at 3 steps ok
  (bfloat16 share 0.997, float32 0.9986, text effect 0.0738; smoke_r17_asl0.log); a1l1 at 3
  steps ok (0.844 / 0.9998; smoke_r17_a1l1.log); asl0 started with another checkpoint as
  `train.init_weights` is refused before training with "is not the released LoRA", exit 1,
  no output folder (smoke_r17_asl0_wrong_init.log).

Pass criterion, unchanged from round 1 (including: a wrong result is one that the smoke
exists to catch, not every fault that could be injected). This is the confirmation round:
the planner will not open further rounds on the smoke for gaps of the kind "an injected
fault that the smoke does not see"; report such gaps as notes.

Do this:
A. Disposition of G2T-ASL0-01..04: RESOLVED, PARTLY or NOT RESOLVED, with file:line
   evidence. Repeat your own reproductions: the wrong `train.init_weights` file (round-1
   scenario), the step-10 against step-3 replay and the loader that returns the non-EMA
   checkpoint, the equal-length word substitution.
B. Confirm or refute that exactly the four stated files changed against frozen_r16c and
   that production code and configs are unchanged.
C. New defects introduced by this change set: can the new hash check or the new identity
   check reject a correct smoke (a moved copy of the released file, a relative or symlinked
   path, the hfaid cell, a resumed or repeated run), or accept what they are meant to
   refuse? Is anything that round 1's tree checked no longer checked?
D. Notes (MINOR), if any.

Output format: sections A-D with findings as id (G2T-ASL0-R2-nn), severity, file:line, what
is wrong, a concrete scenario, smallest fix; one line on what you checked and found correct
and what you could not verify without a GPU; then the LAST line exactly, without the
leading spaces, PASS or FAIL:
    GATE2T_ASL0_R2_VERDICT: PASS
FAIL if there is at least one BLOCKER or MAJOR under the criterion above.
