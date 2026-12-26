You are the Gate 2 reviewer, round 12: a CONFIRMATION pass on the change set that answers
your round-11 findings G2A-R11-01..06. It touches five files under tests/pixeltair/ only;
no production file and no document changed. You are read-only: do not modify files. Do not
use a GPU and do not load the 33 GB base model into a model. You may run CPU-only probes
with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.
The machine is under heavy load; the full CPU suite takes about 20 minutes, so prefer
targeted probes.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1
(nothing committed; new files are intent-to-add). Contract:
reports/pixeltair/spec_c1_localized_text.md. OUT of scope: scripts/eval/ and
tests/pixeltair_eval/ (passed, unchanged).

Your round-11 answer: reports/pixeltair/gate2a_out_r11.md from line 7993 (PART I FAIL on
G2A-R11-01..04 MAJOR, R11-05..06 MINOR; PART T PASS; no production finding; G2A-R10-01,
-02, -05 and G2A-R9-01 RESOLVED). The planner checked all six findings and accepted all
six; none was rebutted. On G2A-R11-04 the planner's round-11 prompt was wrong and you were
right: a bare `--device cuda` worked before.

The change set, against the tree round 11 reviewed (a frozen copy, not edited since):
  diff -ruN /work/pixeltair_runs/frozen_r11/tests/pixeltair tests/pixeltair
The planner verified by recursive diff that exactly five files differ, all in
tests/pixeltair/: checks.py, forward.py, gpu_conditioning.py, mutations.py,
test_prompt_device.py. docs/, scalesr/, scripts/, configs/, train.py and the other test
files are byte-identical to frozen_r11, and the production code to frozen_r10. The final
tree is also saved as /work/pixeltair_runs/frozen_r12b.

What it does, by the implementer's statement and the planner's reading of the diff:
- R11-01: `batch_control` (bfloat16, real images alone against pairs) now also limits the
  largest cell error, for the control without text, bind and global_seq, with
  `CELL_LIMIT = 0.2` (checks.py:78-81, :754-768). The pooled statistics and the projection
  stay. Calibration: pairs on the released weights give 0.0604 without text, 0.0595 with
  bind and 0.0922 with global_seq; batches of four reached 0.168 by rounding alone
  (diagnosis/final_bf16.log:21-29), which is why the limit is for pairs; your five
  replayed faults are 0.273 to 0.632. The implementer replayed those five through the real
  `batch_control` on the saved standalone outputs (the paired outputs were not saved; they
  are stood in for by the standalone outputs plus 0.52 % Gaussian noise): all five rejected
  on the cell limit, the clean case accepted
  (/work/pixeltair_runs/diagnosis/replay_r11.py <tree>). CPU regression
  `test_batch_control_checks_single_cells`: standalone result without its text, one wrong
  cell with and without text, the other mode's result. `test_batch_control` was tightened
  so that the per-image projection and the finite check are each needed on their own (an
  effect of 17 %, below the cell limit; the message of the non-finite case).
  Stated limit: where the text changes no cell by more than rounding (five of the eight
  images for bind, 0.02 to 0.07), a lost text does not show in the outputs in bfloat16;
  the visible-token counts and the exact key and value checks cover those, and
  `batch_exact` in float32.
- R11-02: `position` compares values and temporal key bands exactly, before and after
  anchoring, for every `moved_batch` case, and makes the exact spatial comparison for one
  standalone instance with the anchor (1, 2) (checks.py:649-668). The cross-batch vector
  comparison stays in float32 (`position_alone`).
- R11-03: `batch_invariance` runs in bfloat16 again, with its own cell tolerance
  `CELLS = 0.15` (gpu_conditioning.py:27-32, :71). Measured 0.0589 on the released weights
  over repeated runs (0.0766 without text in an earlier measurement); a sample that loses
  its global_seq text is at 0.247 and 0.314 in your replay.
- R11-04: `forward.resolve_device` turns a CUDA device without an index into the current
  index. `gpu_conditioning.main` resolves both devices before it compares them and before
  the generator's GPU is selected; `select_device` uses it too. The CPU regression
  `test_generator_gpu_is_selected_first` covers eight spellings, two of which have to be
  refused because both names mean the same GPU.
- R11-05: `test_busy_prompts_compares_keys_and_values` corrupts a key and a value
  separately. R11-06: `test_working_precision_checks` writes out the required bfloat16
  check set and the two limits.
- Eight new mutations in mutations.py, at least one per finding.

Evidence from runs made after the change. All logs are under
/work/pixeltair_runs/logs/.
- CPU suite on the final tree: 103 tests ok, exit 0 (cpu_suite_r12.log). Mutation sweep on
  the final tree: 283 of 283 killed (mutations_r12.log). In a first sweep two round-10
  mutations survived because the new cell limit also caught the faults they were tested
  with; that led to the tightened `test_batch_control` (logs kept with the suffix _first).
- GPU acceptance on the released weights, two 48 GB GPUs (`CUDA_VISIBLE_DEVICES=6,7`):
  1. `--device cuda:0 --prompt-device cuda:1` and
  2. `--device cuda:1 --prompt-device cuda:0`: 54 checks ok each, exit 0, identical values
     (gpu_conditioning_r12.log, gpu_conditioning_r12_reversed.log). These two ran from
     /work/pixeltair_runs/frozen_r12, which differs from the final tree in
     test_prompt_device.py only, a file the acceptance script does not load.
     bfloat16: batch_invariance 0.0589 (limit 0.15); batch_control largest cell 0.0604
     without text, 0.0595 bind, 0.0922 global_seq (limit 0.2); the other values as in
     round 11.
  3. `--device cuda --prompt-device cuda:1` from frozen_r12b, the final tree:
     54 checks ok, exit 0, the same values as runs 1 and 2 (gpu_conditioning_r12b_bare.log).

Pass criterion, unchanged (ruling of the project owner's planner):
- A defect in the production code that would make numbers wrong, make a documented run
  fail, or break the amended spec under honest use is BLOCKER or MAJOR.
- A gap in the TESTS is MAJOR only if you could NOT verify that the current
  implementation is correct for that behaviour; otherwise MINOR under
  "Test-coverage notes".
- A defect in the GPU acceptance scripts (tests/pixeltair/gpu_*.py and their helpers)
  that would make a correct implementation fail, or would let a wrong RESULT pass on
  the real model, is MAJOR.
- Operating assumptions unchanged (one operator following docs/PIXELTAIR.md who may
  make ordinary mistakes; inputs not modified during a run; no hand-edited result or
  checkpoint files).
You cannot run GPUs, so GPU behaviour has to be judged by reading the code and from the
logs above; say explicitly what you could and could not verify.

Do this:
A. Disposition of G2A-R11-01..06 and of the two findings you had left at PARTLY
   (G2A-R10-03, G2A-R10-04): RESOLVED, PARTLY or NOT RESOLVED, with file:line evidence.
   Repeat your own reproductions: the five replayed faults of R11-01, the two mutations of
   R11-02, the bfloat16 global_seq fallback of R11-03, the unindexed device of R11-04, the
   key-only comparison of R11-05, the removed check of R11-06.
B. Confirm or refute that exactly the five stated files changed against frozen_r11 and
   that the production code is byte-identical to frozen_r10.
C. New defects in the changed acceptance code and its helpers: can a changed or new check
   (the cell limit in `batch_control`, the exact comparisons in `position`, bfloat16
   `batch_invariance` at 0.15, `resolve_device`) reject a correct implementation on the
   real model (limits against the measurements above; devices), or accept a wrong result
   that an earlier version would have rejected? Is anything that an earlier version
   checked no longer checked?
D. Test-coverage notes (MINOR), if any.

Label every finding with its part: PART I (inference and oracle, including
gpu_conditioning.py and its helpers) or PART T (training), or both.

Output format: sections A-D with findings as id (G2A-R12-nn), part, severity, file:line,
what is wrong, a concrete scenario, smallest fix; one line on what you checked and found
correct and what you could not verify without a GPU; then the LAST TWO lines exactly, in
this order and without the leading spaces, one of PASS or FAIL each:
    GATE2A_R12_PART_I_VERDICT: PASS
    GATE2A_R12_PART_T_VERDICT: PASS
A part FAILS if it has at least one BLOCKER or MAJOR under the criterion above.
