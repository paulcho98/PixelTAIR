You are the Gate 2 reviewer, round 11: a CONFIRMATION pass on one change set that answers
the findings your round 10 left open (G2A-R10-01..05) and the note of round 9
(G2A-R9-01). The change set touches tests, the GPU acceptance script and the runbook only;
no production file changed. You are read-only: do not modify files. Do not use a GPU and
do not load the 33 GB base model into a model. You may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.
The machine is under heavy load; the full CPU suite takes about 20 minutes, so prefer
targeted probes.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1
(nothing committed; new files are intent-to-add). Contract:
reports/pixeltair/spec_c1_localized_text.md. OUT of scope: scripts/eval/ and
tests/pixeltair_eval/ (passed, unchanged).

Your earlier findings: reports/pixeltair/gate2a_out_r10.md from line 10572
(G2A-R10-01..05, PART I FAIL, PART T PASS, no production finding) and
reports/pixeltair/gate2a_out_r9.md from line 3338 (G2A-R9-01, MINOR).

The change set, against the tree round 10 reviewed (a frozen copy, not edited since):
  diff -ruN /work/pixeltair_runs/frozen_r10/tests/pixeltair tests/pixeltair
  diff -u   /work/pixeltair_runs/frozen_r10/docs/PIXELTAIR.md docs/PIXELTAIR.md
The planner verified by recursive diff that exactly seven files differ: docs/PIXELTAIR.md
and, in tests/pixeltair/, checks.py, forward.py, gpu_conditioning.py, mutations.py,
test_prompt_device.py, test_trainer.py. scalesr/, scripts/, configs/, train.py and the
other test files are byte-identical to the frozen copy.

What it does, by the implementer's statement and the planner's reading of the diff:
- R10-01: the runbook runs `scripts/build_manifests.py` before `gpu_conditioning.py`
  (docs/PIXELTAIR.md:30).
- R10-02: `forward.select_device` makes the generator's GPU the current CUDA device. It is
  called in `gpu_conditioning.main` after the arguments are parsed and before any image or
  model is loaded, and in `forward.main`, so in both reference subprocesses. CPU test
  `test_generator_gpu_is_selected_first`; two mutations. Known: `--device cuda` without an
  index now stops in `torch.cuda.set_device` (before, it failed later in `busy_prompts`).
- R10-03: in bfloat16 the script runs the list `WORKING`: the five exact checks as before,
  plus `position`, `all_visible`, `explicit_attention` and `global_reference`, with the
  limits they had before round 10 (5 % of a vector; half of the effect). `position` was
  split: its exact parts (anchor (0, 0) is a no-op, `anchor_keys` equals the native key,
  the anchored bands of every layer bitwise) stay in `position` and run in both precisions;
  only the comparison with standalone encodings moved to the new `position_alone`, which is
  in SEMANTICS (float32 on the GPU, and the CPU suite). CPU test
  `test_working_precision_checks` runs exactly `WORKING` at 0.05 in both modes; the mutation
  "position lost in bfloat16 only" is your reproduction.
- R10-04: `Checks.real_batches` requires finite outputs before any statistic and, through a
  forward pre-hook on `model.slr`, that every image saw exactly the prompt tokens it should
  (the released prompt plus its own instances for bind; its own query for global_seq).
  `batch_control` (bfloat16) adds `check_effects`: for every image whose text changes some
  32-px cell by at least 0.15 (relative RMS against the output without text), the batched
  effect projected on the standalone effect in the 8 strongest cells has to be within
  (0.7, 1.3), and at least two images have to qualify. `batch_exact` (float32, new) compares
  every cell of every real image, batched against alone, at 1e-3, without text, with bind
  and with global_seq. CPU tests `test_batch_control` (your substitution example, broad
  noise, an exchanged effect, +inf / -inf / nan in an image without text, a hidden token,
  the float32 case) and `test_control_statistics`; two mutations.
  Stated limit: in bfloat16 an image whose text effect stays below 0.15 is covered by the
  token count and the pooled statistics only, and by `batch_exact` in float32.
- R10-05: `test_busy_prompts_compares_keys_and_values`: the mask is correct and one value
  of the last layer is off by 1e-3; `busy_prompts` has to fail. One mutation.
- R9-01: `check_every_setting` writes out the expected operational and relocatable sets and
  compares them exactly; a mutation that puts `train.seed` on the allowlist is killed.

Evidence from runs made after the change. The GPU runs used
/work/pixeltair_runs/frozen_r11, a copy of the repository taken after the
last edit (identical to it apart from reports/ and weights/; check with diff -rq).
All logs are under /work/pixeltair_runs/logs/.
- CPU suite: 102 tests ok, exit 0 (cpu_suite_r11.log). Mutation sweep: 275 of 275 killed,
  seven of them new (mutations_r11.log).
- Changed acceptance script on the released weights, two 48 GB GPUs
  (`CUDA_VISIBLE_DEVICES=6,7`), launched by /work/pixeltair_runs/acceptance_r11.sh:
  1. documented order, `--device cuda:0 --prompt-device cuda:1`: every check ok, exit 0
     (gpu_conditioning_r11.log). bfloat16: all_visible 0.0051 and explicit_attention 0.0057
     (limit 0.05), global_reference 0.203 (limit 0.5), batch_control bind median 0.00519
     against 0.00503 without text and p99 0.0293 against 0.0334, shares bind
     {2: 1.008, 4: 0.989, 5: 0.996}, shares global_seq for seven images 0.921 to 1.0.
     float32: position_alone 4.4e-6, batch_exact 1.3e-4 to 1.5e-4 (limit 1e-3), the others
     as in the run of the round-10 tree (gpu_conditioning_r10.log, every check ok).
  2. reversed, `--device cuda:1 --prompt-device cuda:0`, so the generator is on the GPU
     that is not current when the process starts (your R10-02 scenario):
     every check ok, exit 0, the same 52 lines with the same values as run 1
     (gpu_conditioning_r11_reversed.log).
- Margin of the 0.15 threshold of `check_effects`, from the outputs of the same eight
  images saved during the diagnosis (diagnosis/effect_margin.py on
  diagnosis/real_bfloat16.pt and real_float32.pt, under /work/pixeltair_runs/):
  largest cell effect per image, bfloat16, bind 0.070 0.056 0.515 0.041 0.458 0.301 0.021
  0.053 (three images above, none of the others within a factor of two); global_seq 0.248
  0.245 0.634 0.213 0.473 0.332 0.164 0.116. In float32 the same three and the same seven
  images are above 0.15.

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
A. Disposition of each of the six findings: RESOLVED, PARTLY or NOT RESOLVED, with
   file:line evidence. Repeat your own reproductions where you made one: the documented
   acceptance command sequence (R10-01); the bfloat16-only loss of anchoring (R10-03); the
   no-text result substituted for the bind result of sa_828454_crop_0 on the saved
   released-model outputs, and an isolated non-finite pixel (R10-04); the allowlist
   mutation (R9-01).
B. Confirm or refute that exactly the seven stated files changed and that the production
   code is byte-identical to the round-10 tree.
C. New defects in the changed acceptance code and its helpers. Can any changed or new
   check (`position`, `position_alone`, the bfloat16 `all_visible`, `explicit_attention`
   and `global_reference`, `real_batches` and its hook, `check_effects`, `batch_exact`,
   `select_device`) reject a correct implementation on the real model (limits against the
   measurements above; memory on two 48 GB cards with about 31 and 33 GB of float32
   weights; devices; the hook's reading of `visible` against the call in
   scalesr/models/backbone.py:137), or accept a wrong result that the round-10 version or
   the version before it would have rejected? Is anything that an earlier version checked
   no longer checked?
D. Test-coverage notes (MINOR), if any.

Label every finding with its part: PART I (inference and oracle, including
gpu_conditioning.py and its helpers) or PART T (training), or both.

Output format: sections A-D with findings as id (G2A-R11-nn), part, severity, file:line,
what is wrong, a concrete scenario, smallest fix; one line on what you checked and found
correct and what you could not verify without a GPU; then the LAST TWO lines exactly, in
this order and without the leading spaces, one of PASS or FAIL each:
    GATE2A_R11_PART_I_VERDICT: PASS
    GATE2A_R11_PART_T_VERDICT: PASS
A part FAILS if it has at least one BLOCKER or MAJOR under the criterion above.
