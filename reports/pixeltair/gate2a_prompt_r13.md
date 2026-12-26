You are the Gate 2 reviewer, round 13: a CONFIRMATION pass on the change set that answers
your round-12 findings G2A-R12-01..03. It touches five files under tests/pixeltair/ only;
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

Your round-12 answer: reports/pixeltair/gate2a_out_r12.md from line 7938 (PART I FAIL on
G2A-R12-01 and -02 MAJOR, G2A-R12-03 MINOR; PART T PASS; no production finding;
G2A-R11-02..06 RESOLVED; G2A-R11-01, G2A-R10-03 and G2A-R10-04 PARTLY). The planner checked
the three findings against the data and accepted all three; none was rebutted.

The change set, against the tree round 12 reviewed (a frozen copy, not edited since):
  diff -ruN /work/pixeltair_runs/frozen_r12b/tests/pixeltair tests/pixeltair
The planner verified by recursive diff that exactly five files differ, all in
tests/pixeltair/: checks.py, gpu_conditioning.py, mutations.py, test_conditioning.py,
test_prompt_device.py. docs/, scalesr/, scripts/, configs/, train.py and the other test
files are byte-identical to frozen_r12b, and the production code to frozen_r10. The final
tree is also saved as /work/pixeltair_runs/frozen_r13b.

What it does, by the implementer's statement and the planner's reading of the diff:
- R12-01: `check_effects` measures from both sides (checks.py:86-109): an image counts when
  its text has a clear effect alone OR in the pair, and the share further from 1 counts.
  On the saved outputs, image 6 (sa_829003_crop_1) with its global_seq text lost alone
  (16.43 %) now has share 0.0 and is rejected. CPU regression with a synthetic 17 % effect
  lost in bind, in global_seq or in both.
- R12-02: `batch_invariance` requires every sample with text to differ bitwise from the
  no-text output of the same batch, in the batch and alone (`check_differs`,
  checks.py:119-126, :820-835). The 0.15 tolerance is unchanged. Your inference-only
  fallback is a mutation.
- R12-03: the test asserts the 0.2 limit and has a 25 % single-cell fault confined to
  global_seq, in the pair and alone.
- Beyond the three findings the planner asked for an audit of the whole class you have
  been probing (the text is silently lost in bfloat16, for one batch composition, in one
  mode), and the implementer added:
  * every forward made through `Checks.run` is watched (`watched`, checks.py:389-421):
    each sample has to see exactly its own text tokens, and the attention of every layer
    has to receive exactly the keys, values and mask the module was given. Exact, in the
    mode of the run, independent of the size of the effect. Not in `busy_prompts` (it would
    drain the GPU queue) and not above 512x512 (attention is split into windows there).
  * a new check `encodings` (checks.py:513-553, in SEMANTICS and in the bfloat16 list):
    the keys and values of every sample's text against the plain sequence it stands for,
    for one sample, a batch and a mixed batch, and for the real images alone and in pairs
    (through `real_batches`). Limits: 0.5 of a vector in bfloat16 (measured 0.101 synthetic,
    0.089 real bind; a lost text gives 1.0), 1e-4 in float32 (measured 9.9e-6).
  * real images have to differ bitwise from their no-text output, alone and in pairs.
  * `explicit_attention` also covers one sample and a mixed batch.
  * in test_conditioning.py the watching is switched off for the older fault tests, so
    that each check still has to find its fault itself.
  * 12 new mutations.
  The audit: 60 injected losses on the miniature in bfloat16 ({bind, global_seq} x {plain
  fallback, text hidden, text zeroed} x {one sample, mixed batch, pairs, all batches,
  always} x {inference, training}); each is rejected by at least one check, most by two
  or more (logs audit_r13_inference.log, audit_r13_training.log; a shorter version is a
  permanent test, test_prompt_device.py:370).
- Limits the implementer states as still open in bfloat16:
  1. Weak effects: for bind images 0, 1, 3, 6, 7 (0.021 to 0.070) and global_seq image 7
     (0.116) the text effect is below the 0.15 threshold. A loss that happens after the
     attention, or that is not bitwise the no-text output, would pass the output checks
     there; float32 `batch_exact` sees it only if it is not confined to bfloat16 and
     differs between alone and batch.
  2. The attention arithmetic itself is checked on synthetic inputs only.
  3. A general fault inside `encode_prompt` is not seen by the global_seq reference of
     `encodings`, which uses the same function (it would change the released prompt too).
  4. Outputs above 512x512 are not watched.

Evidence from runs made after the change. All logs are under
/work/pixeltair_runs/logs/.
- CPU suite on the final tree: 105 tests ok, exit 0 (cpu_suite_r13.log). Mutation sweep on
  the final tree: 295 of 295 killed (mutations_r13.log).
- GPU acceptance on the released weights, two 48 GB GPUs (`CUDA_VISIBLE_DEVICES=6,7`), from
  frozen_r13b, the final tree (launcher
  /work/pixeltair_runs/diagnosis/acceptance_r13b.sh):
  `--device cuda:0 --prompt-device cuda:1` and `--device cuda:1 --prompt-device cuda:0`:
  58 checks ok each, exit 0, identical values (gpu_conditioning_r13.log,
  gpu_conditioning_r13_reversed.log). bfloat16: encodings 0.101 (limit 0.5), real bind
  encodings 0.089, batch_invariance 0.0589 (limit 0.15), largest cell of real pairs 0.0604
  without text, 0.0595 bind, 0.0922 global_seq (limit 0.2), shares bind 0.988 to 0.996 and
  global_seq 0.921 to 1.0 (limits 0.7 to 1.3). float32: encodings 9.9e-6 (limit 1e-4), the
  others as in round 12. An earlier run from a superseded copy is kept with `_first` in
  its name.
- Replays of `batch_control` on the saved standalone outputs with noise shaped like the
  measured pair errors: /work/pixeltair_runs/diagnosis/replay_r13.py <tree>.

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
A. Disposition of G2A-R12-01..03 and of the three findings you had left at PARTLY
   (G2A-R11-01, G2A-R10-03, G2A-R10-04): RESOLVED, PARTLY or NOT RESOLVED, with file:line
   evidence. Repeat your own reproductions: the standalone global_seq loss of
   sa_829003_crop_1 (R12-01), the inference-only bfloat16 fallback in `SLR.forward` on the
   miniature and on the saved released-model tensors (R12-02), and the two mutations of
   R12-03.
B. Confirm or refute that exactly the five stated files changed against frozen_r12b and
   that the production code is byte-identical to frozen_r10.
C. New defects in the changed acceptance code and its helpers. Can a changed or new check
   (`watched` and its patch of `joint_attention`, `encodings`, `check_differs`, the
   two-sided `check_effects`, the wider `explicit_attention`) reject a correct
   implementation on the real model (limits against the measurements above; training mode
   with gradient checkpointing; position; both slots; devices), or accept a wrong result
   that an earlier version would have rejected? Is anything that an earlier version
   checked no longer checked? Does the watching leave the model as it found it, also after
   a failed check?
   For every finding in this section, say which of these it is:
   (i) a correct implementation is rejected; (ii) something an earlier version checked is
   no longer checked; (iii) a wrong result that no check of the script would see in either
   precision; (iv) a wrong result that the script misses only if the fault is confined to
   one precision, one mode or one batch composition. For (iv), say whether the four stated
   limits above already cover it.
D. Test-coverage notes (MINOR), if any.

Label every finding with its part: PART I (inference and oracle, including
gpu_conditioning.py and its helpers) or PART T (training), or both.

Output format: sections A-D with findings as id (G2A-R13-nn), part, severity, file:line,
what is wrong, a concrete scenario, smallest fix; one line on what you checked and found
correct and what you could not verify without a GPU; then the LAST TWO lines exactly, in
this order and without the leading spaces, one of PASS or FAIL each:
    GATE2A_R13_PART_I_VERDICT: PASS
    GATE2A_R13_PART_T_VERDICT: PASS
A part FAILS if it has at least one BLOCKER or MAJOR under the criterion above.
