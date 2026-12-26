You are the Gate 2 reviewer, round 10: a CONFIRMATION pass on one small change set that
fixes a defect found when the reviewed code first ran on real GPUs. You are read-only:
do not modify files. Do not use a GPU and do not load the 33 GB base model into a model.
You may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1
(nothing committed; new files are intent-to-add). Contract:
reports/pixeltair/spec_c1_localized_text.md. OUT of scope: scripts/eval/ and
tests/pixeltair_eval/ (passed, unchanged).

What happened. PART I (inference and oracle) passed in round 8 and PART T (training) in
round 9. The GPU acceptance script tests/pixeltair/gpu_conditioning.py was then run on
the released weights with the understanding branch on a second GPU
(`CUDA_VISIBLE_DEVICES=1,2 ... --device cuda:0 --prompt-device cuda:1`). Checks 1
(unmodified, bitwise) and 2 (zero instances, bitwise) and the mask/attention checks
passed; four checks failed (log: /work/pixeltair_runs/logs/gpu_conditioning.log).
The implementer diagnosed them on GPU (scripts and outputs in
/work/pixeltair_runs/diagnosis/), with these results:

1. A real defect. `native.create_block_causal_mask`
   (scalesr/third_party/sensenova_u1/modeling_qwen3.py:169, unmodified upstream) calls
   `torch.where(mask, torch.tensor(0.0), torch.tensor(-inf))` with two CPU scalar
   tensors. With torch 2.11.0+cu128 this is unreliable when `mask` is on a CUDA device
   that is not the current device. Evidence: (a) the planner's model-free reproduction
   /work/pixeltair_runs/diagnosis/verify_where2.py with
   CUDA_LAUNCH_BLOCKING=1: mask on the current GPU 0/100 wrong; mask on the other GPU:
   CUDA illegal-memory-access error on the first call; other GPU set as current 0/100
   wrong; built on CPU then moved 0/100 wrong; (b) the implementer's runs without
   blocking: 300 of 300 masks wrong on a non-current GPU, values such as 5.5e-43 instead
   of 0 and -inf; in the model, in float32, 60 of 60 prompt encodings wrong on the old
   code and 0 of 60 with the fix; the one large failure in the log (relative error
   0.593 in batch_invariance) matches a prompt encoded with a wrong mask (0.56-0.60).
   Exposure: any run with the understanding branch on a non-current GPU
   (`text.prompt_device`), or with `--device` not the current GPU; single-GPU runs and
   one process per GPU are not affected.
2. The other failures are bfloat16 rounding: independent_instances, causal_reference,
   position and the ~0.05 batch_invariance values fall to 4e-6..1.8e-4 in float32, and
   mathematically identical bfloat16 encodings of the released prompt already differ by
   up to 12.7-19.5% in one vector (median about 1%, 99th percentile 3-4%). On real
   SA-Text-test images, batched versus alone with bind gives median 0.52%, p99 2.9%,
   the same as the no-text control.

The change set (against the tree round 9 reviewed, saved read-only):
  diff -u  /scratch/snap_r10/scalesr/models/text.py scalesr/models/text.py
  diff -ruN /scratch/snap_r10/tests/pixeltair tests/pixeltair
  diff -u  /scratch/snap_r10/docs/PIXELTAIR.md docs/PIXELTAIR.md
The planner verified by recursive diff that exactly these differ:
scalesr/models/text.py (the only production file), docs/PIXELTAIR.md,
tests/pixeltair/checks.py, gpu_conditioning.py, mutations.py, and the new
tests/pixeltair/test_prompt_device.py; scripts/, configs/, train.py, the other test
files and scripts/eval are byte-identical.
What it does, by the implementer's statement:
- `encode_prompt` builds the causal mask from a CPU index and moves it to the prompt's
  device; every understanding-branch forward (`encode_prompt`, `encode_branches`) runs
  with its own device as the current CUDA device (`current_device`); `checked_mask`
  raises unless the additive mask is exactly the causal pattern (0 where a token may
  look, -inf elsewhere).
- Acceptance: the rounding-limited comparisons now run in float32 on the real model
  (limits 1e-4 per vector, 1e-3 per cell; measured about 1e-5 and 1.8e-4), with the
  understanding branch on a second GPU; in bfloat16 a control-relative check on 8 real
  SA-Text-test images (`batch_control`: median and p99 with text at most 2x the no-text
  control of the same run; measured at most about 1.1x); a two-GPU regression check
  (`busy_prompts`) that repeats the sequence that failed 60 of 60 times; CPU tests for
  the CPU index, the device context and the mask check; six new mutations (268 total,
  all killed in the implementer's run). `--tolerance` was removed and
  `--prompt-device` defaults to cuda:1 in gpu_conditioning.py.
- The implementer reports bitwise equality on the CPU miniature model against 722e4d1
  (inference at 512 and 640, two hfaid training steps) and against the tree before
  this change (training of A0L0, A1L1 with position, global_seq with OCR, all 46 saved
  tensors; inference with mode none, branch + bind, global_seq).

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
You cannot run GPUs, so two-GPU behaviour has to be judged by reading the code and from
the evidence above; say explicitly what you could and could not verify.

Do this:
A. Is the production fix correct and sufficient? Check: the mask handed to the model is
   the same tensor values as before on a single device; `checked_mask` accepts every
   legitimate mask the code builds (base prompt, global_seq prompts of different
   lengths, instance branches with padding and a prefix slice, both slots) and cannot
   raise on a correct run; `current_device` restores the previous device, also on an
   exception, and does not change numerics; nothing else in the production code still
   performs the unsafe operation or another operation of the same kind (a CPU scalar
   tensor combined with a tensor on a possibly non-current CUDA device) on the
   understanding path or the generator path, in inference or training. Confirm or
   refute the bitwise-equality claims on the CPU miniature model.
B. Confirm or refute that exactly the stated files changed.
C. Review the changed acceptance code: can the float32 checks, `batch_control` or
   `busy_prompts` reject a correct implementation on the real model (limits, memory on
   two 48 GB cards: about 31 and 33 GB of float32 weights, shapes, devices), or accept
   a wrong result (in particular: would a corrupted prompt mask, a lost mask, lost
   binding or a wrong anchor still be caught)? Is anything that the previous version
   checked no longer checked?
D. Test-coverage notes (MINOR), if any.

Label every finding with its part: PART I (inference and oracle, including
gpu_conditioning.py and its helpers) or PART T (training), or both.

Output format: sections A-D with findings as id (G2A-R10-nn), part, severity, file:line,
what is wrong, a concrete scenario, smallest fix; one line on what you checked and found
correct and what you could not verify without a GPU; then the LAST TWO lines exactly, in
this order and without the leading spaces, one of PASS or FAIL each:
    GATE2A_R10_PART_I_VERDICT: PASS
    GATE2A_R10_PART_T_VERDICT: PASS
A part FAILS if it has at least one BLOCKER or MAJOR under the criterion above.
