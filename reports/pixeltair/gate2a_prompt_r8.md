You are the Gate 2 reviewer, round 8: a CONFIRMATION pass on a small tests-only change
set, done BEFORE any of the code is run on a GPU. You are read-only: do not modify
files. Do not use a GPU and do not load the 33 GB base model into a model. You may run
CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1
(nothing committed; new files are intent-to-add). Contract:
reports/pixeltair/spec_c1_localized_text.md. OUT of scope: scripts/eval/ and
tests/pixeltair_eval/ (that review has passed).

State of the review. Round 7 (full text: reports/pixeltair/gate2a_out_r7.md from line
15331 to the end) confirmed that the production code is frozen and reported NO defect
in the production code of either part. Both parts failed on one major each, both in the
GPU acceptance scripts, plus two minors:
  G2A-R7-01 MAJOR (part I)  `close_images` averaged a spatial dimension for unbatched
        images -> stated fix: `.mean(-3)` after pooling, for one image or a batch, each
        image's error relative to its own RMS; regression cases for a one-pixel shift
        in one cell, a uniform error in one cell and a one-channel error down a column,
        unbatched, as a batch of one and in a batch of two. The implementer reports
        `close_images` has a single caller (`Checks.batch_invariance`, also reached
        from gpu_conditioning.py) and lists every other error helper it checked.
  G2A-R7-02 MAJOR (part T)  the training smoke labelled a run with the requested cell
        after intervention overrides -> stated fix: `check_definition` compares the
        final configuration with an independent table of what each `--cell` means (text
        mode, visibility, position, slot, both OCR weights, data kind, initial weights)
        before any model is loaded; operational overrides stay allowed.
  G2A-R7-03 MINOR  -> the eligibility diagnostic requires positive integer limits and
        prints the actual sample size.
  G2A-R7-04 MINOR (coverage note)  -> optimizer moments, scheduler states and EMA are
        compared exactly right after `load_checkpoint`.
Five mutations were added to tests/pixeltair/mutations.py (262 in total, all killed in
the implementer's run).

The change set since the tree round 7 reviewed
(/scratch/snap_r8):
  diff -ruN /scratch/snap_r8/tests/pixeltair tests/pixeltair
The planner verified by recursive diff that scalesr/, scripts/, configs/, docs/,
train.py and pyproject.toml are byte-identical to that tree, and that seven files under
tests/pixeltair/ changed (checks.py, gpu_ocr.py, gpu_training.py, mutations.py,
test_conditioning.py, test_data.py, test_trainer.py).

Pass criterion, unchanged from round 7 (ruling of the project owner's planner):
- A defect in the production code that would make numbers wrong, make a documented run
  fail, or break the amended spec under honest use is BLOCKER or MAJOR.
- A gap in the TESTS is MAJOR only if you could NOT verify that the current
  implementation is correct for that behaviour; otherwise report it as MINOR under
  "Test-coverage notes".
- A defect in the GPU acceptance scripts (tests/pixeltair/gpu_*.py and the helpers they
  use) that would make a correct implementation fail, or would let a wrong RESULT pass
  on the real model, is MAJOR.
- Operating assumptions unchanged (one operator following docs/PIXELTAIR.md who may
  make ordinary mistakes; inputs not modified during a run; no hand-edited result or
  checkpoint files).

Do this, and no more:
A. For each of G2A-R7-01..04: RESOLVED or NOT RESOLVED, with file:line evidence.
   Re-run your round-7 reproductions (the three controlled output differences; the two
   override examples).
B. Confirm or refute that nothing outside tests/pixeltair/ changed.
C. Review the change set itself for new defects: in particular whether the changed
   acceptance helpers can now reject a correct implementation or accept a wrong result
   on the real model's output shapes (512x512 single images in bfloat16-derived float
   outputs), and whether `check_definition` refuses any documented smoke invocation in
   docs/PIXELTAIR.md. Do not re-review unchanged production code.
D. Test-coverage notes (MINOR), if any.

Label every finding with its part: PART I (inference and oracle: what the training-free
oracle executes, including tests/pixeltair/gpu_conditioning.py and its helpers) or
PART T (training: trainer, resume, data, OCR loss, configs, gpu_training.py, gpu_ocr.py,
gpu_dinov3.py), or both.

Output format: sections A-D with findings as id (G2A-R8-nn), part, severity, file:line,
what is wrong, a concrete scenario, smallest fix; one line on what you checked and found
correct; then the LAST TWO lines exactly, in this order and without the leading spaces,
one of PASS or FAIL each:
    GATE2A_R8_PART_I_VERDICT: PASS
    GATE2A_R8_PART_T_VERDICT: PASS
A part FAILS if it has at least one BLOCKER or MAJOR under the criterion above.
