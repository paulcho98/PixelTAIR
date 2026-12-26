You are the Gate 2 reviewer, round 7: an adversarial code review of an implementation,
done BEFORE any of it is run on a GPU. The code will produce scientific numbers, so a
silent defect is worse than a crash. You are read-only: do not modify files. Do not use a
GPU and do not load the 33 GB base model into a model (hashing files is fine). You may
run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add, so this shows everything:
  git diff 722e4d1 -- scalesr configs scripts/build_manifests.py scripts/oracle_text.py \
      scripts/convert_dinov3_timm.py tests/pixeltair docs pyproject.toml train.py
The contract is the spec: reports/pixeltair/spec_c1_localized_text.md (sections 3-6, with
two amendments marked "Amended after Gate 2 round 1").
OUT of scope: scripts/eval/ and tests/pixeltair_eval/ (that review has passed).

State of the review. Round 6 (full text: reports/pixeltair/gate2a_out_r6.md from line
19053 to the end) found all earlier items resolved and reported six majors, stating
that all six were faults you injected and that "the current implementation handles
those cases correctly", plus one minor in a diagnostic script. It was the first round
with no defect in the production code.

What changed since round 6: a TESTS-ONLY fix round. The planner verified by recursive
diff against the tree round 6 reviewed
(/scratch/snap_r7) that scalesr/, scripts/, docs/,
train.py and pyproject.toml are byte-identical, and that in configs/ only one comment
changed (the anchor is now described as "the minimum row and minimum column of its
cells" in a1l0.yaml and a1l1.yaml). Everything else is under tests/pixeltair/:
  diff -ruN /scratch/snap_r7/tests/pixeltair tests/pixeltair
  diff -ru  /scratch/snap_r7/configs configs
The implementer's stated dispositions: G2A-R6-01..06 each got the test you asked for
(Real-Text polygon conversion; pinned ordered PARSeq vocabulary; slanted-polygon anchor;
per-sample annotations in training batches; bent-strip crop; reading order with
conflicting first vertices and a tie-break), G2A-R6-07 fixed, and the six injected
faults plus three related ones were added to tests/pixeltair/mutations.py (257
mutations, all killed in the planner's and the implementer's runs).

Pass criterion for this round (ruling of the project owner's planner, who arbitrates
this gate; stated openly because it is narrower than the round-5/6 wording). The gate
certifies the code as it will be executed, which is now frozen. Therefore:
- A defect in the production code (anything under scalesr/, scripts/oracle_text.py,
  scripts/build_manifests.py, scripts/convert_dinov3_timm.py, configs/, train.py) that
  would make numbers wrong, make a documented run fail, or break the amended spec under
  honest use is BLOCKER or MAJOR, exactly as before. Hunt for these at full depth.
- A gap in the TESTS (a hypothetical fault the suite would not catch) is MAJOR only if
  you could NOT verify, by reading and CPU probing, that the current implementation is
  correct for that behaviour. If you verified the implementation is correct, report the
  gap as MINOR under a separate heading "Test-coverage notes". Such notes do not fail
  the gate; they will be handed to the implementer as follow-up.
- The GPU acceptance scripts (tests/pixeltair/gpu_*.py) are the exception: a defect in
  them that would make a correct implementation fail, or would let a wrong RESULT pass
  on the real model (as opposed to a hypothetical code mutation), is still MAJOR,
  because they are what runs next.
- Operating assumptions unchanged: one operator following docs/PIXELTAIR.md who may make
  ordinary mistakes; input files not modified by another process during a run; nobody
  hand-edits result or checkpoint files. Defects that need these violated are MINOR.
If you disagree with this criterion, say so in one paragraph before your findings, and
still give the verdicts under it; the disagreement will be put to the project owner.

Two verdicts, as in round 6:
  PART I (inference and oracle): scalesr/instances.py, scalesr/models/text.py,
    attention.py, slr.py, backbone.py, full.py, scalesr/pipeline.py,
    scalesr/fingerprint.py, scripts/oracle_text.py, scripts/build_manifests.py,
    tests/pixeltair/gpu_conditioning.py. This is what the training-free oracle
    executes: released weights, one image at a time, nine cells.
  PART T (training): scalesr/trainer.py, checkpoint.py, experiment.py, config.py,
    models/training.py, data/satext.py, losses/ocr.py, losses/objectives.py,
    third_party/parseq, configs/pixeltair, scripts/convert_dinov3_timm.py,
    tests/pixeltair/gpu_training.py, gpu_ocr.py, gpu_dinov3.py.
Label every finding with its part (I, T or both).

Do this:
A. For each of G2A-R6-01..07: RESOLVED or NOT RESOLVED, with file:line evidence.
B. Confirm or refute the planner's statement that the production code is unchanged
   since round 6.
C. One more full-depth pass over the production code of both parts for defects under
   honest use, and over the GPU acceptance scripts for the two kinds of defect named
   above. State explicitly, per part, whether you found any defect in production code.
D. Test-coverage notes (MINOR), if any.

Output format:
- Sections A, B, C (findings with id G2A-R7-nn, part, severity, file:line, what is
  wrong, a concrete scenario, smallest fix), D.
- One line: what you checked and found correct.
- The LAST TWO lines must be exactly, in this order and without the leading spaces, one
  of PASS or FAIL each:
    GATE2A_R7_PART_I_VERDICT: PASS
    GATE2A_R7_PART_T_VERDICT: PASS
  A part FAILS if it has at least one BLOCKER or MAJOR under the criterion above.
