You are the Gate 2 reviewer for the image-quality scorer with the UniT definitions, round 2:
a SHORT CONFIRMATION of the change set that answers your round-1 findings G2-IQA-01..04.
You are read-only: do not modify files. Do not use a GPU. CPU probes with
`/envs/conda/dit4sr_env/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, scratch
under /tmp only, no downloads. Aim for ten minutes.

Your round-1 answer: /work/ScaleSR/reports/pixeltair/gate2_iqa_out_r1.md from
line 8437 (FAIL on G2-IQA-01 MAJOR in the acceptance checker; -02, -03, -04 MINOR; the scorer
and the evidence confirmed). The planner accepted all four. Contract and pass criterion as in
round 1 (reports/pixeltair/gate2_iqa_prompt_r1.md, spec_iqa_unit_definitions.md).

THE TREE UNDER REVIEW is the frozen copy /work/pixeltair_runs/frozen_r21c.
The change set against the tree round 1 reviewed:
  cd /work/pixeltair_runs
  diff -ruN --exclude=__pycache__ frozen_r21b/scripts/iqa frozen_r21c/scripts/iqa
  diff -ruN --exclude=__pycache__ frozen_r21b/tests/pixeltair_iqa frozen_r21c/tests/pixeltair_iqa
The planner verified that only these differ: scripts/iqa/unit_iqa.py and, under
tests/pixeltair_iqa/, compare_with_unit_records.py, test_unit_iqa.py and the new
test_compare_with_unit_records.py. Against frozen_r20 the tree still differs only by the two
new folders scripts/iqa/ and tests/pixeltair_iqa/.

What it does, by the implementer's statement:
- G2-IQA-01: the checker adds the four-decimal values in sorted record-file-name order with a
  running sum as DiT4SR/test/reaggregate_img_metrics.py does and compares the six-decimal
  results as text; it also requires that UniT's own records reproduce metric_reagg.csv that
  way; the 0.001 limit per image is exact decimal arithmetic without added tolerance, applied
  to the tool's UNROUNDED value (rounding first would turn a difference of 0.0010000005 into
  exactly 0.0010 and let your second counterexample pass). Your two counterexamples are
  regression tests (tests/pixeltair_iqa/test_compare_with_unit_records.py).
- G2-IQA-02: duplicate ids and a missing `mean` row are refused; the `mean` row must equal
  the full-precision average of the image rows.
- G2-IQA-03: unit_iqa.py refuses a restored image that is not an 8-bit RGB PNG, read from the
  file header (signature, bit depth and colour type) because PIL opens 16-bit RGB as mode
  "RGB" too; `.PNG` in any letter case counts when looking for images the manifest does not
  name. The clean image is still opened and converted as UniT does.
- G2-IQA-04: the clean fixtures differ from the restored ones and from each other, and the
  stub metric is not symmetric.
- Evidence: 27 CPU tests pass (logs/iqa_unit_cpu_tests.log under
  /work/pixeltair_runs/); the checker prints PASSED for both genuine score
  files (logs/iqa_unit_comparison_exact.log). No scoring was repeated: the full score files
  were made by the frozen_r21 version of the scorer, whose scoring computation is unchanged.

Do this:
A. Disposition of G2-IQA-01..04: RESOLVED, PARTLY or NOT RESOLVED, with file:line. Repeat
   your two counterexamples and the truncated-mean probe against the new checker.
B. New defects from this change set under the round-1 criterion. In particular: can the new
   header check refuse a valid 8-bit RGB PNG that scripts/oracle_text.py writes (interlaced,
   with ancillary chunks) or accept a file it should refuse; does it still accept all ten
   intended folders (the two manifests, the folders named in round 1); is the scoring
   computation of unit_iqa.py unchanged against frozen_r21 apart from the refusals and the
   provenance fields.
C. Notes, briefly.

Output format: sections A-C with findings as id (G2-IQA-R2-nn), severity, file:line, what is
wrong, a concrete scenario, smallest fix; one line on what you checked and found correct;
then the LAST line exactly, without the leading spaces, PASS or FAIL:
    GATE2_IQA_R2_VERDICT: PASS
FAIL if there is at least one BLOCKER or MAJOR under the round-1 criterion.
