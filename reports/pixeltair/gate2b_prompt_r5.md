You are the Gate 2 reviewer for an evaluation harness. Round 4 returned PASS with five
minor findings. The implementer has fixed those five; this is a short CONFIRMATION pass
on that small change set only, so that the code that will run is the code that was
reviewed. You are read-only: do not modify files. Do not use a GPU. You may run CPU-only
probes (main environment /envs/scalesr, spotter environments
/envs/conda/TESTR_tair and abcnet_tair; set PYTHONDONTWRITEBYTECODE=1).

Repository: /work/ScaleSR, branch pixeltair-c1 (nothing committed).
The change set since the tree round 4 reviewed:
  diff -ru /scratch/snap_r4/scripts/eval scripts/eval
  diff -ru /scratch/snap_r4/tests/pixeltair_eval tests/pixeltair_eval
The implementer states that in scripts/eval only run_eval.py and preflight.py changed,
and in the tests test_harness.py, test_preflight.py and preflight_checks.py.

Round 4's findings (full text: reports/pixeltair/gate2b_out_r4.md from line 10111 to
the end) and the stated fixes:
  G2B-R4-01  interpreter found through a relative PATH entry -> returned as an absolute
             path; regression test with a relative PATH entry.
  G2B-R4-02  C0-only smoke over-restricted -> a C0-only smoke run with other measurable
             stages drops background and reports the omission; still refused when
             nothing else would be measured, and in production runs.
  G2B-R4-03  empty recognizer checkpoint -> refused in the early check.
  G2B-R4-04  digest options -> tested with `is not None`, syntax validated before the
             output folder is claimed, either digest refused in external mode inside
             the preflight as well as the driver.
  G2B-R4-05  provenance tests -> the released base-model digest is a literal in the
             test; the harness digest is computed independently in the test.

Also note one change outside the harness that it depends on: the oracle runner's hash
functions moved to scalesr/fingerprint.py, and scripts/oracle_text.py still exposes
`base_sha256`, `file_sha256` and `code_sha256`. Check only that the harness's use of
them still works.

Do three things:
1. For each of G2B-R4-01..05: RESOLVED or NOT RESOLVED, with file:line evidence.
2. Check that the change set contains nothing beyond those five fixes, and that it broke
   nothing: the three documented runs must still be accepted (the full oracle
   evaluation, the reduced-manifest smoke run, the `--external` reference check that
   reproduces TESTR 45.66 / 44.80 / 45.23).
3. Report any new defect introduced by the change set, with severity (BLOCKER, MAJOR or
   MINOR as in earlier rounds, under the same operating assumptions: one operator
   following the documented workflow who may make ordinary mistakes; inputs not
   modified during a run; nobody hand-edits result files), file:line, a concrete
   scenario and the smallest fix. Do not re-review unchanged code.

The LAST line must be exactly one of the following, without the leading spaces:
    GATE2B_R5_VERDICT: PASS
    GATE2B_R5_VERDICT: FAIL
FAIL only if a finding of this pass is a BLOCKER or MAJOR.
