You are the Gate 2 reviewer, round 2: a full adversarial code review of an evaluation
harness, done BEFORE any of it is run on a GPU. Its output is the scientific result of an
experiment, so a silent scoring defect is worse than a crash. You are read-only: do not
modify files. Do not use a GPU. You may run CPU-only probes; the spotter environments
are /envs/conda/TESTR_tair and /envs/conda/abcnet_tair,
the main one is /envs/scalesr (set PYTHONDONTWRITEBYTECODE=1).

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add:
  git diff 722e4d1 -- scripts/eval tests/pixeltair_eval
The contract is reports/pixeltair/spec_c1_localized_text.md: the manifest schema in the
header, "Scoring" in section 4.4, and section 5 (cells, effects, metrics).
Interfaces it depends on, written by another implementer and reviewed separately:
scalesr/losses/ocr.py (`rectified_crops`, `load_recognizer`), scripts/build_manifests.py,
scripts/oracle_text.py (`CELLS`, `cell_instances(cell, instances, seed, image_id) ->
(instances_used, shuffled, changed, fixed)`, and the per-image record `<id>.json` with
`id, cell, shuffled, changed, fixed, instances, text` and
`run: {manifest, manifest_sha256, base_model, weights, weights_sha256, code_sha256, seed}`).
Read those to check the harness uses them correctly; do not review them otherwise.
Existing evaluation code the harness wraps (read-only, must stay untouched):
/work/TAIR_eval/{TESTR,ABCNetv2}; ground truth under
/work/TAIR_eval/gt_data. Reference result:
/collaborator/Agent/results/scalesr_realtext_v1 (saved TESTR predictions under
ocr/scalesr4; summary: precision 45.66, recall 44.80, F1 45.23).

Round 1 (a previous reviewer session; full text in
reports/pixeltair/gate2b_out_r1.md, the block after the last line that is exactly
`codex`) reported these findings. The implementer says all are fixed:
  G2B-01 BLOCKER  effects stage combined results without checking their provenance.
  G2B-02 MAJOR    crop eligibility used `can_encode` on raw strings (dropped boxes with
                  spaces). Decision: score every instance that passes the text filter
                  (ASCII 32..126, length <= 25) and is non-empty after normalization.
  G2B-03 MAJOR    oracle records ignored. Claimed fix: a preflight (`preflight.py`) that
                  checks every record and recomputes the expected instances.
  G2B-04 MAJOR    manifest strings and polygon vertex order not enforced.
  G2B-05 MAJOR    resume fingerprints did not cover the inference implementation.
  G2B-06 MAJOR    shuffle report produced regardless of requested cells; stale file.
  G2B-07 MAJOR    background rows for the C0 contrasts missing. Decision: background
                  values are reported as direct comparisons of each cell with C0, in
                  their own table.
  G2B-08 MAJOR    LPIPS could silently disappear. Decision: required unless a smoke
                  flag is given, in which case the tables are marked incomplete.
  G2B-09 MAJOR    concurrent drivers on one output folder.
  G2B-10 MAJOR    ABCNet lexicon path could silently be empty.
  G2B-11..15 MINOR  PSNR cap convention; LPIPS leakage across the region border;
                  undefined intervals; ABCNet decoder depending on the folder name;
                  test gaps.
The implementer also reports changes you have not seen: `preflight.py` and
`experiment.json` (every stage now takes `--experiment` and `--cell`); `--smoke`
replaces `--allow-subset`; `--external` allows spot/score on images without oracle
records; C5's given strings now come from the preflight; a changed spotter stack
requires a new output folder; new report columns and `background.csv`.

Part A. For each of G2B-01..G2B-15: RESOLVED or NOT RESOLVED, with file:line evidence.
Re-run your round-1 trigger where you can.

Part B. Review the whole harness again with the same adversarial brief as round 1, with
particular attention to what changed (the preflight, the provenance checks, the new
flags, the eligibility rule, the background table). Look for, most important first:
wrong numbers without a crash; ways the new provenance checks can be bypassed or can
reject a legitimate run (for example a sharded oracle run, or the documented smoke
path); undeclared departures from the spec; tests that would pass if the code were
wrong; crashes or environment assumptions that would waste a run. Do not re-report a
round-1 finding that is resolved.

Output format:
- Part A: fifteen lines.
- Part B findings, most severe first. For each: id (G2B-R2-01, ...), severity (BLOCKER =
  numbers would be wrong or the run cannot work; MAJOR = likely wrong in a realistic
  case, or a spec requirement unmet; MINOR = everything else), file:line, what is wrong,
  a concrete scenario that triggers it, and the smallest fix.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2B_VERDICT: PASS
    GATE2B_VERDICT: FAIL
  FAIL if a round-1 BLOCKER or MAJOR is NOT RESOLVED or there is at least one new
  BLOCKER or MAJOR finding.
