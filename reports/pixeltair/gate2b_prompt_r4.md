You are the Gate 2 reviewer, round 4: a full adversarial code review of an evaluation
harness, done BEFORE any of it is run on a GPU. Its output is the scientific result of an
experiment, so a silent scoring defect is worse than a crash. You are read-only: do not
modify files. Do not use a GPU. You may run CPU-only probes; the spotter environments
are /envs/conda/TESTR_tair and /envs/conda/abcnet_tair,
the main one is /envs/scalesr (set PYTHONDONTWRITEBYTECODE=1).

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add:
  git diff 722e4d1 -- scripts/eval tests/pixeltair_eval
What changed since round 3 (the tree round 3 reviewed is saved read-only):
  diff -ru /scratch/snap_r3/scripts/eval scripts/eval
  diff -ru /scratch/snap_r3/tests/pixeltair_eval tests/pixeltair_eval
The contract is reports/pixeltair/spec_c1_localized_text.md: the manifest schema in the
header, "Scoring" in section 4.4, and section 5 (cells, effects, metrics).
Interfaces it depends on (reviewed separately; read them only to check correct use):
scalesr/losses/ocr.py, scripts/build_manifests.py, scripts/oracle_text.py.
Existing evaluation code the harness wraps (read-only): /work/TAIR_eval.
Reference: /collaborator/Agent/results/scalesr_realtext_v1 (saved TESTR
predictions under ocr/scalesr4; precision 45.66, recall 44.80, F1 45.23).

Round 3 (full text: reports/pixeltair/gate2b_out_r3.md from line 11445 to the end)
found every earlier item resolved except one major, plus six minors. The implementer's
stated disposition:
  G2B-R3-01 MAJOR  base model not pinned -> FIXED: `run.base_model_sha256` must equal
        8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969 (verified by
        the planner by hashing the local folder with the runner's `base_sha256`);
        another digest only through `--base-model-sha256`, flagged in the report header.
  G2B-R3-02 MINOR  older runner code unnoticed -> FIXED: recorded `code_sha256`
        compared with the current one; a difference warns in the preflight and in the
        report header, without stopping.
  G2B-R3-03 MINOR  report tests missed wrong formulas -> FIXED: asymmetric fixture and
        numerical assertions on named precision/recall/F1 rows in both CSV files.
  G2B-R3-04 MINOR  interpreter/checkpoint errors late -> FIXED: resolved and checked
        before the output folder is claimed.
  G2B-R3-05 MINOR  background-only smoke with nothing to compare -> FIXED: refused.
  G2B-R3-06 MINOR  run cell list loosely validated -> FIXED.
  G2B-R3-07 MINOR  harness identity not recorded -> FIXED: digest over scripts/eval/*.py
        in the experiment file and report header.
Also changed: the header shows the recorded weights and base-model paths and whether
each is the released one; `--base-model-sha256` is refused together with `--external`;
smoke runs need the pinned base model or an explicit digest too.

Operating assumptions for judging severity (unchanged from round 3): one operator who
follows the documented workflow and may make ordinary mistakes (reusing a folder,
pointing at the wrong manifest, level, weights or prediction folder, rerunning after
editing code). Input files are not modified by another process while an evaluation is
running, and nobody hand-crafts or hand-edits result files. A defect that can only
occur by violating these assumptions is MINOR at most. A defect in the numbers under
honest use remains BLOCKER or MAJOR.

Part A. For each of G2B-R3-01..07: RESOLVED or NOT RESOLVED, with file:line evidence.

Part B. Review what changed since round 3 adversarially and re-check that nothing in the
scoring, crop, background, bootstrap or driver code was broken by it, including that the
three documented runs are accepted (the full oracle evaluation, the reduced-manifest
smoke run, the `--external` reference check). Do not re-report resolved findings.

Output format:
- Part A: seven lines.
- Part B findings, most severe first. For each: id (G2B-R4-01, ...), severity (BLOCKER,
  MAJOR or MINOR as defined in earlier rounds, under the operating assumptions),
  file:line, what is wrong, a concrete scenario, and the smallest fix.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2B_R4_VERDICT: PASS
    GATE2B_R4_VERDICT: FAIL
  FAIL if an open BLOCKER or MAJOR is NOT RESOLVED or there is at least one new BLOCKER
  or MAJOR finding.
