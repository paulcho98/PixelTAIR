You are the Gate 2 reviewer, round 3: a full adversarial code review of an evaluation
harness, done BEFORE any of it is run on a GPU. Its output is the scientific result of an
experiment, so a silent scoring defect is worse than a crash. You are read-only: do not
modify files. Do not use a GPU. You may run CPU-only probes; the spotter environments
are /envs/conda/TESTR_tair and /envs/conda/abcnet_tair,
the main one is /envs/scalesr (set PYTHONDONTWRITEBYTECODE=1).

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add:
  git diff 722e4d1 -- scripts/eval tests/pixeltair_eval
What changed since round 2 (the tree round 2 reviewed is saved read-only):
  diff -ru /scratch/snap_r2/scripts/eval scripts/eval
  diff -ru /scratch/snap_r2/tests/pixeltair_eval tests/pixeltair_eval
The contract is reports/pixeltair/spec_c1_localized_text.md: the manifest schema in the
header, "Scoring" in section 4.4, and section 5 (cells, effects, metrics).
Interfaces it depends on (reviewed separately; read them only to check correct use):
scalesr/losses/ocr.py, scripts/build_manifests.py, and scripts/oracle_text.py, which now
runs all cells of one manifest in one invocation into a new or empty folder and writes
`OUT/run.json` (manifest, manifest_sha256, weights, weights_sha256, base_model,
base_model_sha256, code_sha256, seed, cells), `OUT/<cell>/<id>.png`, `OUT/<cell>/<id>.json`
(each embedding the same `run`), `OUT/<cell>/COMPLETE` and `OUT/COMPLETE`; `CELLS` and
`cell_instances(cell, instances, seed, image_id)` are importable.
Existing evaluation code the harness wraps (read-only): /work/TAIR_eval.
Reference: /collaborator/Agent/results/scalesr_realtext_v1 (saved TESTR
predictions under ocr/scalesr4; precision 45.66, recall 44.80, F1 45.23).

Round 2 (full text: reports/pixeltair/gate2b_out_r2.md from line 9324 to the end) left
these open; the implementer's stated disposition follows:
  DESIGN CHANGE (planner decision) covering G2B-01, G2B-05, G2B-R2-01, -02, -08, -09:
        no reuse across invocations. One driver invocation is one evaluation into a
        folder that must be new or empty; a random run id is created exclusively; every
        file handed between stages carries run id, stage, cell and spotter and is read
        only through a function that requires an exact match; nothing written by
        another invocation can be read; the cache, per-image skipping, `_run.json`
        reuse and the fingerprints that guarded them are deleted. A crashed evaluation
        is repeated from scratch.
  G2B-03 / G2B-R2-04, -05  preflight -> FIXED: the manifest and each image are read
        once and hashed from the validated bytes; each record read once; `run` must
        have exactly the nine fields with the right types; weights must match the
        released LoRA digest in weights/ScaleSR-LoRA/SHA256SUMS unless a digest is
        given explicitly, and the report header names it.
  G2B-R2-03  SA-Text level -> FIXED: `--level` required; every LQ/HQ path checked
        against that level's folder; dataset and level in the report header.
  G2B-08 / G2B-R2-06  missing measurements -> FIXED: score, crop and background files
        validated field by field before aggregation; crop entries recomputed from the
        manifest; LPIPS required for every image outside smoke runs.
  G2B-R2-07  C5 strings -> FIXED: taken from the current invocation's preflight, by
        image and instance index.
  G2B-R2-10, -11, -12 (minor) -> FIXED: smoke reports always INCOMPLETE; pooled-PSNR
        interval computed on pooled MSE; negative tests assert the rejection reason.
The implementer added one check not asked for: the top-level OUT/COMPLETE must exist,
so a cell cannot be evaluated while later cells are still being produced. Declared as
not enforced: the base model's identity is reported in the header but there is no
reference digest to compare with.

Operating assumptions for judging severity (set by the project owner's planner): one
operator who follows the documented workflow and may make ordinary mistakes (reusing a
folder, pointing at the wrong manifest, level, weights or prediction folder, rerunning
after editing code). Input files (predictions, manifests, weights, ground truth, the
evaluation repos) are not modified by another process while an evaluation is running,
and nobody hand-crafts or hand-edits result files. A defect that can only occur by
violating these assumptions is MINOR at most. A defect in the numbers under honest use
remains BLOCKER or MAJOR.

Part A. For each open item above: RESOLVED or NOT RESOLVED, with file:line evidence.
Re-run your round-2 triggers where you can.

Part B. Review the new driver flow and everything that changed since round 2
adversarially, and re-check the scoring, crop, background and bootstrap code for
anything the changes broke: wrong numbers without a crash; a legitimate documented run
being rejected (the full oracle run, the reduced-manifest smoke run, the `--external`
reference check); undeclared departures from the spec; tests that would pass if the
code were wrong; crashes or environment assumptions that would waste a run. Do not
re-report resolved findings.

Output format:
- Part A: one line per open item.
- Part B findings, most severe first. For each: id (G2B-R3-01, ...), severity (BLOCKER =
  numbers would be wrong or the run cannot work; MAJOR = likely wrong in a realistic
  case under the operating assumptions, or a spec requirement unmet; MINOR = everything
  else), file:line, what is wrong, a concrete scenario, and the smallest fix.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2B_R3_VERDICT: PASS
    GATE2B_R3_VERDICT: FAIL
  FAIL if an open BLOCKER or MAJOR is NOT RESOLVED or there is at least one new BLOCKER
  or MAJOR finding.
