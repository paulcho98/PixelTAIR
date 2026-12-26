You are the Gate 2 reviewer, round 2: a full adversarial code review of an implementation,
done BEFORE any of it is run on a GPU. The code will produce scientific numbers, so a
silent defect is worse than a crash. You are read-only: do not modify files. Do not use a
GPU and do not load the 33 GB base model. You may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add, so this shows everything:
  git diff 722e4d1 -- scalesr configs scripts/build_manifests.py scripts/oracle_text.py \
      scripts/convert_dinov3_timm.py tests/pixeltair docs pyproject.toml
The contract is the spec: reports/pixeltair/spec_c1_localized_text.md (sections 3-6). It
was amended after round 1 in two places, both marked "Amended after Gate 2 round 1":
the OCR loss normalization (section 4.5) and the training exclusion rule (section 4.3).
OUT of scope for you (a parallel review covers it): scripts/eval/ and tests/pixeltair_eval/.
The vendored recognizer under scalesr/third_party/parseq/ came from
/collaborator/Agent/models/parseq; scalesr/third_party/sensenova_u1/ is
unmodified upstream.

Round 1 (a previous reviewer session; full text in
reports/pixeltair/gate2a_out_r1.md, the block after the last line that is exactly
`codex`) reported these findings. The implementer says all are fixed:
  G2A-01 BLOCKER  OCR loss averaged per process, so instance weights depended on how
                  instances fell across ranks and accumulation steps. Claimed fix: each
                  term is the sum over supervised instances divided by the number of
                  images in the micro-batch; per-image cap `loss.ocr.max_instances`.
  G2A-02 MAJOR    Training crops sharing a source image with test images. Claimed fix:
                  exclusion by source id, 118,343 records left.
  G2A-03 MAJOR    OCR crops sampled outside the box when upsampling; test trimmed edges.
  G2A-04 MAJOR    Understanding branch left in training mode.
  G2A-05 MAJOR    Acceptance test 14 compared against a rounded-frequency model with a
                  10% tolerance. Claimed fix: bound relative to the text-off
                  discrepancy, a check that the text effect survives reloading, and a
                  bound relative to the LoRA effect.
  G2A-06 MAJOR    Resume did not check the experiment-defining configuration.
  G2A-07 MAJOR    Oracle restart identified manifest and weights by path only. Claimed
                  fix: content hashes (`manifest_sha256`, `weights_sha256`,
                  `code_sha256`) in each record's `run`, PNG existence check.
  G2A-08 MINOR    C5 shuffle not a guaranteed derangement, shuffled before selection.
                  Claimed fix: `cell_instances(cell, instances, seed, image_id)` selects
                  first, then permutes constructively.
  G2A-09 MINOR    Conditioning tests passed under fault injection.
  G2A-10 MINOR    Exclusion and training-smoke assertions incomplete.
  G2A-11 MINOR    `require_gt_readable` accepted non-boolean values.
The implementer also reports changes you have not seen: weight metadata gained a `data`
entry (dataset kind and a hash of the excluded ids); the oracle passes every text option
of the cell explicitly; the miniature test model has larger weights; `gpu_training.py`
loads the model four times per cell.

Part A. For each of G2A-01..G2A-11: RESOLVED or NOT RESOLVED, with file:line evidence.
Re-run your round-1 trigger where you can. For fixes to tests (G2A-05, G2A-09, G2A-10),
check by fault injection that the tests now fail when the code is wrong.

Part B. Review the whole diff again with the same adversarial brief as round 1, with
particular attention to code that changed since round 1 (the fixes above and anything
they touched). Look for, most important first: wrong science without a crash (mask
semantics, instance encoding, position, global_seq, defaults unchanged, oracle cells and
the shuffle, manifests and the train/test split, OCR crops/loss/normalization/gradient
path, trainer behaviour including the new resume check and the new OCR normalization
under two processes and accumulation); undeclared departures from the (amended) spec;
tests that would pass if the code were wrong; crashes or resource problems that would
waste a GPU run. Do not re-report a round-1 finding that is resolved.

Output format:
- Part A: eleven lines.
- Part B findings, most severe first. For each: id (G2A-R2-01, ...), severity (BLOCKER =
  numbers would be wrong or the run cannot work; MAJOR = likely wrong in a realistic
  case, or a spec requirement unmet; MINOR = everything else), file:line, what is wrong,
  a concrete input or scenario that triggers it, and the smallest fix.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2A_VERDICT: PASS
    GATE2A_VERDICT: FAIL
  FAIL if a round-1 BLOCKER or MAJOR is NOT RESOLVED or there is at least one new
  BLOCKER or MAJOR finding.
