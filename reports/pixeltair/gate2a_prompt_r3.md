You are the Gate 2 reviewer, round 3: a full adversarial code review of an implementation,
done BEFORE any of it is run on a GPU. The code will produce scientific numbers, so a
silent defect is worse than a crash. You are read-only: do not modify files. Do not use a
GPU and do not load the 33 GB base model. You may run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add, so this shows everything:
  git diff 722e4d1 -- scalesr configs scripts/build_manifests.py scripts/oracle_text.py \
      scripts/convert_dinov3_timm.py tests/pixeltair docs pyproject.toml
What changed since round 2 (the tree round 2 reviewed is saved read-only):
  diff -ru /scratch/snap_r2/scalesr scalesr
  diff -ru /scratch/snap_r2/scripts/oracle_text.py scripts/oracle_text.py
  diff -ru /scratch/snap_r2/tests/pixeltair tests/pixeltair
  (same pattern for configs, docs, scripts/build_manifests.py, scripts/convert_dinov3_timm.py)
The contract is the spec: reports/pixeltair/spec_c1_localized_text.md (sections 3-6, with
two amendments marked "Amended after Gate 2 round 1").
OUT of scope for you (a parallel review covers it): scripts/eval/ and tests/pixeltair_eval/.

Round 2 (full text: reports/pixeltair/gate2a_out_r2.md from line 13159 to the end)
left these open; the implementer's stated disposition follows each:
  G2A-06 / G2A-R2-01  resume could change the effective objective (unresolved
        interpolations, recognizer checkpoint not compared) -> FIXED: metadata holds
        resolved values for the whole loss section, text, prompt, LoRA and VES settings
        and a content hash of the recognizer; compared on resume.
  G2A-07 / G2A-R2-02  oracle restart validated only the requested shard -> REMOVED BY
        DESIGN (planner decision): no restart, no shards, no --limit, no --overwrite.
        One invocation runs all requested cells for one manifest into a folder that
        must be new or empty, writes an immutable run.json first (content hashes of
        manifest, LoRA weights, the whole base-model folder, and code), loads the model
        fresh per cell, writes <cell>/COMPLETE and a final COMPLETE.
  G2A-R2-03  split metadata could describe another dataset -> FIXED: fingerprint taken
        once at dataset construction (annotation hash, retained-id hash, count), stored
        in every checkpoint, compared on resume.
  G2A-R2-04  hfaid smoke could reject correct weights -> FIXED: LoRA-relative bound only
        for cells initialised from released weights.
  G2A-R2-05  training smoke passed with neither intervention applied -> FIXED:
        tests/pixeltair/recording.py records that instance keys reach the backbone in
        the real training step, that the logged total equals the sum of its terms, and
        that the gradient sent backward contains the OCR gradient; negative tests added.
  G2A-R2-06..10 (minor) -> FIXED: separate readable/supervised shares; reload compares
        every conditioning option; two-process test accumulates; user attach point from
        the user-message span; booleans/nulls rejected for numeric options.
Not compared on resume, by the implementer's declaration: optimizer settings in `train`,
batch size, and the degradation file.

Operating assumptions for judging severity (set by the project owner's planner): one
operator who follows docs/PIXELTAIR.md and may make ordinary mistakes (reusing a folder,
pointing at the wrong manifest or weights, resuming with a changed config, editing code
between runs). Input files (weights, manifests, datasets) are not modified by another
process while a run is in progress, and nobody hand-edits result or checkpoint files. A
defect that can only occur by violating these assumptions is MINOR at most. A defect in
the numbers under honest use remains BLOCKER or MAJOR.

Part A. For each open item above: RESOLVED or NOT RESOLVED, with file:line evidence.
Re-run your round-2 triggers where you can; for test fixes, check by fault injection.

Part B. Review what changed since round 2 adversarially, and re-check the whole diff for
anything the changes broke: wrong science without a crash; undeclared departures from
the amended spec; tests that would pass if the code were wrong; crashes or resource
problems that would waste a GPU run (note: the oracle now hashes the base model once
and loads it once per cell). Do not re-report resolved findings.

Output format:
- Part A: one line per open item.
- Part B findings, most severe first. For each: id (G2A-R3-01, ...), severity (BLOCKER =
  numbers would be wrong or the run cannot work; MAJOR = likely wrong in a realistic
  case under the operating assumptions, or a spec requirement unmet; MINOR = everything
  else), file:line, what is wrong, a concrete scenario, and the smallest fix.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2A_R3_VERDICT: PASS
    GATE2A_R3_VERDICT: FAIL
  FAIL if an open BLOCKER or MAJOR is NOT RESOLVED or there is at least one new BLOCKER
  or MAJOR finding.
