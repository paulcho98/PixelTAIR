You are the Gate 2 reviewer, round 6: a full adversarial code review of an implementation,
done BEFORE any of it is run on a GPU. The code will produce scientific numbers, so a
silent defect is worse than a crash. You are read-only: do not modify files. Do not use a
GPU and do not load the 33 GB base model into a model (hashing files is fine). You may
run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add, so this shows everything:
  git diff 722e4d1 -- scalesr configs scripts/build_manifests.py scripts/oracle_text.py \
      scripts/convert_dinov3_timm.py tests/pixeltair docs pyproject.toml train.py
What changed since round 5 (the tree round 5 reviewed is saved read-only):
  diff -ruN /scratch/snap_r6/scalesr scalesr
  diff -ru  /scratch/snap_r6/scripts/oracle_text.py scripts/oracle_text.py
  diff -ruN /scratch/snap_r6/tests/pixeltair tests/pixeltair
  (same pattern for configs and docs; scalesr/third_party/sensenova_u1 is unmodified
  upstream and not in the snapshot)
The contract is the spec: reports/pixeltair/spec_c1_localized_text.md (sections 3-6, with
two amendments marked "Amended after Gate 2 round 1").
OUT of scope for you: scripts/eval/ and tests/pixeltair_eval/ (that review has passed).

Round 5 (full text: reports/pixeltair/gate2a_out_r5.md from line 15558 to the end)
reported these; the implementer's stated disposition:
  G2A-R5-01 MAJOR  dotted YAML keys concealed a changed setting -> FIXED: keys with a
        literal dot are rejected in the YAML and in overrides; the identity refuses two
        values for one name.
  G2A-R5-02 MAJOR  the trainer did not verify the canonical split -> FIXED: new
        `data.exclude_ids_sha256`, set in the four experiment configs; dataset
        construction checks the digest, that every listed id exists, and that no
        retained image shares a source with a listed one.
  G2A-R5-03 MAJOR  OCR pairing fault passed -> FIXED: fixture with non-consecutive
        readable instances over three images, compared with an independently built
        reference, also with the cap.
  G2A-R5-04 MAJOR  batch-offset anchors passed -> FIXED: position check on a
        heterogeneous batch (distinct anchors, unequal counts, an empty sample).
  G2A-R5-05 MAJOR  oracle cell table unverified -> FIXED: the nine-cell table is written
        out in the test; all nine cells must give pairwise different images on a
        several-instance fixture.
  G2A-R5-06 MINOR  -> FIXED.
New, at the planner's request, to close the recurring test-gap class:
  tests/pixeltair/mutations.py applies a catalogue of 248 single-point faults to a
  temporary copy of the code and requires each to be killed by a named CPU test
  (`python tests/pixeltair/mutations.py --jobs N --threads M`; the implementer reports
  none surviving and lists four equivalent mutations not run). It covers instance
  selection, cell mapping, visibility, batch indexing, attach points and temporal
  indexes, position, global_seq, dropout, the cell table and the C5 permutation, OCR
  crops/pairing/eligibility/normalization/cap, the generator total, the exclusion rule,
  the metadata round trip and the resume identity, including every fault injected in
  rounds 1-5. You may run it in part or whole and extend it in memory.

Operating assumptions for judging severity (unchanged): one operator who follows
docs/PIXELTAIR.md and may make ordinary mistakes (reusing a folder, pointing at the
wrong manifest or weights, resuming with a changed config, editing code between runs).
Input files are not modified by another process while a run is in progress, and nobody
hand-edits result or checkpoint files. A defect that can only occur by violating these
assumptions is MINOR at most. A defect in the numbers under honest use remains BLOCKER
or MAJOR. Weaknesses of TESTS count as MAJOR only when you can show, by fault injection,
a realistic defect in the experiment's interventions (conditioning, visibility,
position, OCR supervision, data split) that the complete acceptance suite of spec
section 6, INCLUDING the mutation catalogue's tests, would let through; otherwise MINOR.

This round you give TWO verdicts, because the two parts will be executed separately:
  PART I (inference and oracle): scalesr/instances.py, scalesr/models/text.py,
    attention.py, slr.py, backbone.py, full.py, scalesr/pipeline.py,
    scalesr/fingerprint.py, scripts/oracle_text.py, scripts/build_manifests.py, and
    their tests (tests/pixeltair/test_conditioning.py, checks.py, test_oracle.py,
    gpu_conditioning.py, the oracle and manifest parts of test_data.py). This is what
    the training-free oracle experiment executes: released weights, one image at a
    time, nine cells.
  PART T (training): scalesr/trainer.py, checkpoint.py, experiment.py, config.py,
    models/training.py, data/satext.py, losses/ocr.py, losses/objectives.py,
    third_party/parseq, configs/pixeltair, scripts/convert_dinov3_timm.py, and their
    tests (test_trainer.py, test_ocr.py, recording.py, gpu_training.py, gpu_ocr.py,
    gpu_dinov3.py, the dataset parts of test_data.py).
Label every finding with the part it affects (I, T or both). A finding that can only
manifest in training (for example in batches of more than one image, in resume, or in
the OCR loss) belongs to PART T only.

Part A. For each of G2A-R5-01..06: RESOLVED or NOT RESOLVED, with file:line evidence.
Re-run your round-5 triggers where you can.

Part B. Review what changed since round 5 adversarially, and re-check the whole diff for
anything the changes broke: wrong science without a crash; undeclared departures from
the amended spec; a legitimate documented run being refused; crashes or resource
problems that would waste a GPU run (acceptance runs on 48 GB cards with the
understanding branch on a second card; training on an 80 GB card). Do not re-report
resolved findings.

Output format:
- Part A: one line per item.
- Part B findings, most severe first. For each: id (G2A-R6-01, ...), part (I, T or
  both), severity (BLOCKER, MAJOR or MINOR as defined above), file:line, what is wrong,
  a concrete scenario, and the smallest fix.
- Then one line: what you checked and found correct.
- The LAST TWO lines must be exactly, in this order and without the leading spaces, one
  of PASS or FAIL each:
    GATE2A_R6_PART_I_VERDICT: PASS
    GATE2A_R6_PART_T_VERDICT: PASS
  A part FAILS if it has an open BLOCKER or MAJOR that is NOT RESOLVED or at least one
  new BLOCKER or MAJOR finding labelled with that part.
