You are the Gate 2 reviewer, round 4: a full adversarial code review of an implementation,
done BEFORE any of it is run on a GPU. The code will produce scientific numbers, so a
silent defect is worse than a crash. You are read-only: do not modify files. Do not use a
GPU and do not load the 33 GB base model into a model (hashing files is fine). You may
run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add, so this shows everything:
  git diff 722e4d1 -- scalesr configs scripts/build_manifests.py scripts/oracle_text.py \
      scripts/convert_dinov3_timm.py tests/pixeltair docs pyproject.toml
What changed since round 3 (the tree round 3 reviewed is saved read-only):
  diff -ruN /scratch/snap_r4/scalesr scalesr
  diff -ru  /scratch/snap_r4/scripts/oracle_text.py scripts/oracle_text.py
  diff -ruN /scratch/snap_r4/tests/pixeltair tests/pixeltair
  (same pattern for configs and docs; exclude scalesr/third_party/sensenova_u1, which is
  unmodified upstream and not in the snapshot)
The contract is the spec: reports/pixeltair/spec_c1_localized_text.md (sections 3-6, with
two amendments marked "Amended after Gate 2 round 1").
OUT of scope for you (a parallel review covers it): scripts/eval/ and tests/pixeltair_eval/.

Round 3 (full text: reports/pixeltair/gate2a_out_r3.md from line 13350 to the end)
found every earlier item resolved and reported these; the implementer's stated
disposition follows each:
  G2A-R3-01 BLOCKER  the A1 reload smoke kept two base models alive -> FIXED: the
        conditioner no longer holds a bound method of the model (root cause), the smoke
        keeps only copied values, and a test asserts that no earlier model is alive at
        any load of the smoke or between oracle cells.
  G2A-R3-02 MAJOR  resume did not pin the frozen objective networks -> FIXED: content
        hashes of the base-model folder, ConvNeXtV2 and DINOv3 are taken once before
        training, stored in the metadata and compared on resume (same content at another
        path is accepted). Hash code moved to the new scalesr/fingerprint.py.
        `paths.convnextv2_weights: null` is recorded as "timm default"; switching
        between null and a local file is refused on resume.
  G2A-R3-03 MAJOR  conditioning discarded inside attention when gradients are enabled
        passed the smoke -> FIXED: a paired first-step test with text as the only
        difference; the smoke requires every layer to send a non-zero gradient to its
        text keys.
  G2A-R3-04 MAJOR  a detached OCR feature term passed -> FIXED: each active OCR term
        must enter the total with derivative exactly 1, the gradient error must stay
        below half of the smallest term; CE-only, feature-only and combined steps are
        compared.
  G2A-R3-05 MINOR  zero updates accepted -> FIXED: saved LoRA and VES tensors must
        differ from the initial weights.
  G2A-R3-06 MINOR  unsafe manifest ids -> FIXED: ids must be plain file names, unique
        after case and Unicode folding, checked before hashing or loading.
  G2A-R3-07 MINOR  float crop sizes -> FIXED.
  G2A-R3-08 MINOR  TF32 policy differed -> FIXED: TF32 (matmul and cuDNN) is switched
        off inside the recognizer's `features`, `ce` and `read` and restored afterwards.
        Declared limit: the recognizer's backward pass runs later inside the trainer's
        backward under the training setting, so OCR gradients may still use TF32.
Declared side effects: every training start now hashes the 34 GB base model once on the
main process; the smoke's gradient probes keep the graph for a few extra backward passes.

Operating assumptions for judging severity (unchanged): one operator who follows
docs/PIXELTAIR.md and may make ordinary mistakes (reusing a folder, pointing at the
wrong manifest or weights, resuming with a changed config, editing code between runs).
Input files are not modified by another process while a run is in progress, and nobody
hand-edits result or checkpoint files. A defect that can only occur by violating these
assumptions is MINOR at most. A defect in the numbers under honest use remains BLOCKER
or MAJOR.

Part A. For each of G2A-R3-01..08: RESOLVED or NOT RESOLVED, with file:line evidence.
Re-run your round-3 triggers where you can; for test fixes, check by fault injection.

Part B. Review what changed since round 3 adversarially, and re-check the whole diff for
anything the changes broke: wrong science without a crash; undeclared departures from
the amended spec; tests that would pass if the code were wrong; crashes or resource
problems that would waste a GPU run (the acceptance runs happen on 48 GB cards with the
understanding branch on a second card; the training runs on an 80 GB card). Do not
re-report resolved findings.

Output format:
- Part A: eight lines.
- Part B findings, most severe first. For each: id (G2A-R4-01, ...), severity (BLOCKER,
  MAJOR or MINOR as defined in earlier rounds, under the operating assumptions),
  file:line, what is wrong, a concrete scenario, and the smallest fix.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2A_R4_VERDICT: PASS
    GATE2A_R4_VERDICT: FAIL
  FAIL if an open BLOCKER or MAJOR is NOT RESOLVED or there is at least one new BLOCKER
  or MAJOR finding.
