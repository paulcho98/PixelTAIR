You are the Gate 2 reviewer, round 5: a full adversarial code review of an implementation,
done BEFORE any of it is run on a GPU. The code will produce scientific numbers, so a
silent defect is worse than a crash. You are read-only: do not modify files. Do not use a
GPU and do not load the 33 GB base model into a model (hashing files is fine). You may
run CPU-only probes with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /envs/scalesr/bin/python`.

Repository: /work/ScaleSR, branch pixeltair-c1, base commit 722e4d1.
Nothing is committed; new files are intent-to-add, so this shows everything:
  git diff 722e4d1 -- scalesr configs scripts/build_manifests.py scripts/oracle_text.py \
      scripts/convert_dinov3_timm.py tests/pixeltair docs pyproject.toml train.py
What changed since round 4 (the tree round 4 reviewed is saved read-only):
  diff -ruN /scratch/snap_r5/scalesr scalesr
  diff -ru  /scratch/snap_r5/scripts/oracle_text.py scripts/oracle_text.py
  diff -ruN /scratch/snap_r5/tests/pixeltair tests/pixeltair
  (same pattern for configs and docs; scalesr/third_party/sensenova_u1 is unmodified
  upstream and not in the snapshot)
The contract is the spec: reports/pixeltair/spec_c1_localized_text.md (sections 3-6, with
two amendments marked "Amended after Gate 2 round 1").
OUT of scope for you: scripts/eval/ and tests/pixeltair_eval/ (that review has passed).

Round 4 (full text: reports/pixeltair/gate2a_out_r4.md from line 16063 to the end)
found every earlier item resolved and reported these. Because the same two classes had
recurred each round, the planner asked for fixes of the class, not the instance:
  G2A-R4-01, G2A-R4-04 MAJOR  resume identity incomplete (initial weights, seed,
        training code) -> FIXED, deny by default: new scalesr/experiment.py stores in
        every checkpoint the whole resolved configuration as a flat mapping, with each
        input path replaced by a content fingerprint, plus a hash of scalesr/**/*.py and
        train.py. On resume everything must match except an allowlist of operational
        keys (paths.output_dir, text.prompt_device, data.num_workers,
        data.persistent_workers, data.pin_memory, train.max_steps, train.save_every,
        train.distributed_timeout_seconds); a moved input with unchanged content is
        accepted; a refusal names the differing keys; config.yaml is left as first
        written and a resume writes config.resume-STEP.yaml. A test mutates every
        configuration key in turn.
  G2A-R4-02 MAJOR  loss of spatial binding under gradients passed the smoke -> FIXED:
        all conditioning checks run with gradients on and off and modules in eval and
        training; every layer is compared with an attention written out in the test;
        a per-layer reachability check requires exactly zero gradient from tokens
        outside an instance's region (and from padding) and non-zero inside, for all,
        focus and bind; the GPU smoke runs it on every training forward with text.
  G2A-R4-03 MAJOR  detached OCR terms on non-synchronising micro-batches passed ->
        FIXED: exactly one OCR observation and one backward per micro-batch; every
        supervised micro-batch must have every enabled term connected with derivative
        1; accumulation windows must be complete.
  G2A-R4-05 MINOR  -> FIXED: LoRA and VES verified against the initialisation file
        immediately before the first step; saved tensors compared with that state.
  G2A-R4-06 MINOR  -> FIXED: the IVPM assertion follows data.kind.
Declared limits: library versions are not part of the resume identity;
`paths.convnextv2_weights: null` is recorded as "timm default"; training images are
identified by name and size, not content; checkpoints without a recorded identity
(including ones made by the original code) cannot be resumed; any source edit under
scalesr/ blocks resume. Declared cost: the smoke's per-layer probe adds one backward per
instance and layer to each micro-batch with text; gpu_conditioning.py runs its checks in
inference mode and in training mode.

Operating assumptions for judging severity (unchanged): one operator who follows
docs/PIXELTAIR.md and may make ordinary mistakes (reusing a folder, pointing at the
wrong manifest or weights, resuming with a changed config, editing code between runs).
Input files are not modified by another process while a run is in progress, and nobody
hand-edits result or checkpoint files. A defect that can only occur by violating these
assumptions is MINOR at most. A defect in the numbers under honest use remains BLOCKER
or MAJOR. Weaknesses of TESTS count as MAJOR only when you can show, by fault injection,
a realistic defect in the experiment's interventions (conditioning, visibility,
position, OCR supervision, data split) that the complete acceptance suite of spec
section 6 would let through; otherwise MINOR.

Part A. For each of G2A-R4-01..06: RESOLVED or NOT RESOLVED, with file:line evidence.
Re-run your round-4 triggers where you can; for test fixes, check by fault injection.

Part B. Review what changed since round 4 adversarially, and re-check the whole diff for
anything the changes broke: wrong science without a crash; undeclared departures from
the amended spec; a legitimate documented run being refused (first start, resume with
only allowlisted changes, resume on another node with relocated identical inputs);
crashes or resource problems that would waste a GPU run (acceptance runs happen on
48 GB cards with the understanding branch on a second card; training on an 80 GB card).
Do not re-report resolved findings.

Output format:
- Part A: one line per item.
- Part B findings, most severe first. For each: id (G2A-R5-01, ...), severity (BLOCKER,
  MAJOR or MINOR as defined above), file:line, what is wrong, a concrete scenario, and
  the smallest fix.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2A_R5_VERDICT: PASS
    GATE2A_R5_VERDICT: FAIL
  FAIL if an open BLOCKER or MAJOR is NOT RESOLVED or there is at least one new BLOCKER
  or MAJOR finding.
