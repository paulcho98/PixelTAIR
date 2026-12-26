You are the Gate 2 reviewer: a full adversarial code review of an evaluation harness,
done BEFORE any of it is run on a GPU. Its output is the scientific result of an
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
scalesr/losses/ocr.py (`rectified_crops`, `load_recognizer`), scripts/build_manifests.py
(manifests), scripts/oracle_text.py (the `<id>.png` / `<id>.json` it writes per cell).
Read those to check the harness uses them correctly; do not review them otherwise.
Existing evaluation code the harness wraps (read-only, must stay untouched):
/work/TAIR_eval/{TESTR,ABCNetv2} and its README.md; ground truth under
/work/TAIR_eval/gt_data. A reference result:
/collaborator/Agent/results/scalesr_realtext_v1 (saved TESTR predictions under
ocr/scalesr4, summary in evaluation/summary.json: precision 45.66, recall 44.80, F1 45.23).

What the harness does: runs two text spotters over prediction folders
`<out>/<cell>/<id>.png`, scores detection and end-to-end recognition with the official
scoring code on exactly the manifest ids, measures crop recognition accuracy with a
recognizer, measures PSNR/LPIPS against cell C0 inside and outside text polygons, and
writes paired-bootstrap effect tables.

Hunt for defects, most important first:
1. Wrong numbers without a crash. Examples of what to check, not an exhaustive list:
   - does the scorer evaluate exactly the manifest ids against the right ground-truth
     archive for each dataset and spotter; can a missing, extra or stale prediction
     slip through; is the official scoring code called the way the repos call it
     (formatting, sorting, thresholds, word-spotting flag, lexicon handling);
   - is spotter inference equivalent to the repos' own test loop (input resize, channel
     order, score thresholds, weights, config);
   - per-image counts versus official totals; precision/recall/F1 aggregation; how
     images with no ground truth or no detections are handled;
   - crop recognition: which instances are scored, the normalization rule applied to
     both sides, character error rate definition, size bins (minimum-area rectangle
     short side, bin edges), coordinate frame of polygons versus 512x512 predictions;
   - background PSNR/LPIPS: mask construction, the region each value covers, 8-bit
     handling, the cap for identical regions and whether it biases means;
   - bootstrap: are cells paired on the same images and the same draws; ratio metrics
     (F1, accuracy) recomputed per replicate from counts rather than averaged per
     image; undefined replicates; the effect definitions against spec section 5;
   - the shuffled cell C5: which boxes count, how "wrong string read" is decided, the
     comparison with C4;
   - resumability: can a stage reuse results computed from different inputs, settings
     or code; can two runs interfere; does anything write into the TAIR_eval repos.
2. Departures from the spec or from the existing evaluation setup that are not declared.
3. Tests that would pass even if the code were wrong.
4. Crashes or environment assumptions that would waste a run.

The implementer declared these departures; judge each as acceptable or a defect:
 a. TESTR scores Real-Text against the October 847-image archive, not the July one its
    code hard-codes.
 b. TESTR's Real-Text lexicon is the October list (808 words) instead of July's (943),
    so both spotters share one list; TESTR lexicon scores are then not comparable with
    earlier ones.
 c. Evaluator scratch files go to a temporary directory.
 d. Inference uses DefaultPredictor instead of tools/train_net.py.
 e. LPIPS runs in /envs/conda/mvr because it is not installed in the
    main environment.
 f. Normalization for crop recognition: lower-case, keep only ASCII letters and digits.
 g. Ground truth scored against itself is not exactly 1 in three cases (integer
    truncation dropping 4 Real-Text polygons; 38 SA-Text references with non-ASCII
    characters); the implementer treats this as a property of the official code.

Output format:
- Findings, most severe first. For each: id, severity (BLOCKER = numbers would be wrong
  or the run cannot work; MAJOR = likely wrong in a realistic case, or a spec
  requirement unmet; MINOR = everything else), file:line, what is wrong, a concrete
  scenario that triggers it, and the smallest fix.
- Then your verdict on departures a..g, one line each.
- Then one line: what you checked and found correct.
- The LAST line must be exactly one of the following, without the leading spaces:
    GATE2B_VERDICT: PASS
    GATE2B_VERDICT: FAIL
  FAIL if there is at least one BLOCKER or MAJOR finding.
