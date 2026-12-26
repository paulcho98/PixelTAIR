<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Findings

**G2B-01 — BLOCKER — `scripts/eval/effects.py:102–114,217–239` — Stale results can become published effects.**  
The effects stage checks image IDs but ignores the recorded manifest, image, checkpoint, configuration and code fingerprints. SA-Text levels share IDs. I supplied C0 results from Lv1 and C1 results from Lv2 in memory and obtained a valid-looking accuracy difference of −1.0 with CI [−1.0, −1.0]. The same problem arises after regenerating predictions and rerunning only selected stages.  
**Smallest fix:** Pass the current prediction directory and expected settings to the effects stage. Validate every source's fingerprints against the current inputs and against the other cells, including the C0 reference hash for background results. Reject inconsistent sources.

**G2B-02 — MAJOR — `scripts/eval/crops.py:32–49,157` and `scripts/eval/effects.py:155–166` — Crop eligibility silently changes the evaluation population.**  
`can_encode` excludes raw strings containing spaces before normalization, although recognition scoring never needs to encode the reference. `TIMER CLOCK` and `TimerClock` would score as correct, but the box is excluded. I counted 1,854 scored Real-Text boxes instead of 1,857, and 2,143 SA-Text boxes instead of 2,165 after the declared text filter and removal of normalized-empty references. This also makes C5 asymmetric. With seed 0, 21 SA-Text moved boxes are excluded because their true strings contain spaces, while 19 are counted with spaces in the shuffled-in string.  
**Smallest fix:** Apply the conditioning filter and normalize first. Test encodability on the normalized string if needed. Use the same eligibility rule for both C5 strings.

**G2B-03 — MAJOR — `scripts/eval/run_eval.py:90–98` and `scripts/eval/crops.py:54–73,137–142` — Oracle prediction provenance is unchecked.**  
Except for C5 crop scoring, the harness ignores the oracle completion sidecars. A copied C4 folder labeled C7, or an SA-Text Lv1 folder evaluated as Lv2, passes the PNG ID checks. Even C5 accepts a sidecar with another image's ID or an impossible shuffle. I confirmed that a single-instance image marked shuffled with an unrelated replacement string is accepted.  
**Smallest fix:** Preflight the oracle sidecars for every experiment cell. Check ID, cell, manifest, consistent model/weights and expected conditioning configuration. Validate C5 against the runner's deterministic shuffle and recorded seed. Include sidecar fingerprints in the experiment provenance.

**G2B-04 — MAJOR — `scripts/eval/evalcommon.py:215–243` and `scripts/eval/score_spotting.py:54–60` — Incorrect manifest text and crop orientation pass validation.**  
Text mismatches are merely counted. The vertex-set distance also discards the ordering required by `rectified_crops`. Both actual manifests have zero transcription mismatches, so this permissiveness is unnecessary. I substituted archive-order polygons for manifest-order polygons. Validation returned zero differences, but PARSeq's reading of the same image changed from `SMOKING` to `SWOKINE`.  
**Smallest fix:** Reject transcription mismatches and check ordered vertices against the known reversed archive convention, retaining the necessary coordinate tolerance. Run this validation before GPU inference and for crop-only runs.

**G2B-05 — MAJOR — `scripts/eval/spot.py:20–27,42–57` and `scripts/eval/score_spotting.py:82–98` — Resume fingerprints do not cover the inference implementation.**  
The spotter cache fingerprints only `spot.py`, the config dump and checkpoint filesystem metadata. Changing the official decoder, detector implementation or bridge can reuse old decoded predictions. A score-only run checks just the spotter name in `_run.json`. The crop cache similarly omits the vendored PARSeq implementation, and the background cache identifies LPIPS by a descriptive string.  
**Smallest fix:** Fingerprint the effective inference and decoding dependencies, checkpoint contents and relevant library versions. Validate the full expected settings before consuming saved predictions. Include the PARSeq and LPIPS implementations and weights in their respective fingerprints.

**G2B-06 — MAJOR — `scripts/eval/effects.py:236–243` — The shuffle report can come from an unrelated experiment.**  
The report is generated whenever C4 and C5 crop files exist, regardless of `--cells`. This path bypasses even the ordinary manifest-ID checks when those cells were not selected. I reproduced a C0/C1-only report containing shuffle results for a completely foreign image ID. An old `shuffle.csv` also survives when a subsequent run cannot generate one.  
**Smallest fix:** Generate the report only when both cells are requested and validated. Check aligned instance indices and reference strings, and ensure absent reports cannot leave a stale current-run CSV.

**G2B-07 — MAJOR — `scripts/eval/effects.py:107–108,134–136` — Eight required background effect rows are missing.**  
C0 has no background metrics, so the intersection of available metrics silently drops inside/outside PSNR and LPIPS for both C1−C0 and C2−C0. I confirmed 34 effect rows for each text contrast and 38 for each subsequent contrast with otherwise complete synthetic inputs.  
**Smallest fix:** Construct the C0 self-comparison on the same valid-region support, using LPIPS zero and the explicitly adopted identical-region PSNR convention. Alternatively, explicitly report the direct comparisons with their paired intervals as the two text effects and define that convention in the report.

**G2B-08 — MAJOR — `scripts/eval/background.py:41–51,89–102` and `scripts/eval/effects.py:91–99` — Required LPIPS measurements can disappear from a successful run.**  
Missing LPIPS or cached AlexNet weights produces a PSNR-only result file. The effects stage treats the file as present and omits LPIPS without including the skip reason in the report. A changed environment or empty Torch cache therefore yields an apparently successful incomplete experiment.  
**Smallest fix:** Require LPIPS for production evaluation. Permit omission only through an explicit smoke-test option, with an incomplete-results warning propagated to the tables.

**G2B-09 — MAJOR — `scripts/eval/run_eval.py:107–131` — Concurrent drivers can mix experiment outputs.**  
The lock protects one spotter at a time. It does not protect the output directory or the crops, background and effects stages. Two drivers sharing `--out` can overwrite different cells between reads, even when both follow the provided launcher. Atomic individual JSON writes do not provide a consistent experiment snapshot.  
**Smallest fix:** Hold an output-directory lock across all stages and report publication, or isolate each run in a separate directory and validate its provenance before aggregation.

**G2B-10 — MAJOR — `scripts/eval/official.py:185–190` and `scripts/eval/score_spotting.py:94–97` — ABCNet Full can silently become None.**  
ABCNet opens hard-coded `/mnt/dataset1/...` lexicons, while the harness fingerprints `/mnt/nvme1n1/...`. They currently resolve to the same files. If the compatibility symlink disappears, ABCNet warns and proceeds with an empty lexicon. I simulated that condition. The Full match for `0pilled` against `Spilled` changed from one hit to zero while scoring succeeded.  
**Smallest fix:** Before scoring, verify that ABCNet's actual lexicon and pair paths resolve to the expected nonempty files. Fail if they differ or are unavailable.

**G2B-11 — MINOR — `scripts/eval/background.py:31–38` and `scripts/eval/effects.py:91–98` — PSNR means depend on an arbitrary saturation convention.**  
The 100 dB cap affects nonidentical regions too. A one-level change in a single channel of a large outside region gave 107.065 dB before clipping and 100 dB afterward. Different proportions of identical regions can materially change mean differences and confidence intervals.  
**Smallest fix:** Record exact-equality and clipping indicators, report their frequencies, label the capped metric, and provide a finite-PSNR or pooled-MSE sensitivity result.

**G2B-12 — MINOR — `scripts/eval/background.py:54–67` — Outside LPIPS includes changes confined to text.**  
The documented receptive-field leakage is measurable. In a CPU probe changing only a 71×19 text rectangle, the outside pixels were identical but outside LPIPS was 0.06478. This can be misinterpreted as background modification.  
**Smallest fix:** Label the reported values as spatial-map regional averages and disclose the leakage in the generated report. For an isolated background measurement, replace the complementary region with C0 before evaluating LPIPS.

**G2B-13 — MINOR — `scripts/eval/effects.py:138–145` — Undefined intervals are reported as failing to exclude zero.**  
Real-Text has no scored boxes below 8 px and only two supporting images in the 8–12 px bin. For the empty bin, the code emits `nan` bounds, `ci_excludes_0=False` and `images=847`. For the next bin, 13.48% of the configured draws are undefined. The first result is unestimable, and the second has very limited support.  
**Smallest fix:** Make the exclusion flag undefined when its interval is undefined. Report supporting images and boxes alongside the undefined-replicate fraction.

**G2B-14 — MINOR — `scripts/eval/spot.py:80–83` — ABCNet decoding depends on the prediction directory name.**  
The official decoder checks whether `icdar2015` occurs anywhere in `file_name`. I verified that an otherwise identical detection produces 40 polygon points under a normal directory and four under an `icdar2015` parent.  
**Smallest fix:** Pass the manifest's `evaluator_filename` to the decoder.

**G2B-15 — MINOR — `tests/pixeltair_eval/test_official.py:31–64` and `tests/pixeltair_eval/test_harness.py:185–219,231–286` — Important regressions escape the tests.**  
The historical TESTR Full checks deliberately use July's lexicon, and the October reference test asserts only None. The self-score assertions also ignore Full. Bootstrap calibration uses constant denominators, and the shuffle fixture has equal C4/C5 rates on its sole contributing image. The CLI test supplies an incomplete `_run.json` and never exercises spotter inference. All can pass despite defects identified above.  
**Smallest fix:** Add October Full regression coverage, unequal-denominator replicate checks, asymmetric multi-image C5 fixtures, CPU mapper-versus-predictor checks, and negative tests for mixed provenance and missing required metrics.

## Declared departures

- **a. Acceptable and required.** October has exactly the 847 manifest images. July has 932.
- **b. Acceptable.** The shared 808-word October lexicon is appropriate. Clearly distinguish these TESTR Full results from historical July results.
- **c. Acceptable.** Private scratch directories preserve official formatting and prevent repository scratch-file collisions.
- **d. Acceptable.** Both predictors matched their official test mappers pixel-for-pixel after resizing, and their loaded parameters matched `AdetCheckpointer` on CPU.
- **e. Acceptable.** I successfully loaded and exercised spatial AlexNet LPIPS in `mvr`. Silent omission remains a separate defect.
- **f. Acceptable normalization.** Both sides use the same lowercase ASCII-alphanumeric rule. The additional raw-reference eligibility restriction is G2B-02.
- **g. Acceptable for None, incomplete for Full.** I reproduced the four dropped Real-Text polygons and TESTR's 38 non-ASCII losses. Full additionally loses the three Real-Text and 22 SA-Text spaced references. Self-score Full hits were 1,850/1,857 for both spotters, 2,146/2,206 for TESTR SA-Text and 2,184/2,206 for ABCNet SA-Text.

**Checked and correct:** Both actual manifest/archive joins, official scoring calls and thresholds, all eight historical log comparisons, saved TESTR 45.66/44.80/45.23, per-image count reconstruction, zero detections, RGB crop scaling, CER arithmetic, size geometry and edges, polygon unions, paired ratio recomputation and effect signs. CPU-only probes used in-memory scoring scratch space. No files were modified and no GPU was used.

GATE2B_VERDICT: FAIL
