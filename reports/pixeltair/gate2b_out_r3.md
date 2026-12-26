<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A — Round-two disposition

- G2B-01 **RESOLVED** — `scripts/eval/effects.py:351–375`, `evalcommon.py:265–274`. Aggregation requires the current invocation, stage, cell and spotter.
- G2B-03 **RESOLVED** — `scripts/eval/preflight.py:123–139,161–188`. Oracle records, cell configurations, deterministic assignments and both completion markers are checked.
- G2B-05 **RESOLVED** — `scripts/eval/run_eval.py:63–75,169–185`, `spot.py:49–55`. Fresh inference replaces cross-invocation cache reuse.
- G2B-08 **RESOLVED** — `scripts/eval/background.py:87–98`, `effects.py:121–143`. Production requires finite LPIPS measurements for every populated region.
- G2B-R2-01 **RESOLVED** — `scripts/eval/spot.py:52–55`, `score_spotting.py:25–38`. Reproduced rejection of the saved TESTR predictions presented as ABCNet.
- G2B-R2-02 **RESOLVED** — `scripts/eval/run_eval.py:113–121,178–188`, `effects.py:351–375`. Foreign score artifacts are rejected and effects-only reuse is unavailable.
- G2B-R2-03 **RESOLVED** — `scripts/eval/evalcommon.py:199–208`, `effects.py:321–330`. Rejected the actual 500/500 Lv1/Lv2 mixture. Dataset and level appear in the header.
- G2B-R2-04 **RESOLVED** — `scripts/eval/preflight.py:146–148,175–192`, `evalcommon.py:300–321`. The validated bytes determine the retained hashes, and sidecars are never reopened.
- G2B-R2-05 **NOT RESOLVED** — `scripts/eval/preflight.py:92–111,158–167`, `effects.py:321–330`. Required fields and released LoRA identity are checked. An unrelated base-model digest still passes production evaluation.
- G2B-R2-06 **RESOLVED** — `scripts/eval/effects.py:88–143,362–378`. Missing Full scores, crop entries and regional LPIPS measurements are rejected.
- G2B-R2-07 **RESOLVED** — `scripts/eval/preflight.py:76–89,185–192`, `effects.py:251–278`. Shuffle analysis consumes the verified assignment by image and original instance index.
- G2B-R2-08 **RESOLVED** — `scripts/eval/run_eval.py:63–75,169–185`. Dependency changes cannot cause reuse of previous measurements.
- G2B-R2-09 **RESOLVED** — `scripts/eval/run_eval.py:63–75,145–151`. Both completed and crashed evaluation folders are refused on subsequent invocations.
- G2B-R2-10 **RESOLVED** — `scripts/eval/run_eval.py:17–23,162–168`, `effects.py:380–385,404–406`. Smoke reports are marked incomplete, and crop-only C4/C5 evaluation works without C0.
- G2B-R2-11 **RESOLVED** — `scripts/eval/effects.py:199–202`. Reproduced the infinite upper PSNR bound and separate undefined-region behavior.
- G2B-R2-12 **RESOLVED** — `tests/pixeltair_eval/preflight_checks.py:167–180`, `test_preflight.py:28–34`, `test_harness.py:421–452,512–537`. All 42 preflight rejection cases produced their expected reasons.

## Part B — Findings

### G2B-R3-01 — MAJOR — Production accepts an unintended base model

**Location** — `scripts/eval/preflight.py:92–111,158–167`, `scripts/eval/effects.py:321–330,380`, `README.md:116–121`.

This is the remaining portion of G2B-R2-05. Preflight validates the syntax of `base_model_sha256` but never compares it against the intended SenseNova release. The header prints the supplied digest without establishing its identity.

**Trigger.** I simulated a consistent 847-image C0/C1 oracle run with the released LoRA and a different base-model path and digest. Production preflight accepted it. All 34 effect rows, 68 cell rows and seven background rows received `complete`. An operator selecting predictions generated with a compatible alternative checkpoint would encounter the same behavior.

A reference digest is obtainable. The README pins revision `a2462cc1b549bace2c0896143bbbcbb3fa217c76`. I independently reconstructed the expected directory digest from its download metadata and verified it against the actual files using `oracle_text.base_sha256`. Both returned:

`8ad54cf36a513b31e5fd78dff930b19a48025845dd7aa0a7d1226ec7b26af969`

**Smallest fix.** Pin that digest for the documented 18-file distribution and check it during production preflight. Support an explicitly supplied alternate base digest, identifying the alternative prominently in the report. Add a consistent wrong-base regression case.

### G2B-R3-02 — MINOR — A previous oracle implementation can pass unnoticed

**Location** — `scripts/eval/preflight.py:101–111,164–167`, `scripts/oracle_text.py:82–87`, `scripts/eval/effects.py:330`.

The recorded runner code digest is printed but never compared with the implementation used during evaluation.

**Trigger.** A consistent 1,000-image SA-Text run with a different `code_sha256` passed production preflight. After fixing a binding-mask implementation without changing its configuration or selected instances, an operator could accidentally evaluate the previous prediction folder. The existing semantic checks would agree.

The supplied predictions are still scored correctly, and the historical digest remains visible. I therefore classify this as a provenance warning gap.

**Smallest fix.** Compare the recorded digest with `oracle.code_sha256()` and prominently flag differences in preflight and the report. Allow intentional evaluation of historical predictions.

### G2B-R3-03 — MINOR — Report tests miss incorrect spotting formulas

**Location** — `tests/pixeltair_eval/test_harness.py:347–355,389–401,693–697`, `scripts/eval/effects.py:146–160`.

The report fixture uses equal detection and ground-truth denominators, identical lexicon modes and identical spotter counts. The saved-reference test checks the official scorer's output before report aggregation.

**Trigger.** I replaced `spotting_metrics` in memory with a version that swapped precision and recall and substituted detection F1 for Full E2E F1. All 61 applicable harness checks still passed. The real cropper test was independently verified in the ScaleSR environment.

**Smallest fix.** Add asymmetric per-image counts with distinct spotter and lexicon results. Assert the numerical values of named precision, recall and F1 rows in both `cells.csv` and `effects.csv`.

### G2B-R3-04 — MINOR — Interpreter and checkpoint errors can waste an entire evaluation

**Location** — `scripts/eval/run_eval.py:85–90,136–138,169–185`, `scripts/eval/crops.py:120–123`.

User-supplied interpreter paths are passed unchanged to subprocesses whose working directories are temporary. Checkpoint availability is first established after both spotters finish.

**Trigger.** The relative interpreter path `../../collaborator/Agent/envs/scalesr/bin/python` exists from the repository root but resolves to a missing path from the driver's temporary directory. A smoke run using it for `--background-python` reaches that failure at command 47 of 55. A mistyped PARSeq checkpoint first fails at command 38. Neither run can resume.

**Smallest fix.** Resolve interpreter paths relative to the caller before changing directories, preserving virtual-environment executable paths. Check selected interpreters and checkpoint readability before claiming the output folder or starting inference.

### G2B-R3-05 — MINOR — A smoke invocation can succeed without measuring anything

**Location** — `scripts/eval/run_eval.py:115–121,157–158,182–188`, `scripts/eval/effects.py:373–385,404–406`.

The stage requirement counts a requested background stage even when there is no nonbaseline cell to compare.

**Trigger.** `--smoke --cells C0 --stages background effects` executed only preflight and effects in the driver simulation. It printed `finished` and produced three zero-byte CSV files. The Markdown report was marked incomplete, but the requested background implementation was never exercised.

**Smallest fix.** Reject background-only measurement requests with no nonbaseline cell, including smoke runs. Preserve C0-only smoke runs that actually measure spotting or crops.

### G2B-R3-06 — MINOR — The run cell list is only partially validated

**Location** — `scripts/eval/preflight.py:104–107`, `scripts/oracle_text.py:179–187`.

Preflight checks that requested cells are a subset of the recorded list without checking every element's type, membership or uniqueness.

**Trigger.** `check_run` accepted `["C0", null, false, "C0"]` when evaluating C0. The current oracle CLI cannot generate this list, so the finding has limited severity under the operating assumptions.

**Smallest fix.** Require unique string entries belonging to `common.CELLS` before testing the requested subset.

### G2B-R3-07 — MINOR — The report omits the evaluation implementation's identity

**Location** — `scripts/eval/official.py:68–75`, `scripts/eval/crops.py:127–133`, `scripts/eval/background.py:96–98`, `scripts/eval/effects.py:321–331,400–403`.

The new informational hashes cover the runner, official repositories, recognizer and selected dependencies. They exclude the evaluation harness itself.

**Trigger.** Editing the bootstrap implementation, crop normalization or spotting aggregation and reevaluating unchanged predictions produces a different run ID but leaves no recorded source digest identifying which evaluation implementation generated either result.

**Smallest fix.** Compute one informational digest over `scripts/eval/*.py` at startup and include it in the experiment and report header. No cache or reuse mechanism is needed.

**Checked and correct** — Both full manifest/archive joins, nine-cell simulations on both datasets, all 42 preflight rejection cases, foreign-artifact rejection, reduced-manifest scoring, external TESTR 45.66/44.80/45.23 and October Full F1 51.26, all eight historical log comparisons, both predictor input mappings and checkpoint loads, zero detections, 1,857/2,165 scored crops, real CPU PARSeq readings, identical regional masks across environments, isolated LPIPS, paired bootstrap ratios, PSNR intervals, shuffle arithmetic and effect signs. All probes were CPU-only with in-memory scratch space. No files were modified.

GATE2B_R3_VERDICT: FAIL
