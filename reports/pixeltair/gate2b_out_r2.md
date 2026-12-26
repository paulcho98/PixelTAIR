<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## Part A — Round-one findings

G2B-01 **NOT RESOLVED** — `scripts/eval/effects.py:157–185,188–198`. Mixed manifest hashes and replaced C0 references are rejected, but results from the wrong spotter and stale prediction digests still pass.  
G2B-02 **RESOLVED** — `scripts/eval/crops.py:33–49`, `effects.py:252–262`. Recounted 1,857 Real-Text and 2,165 SA-Text boxes, including spaced references.  
G2B-03 **NOT RESOLVED** — `scripts/eval/preflight.py:74–85,107–116`. The original wrong-cell and impossible-shuffle triggers are rejected. Required run fields can still be absent, and preflight can fingerprint records different from those it validated.  
G2B-04 **RESOLVED** — `scripts/eval/evalcommon.py:211–229`, `preflight.py:94–99`. Both actual manifests passed. Substituted strings and reversed vertex order were rejected.  
G2B-05 **NOT RESOLVED** — `scripts/eval/spot.py:55–69,83–87`, `crops.py:118–122`, `official.py:68–82`. Coverage improved substantially, but individual spotter predictions lack implementation fingerprints and effective dependencies remain uncovered.  
G2B-06 **RESOLVED** — `scripts/eval/effects.py:305–315,349–357`. Reproduced removal of an earlier shuffle report when subsequently requesting C0/C1 only.  
G2B-07 **RESOLVED** — `scripts/eval/effects.py:117–145,316–319,332–348`. Direct C0 comparisons include seven background rows per nonbaseline cell with LPIPS available.  
G2B-08 **NOT RESOLVED** — `scripts/eval/background.py:104–117`, `effects.py:139–144,320–331`. Production rejects an unavailable LPIPS installation, but the report still accepts missing LPIPS measurements when the metadata claims availability.  
G2B-09 **RESOLVED** — `scripts/eval/run_eval.py:52–60,111–113`. Confirmed overlapping driver locks are refused and subsequent acquisition succeeds.  
G2B-10 **RESOLVED** — `scripts/eval/official.py:85–99,221–226`. Both actual ABCNet lexicon paths passed. Simulating a missing compatibility path caused rejection.  
G2B-11 **RESOLVED** — `scripts/eval/effects.py:34–39,129–138`. The original one-channel change now reports 107.065 dB pooled, 100 dB capped, and one clipped image.  
G2B-12 **RESOLVED** — `scripts/eval/background.py:75–86`, `effects.py:40–42`. A text-only change produced 0.06278 outside LPIPS and exactly zero isolated outside LPIPS.  
G2B-13 **RESOLVED** — `scripts/eval/effects.py:70–77,203–210,225–235`. Reproduced zero supporting images below 8 px and 13.48% undefined draws in the Real-Text 8–12 px bin.  
G2B-14 **RESOLVED** — `scripts/eval/spot.py:31–40`. The actual ABCNet decoder returned 40 points through the wrapper versus four when explicitly given the problematic directory name.  
G2B-15 **RESOLVED** — `tests/pixeltair_eval/test_official.py:31–75`, `test_harness.py:220–245,260–284,370–446,478–541`. The requested October Full, unequal-denominator, asymmetric shuffle, mapper and provenance regressions were added.

## Part B — Round-two findings

### G2B-R2-01 — BLOCKER — Predictions from one spotter can be scored as the other

**Location** `scripts/eval/spot.py:55–69,81–87`, `score_spotting.py:25–40,86–95`.

The spotter identity and implementation fingerprint live exclusively in `_run.json`. Individual prediction files contain only the image identity, image hash and decoded detections.

**Trigger.** In memory, I populated an ABCNet directory with its genuine current `_run.json` and the 847 saved TESTR predictions attached to their corresponding PNG hashes. `spot.py` reported **847 images, 0 to do**. The ABCNet scorer accepted them and reported **45.33 E2E None F1**, with 809 hits. Copying even one prediction between these directories has the same vulnerability.

**Smallest fix.** Store `digest(spotter_settings)` in every prediction JSON. Require it both when deciding whether to skip inference and when loading predictions for scoring. Reject legacy entries lacking it.

### G2B-R2-02 — BLOCKER — Effects can publish duplicate spotters and stale scores

**Location** `scripts/eval/effects.py:157–185,188–198`, `score_spotting.py:88–95`, `run_eval.py:140–151`.

`Results.load` checks consistency within each directory and hashes files named by the supplied settings. It never establishes the expected spotter identity, verifies the recorded prediction digest against the current decoded predictions, or checks that the cached crop checkpoint matches the requested checkpoint.

**Trigger.** I supplied TESTR score files in both score directories for every selected cell. The report marked both spotters `complete` and emitted identical +0.5 F1 effects under both names. An effects-only invocation also silently ignores a newly supplied `--checkpoint` while the old checkpoint remains available.

**Smallest fix.** Validate the embedded spotter name against the requested stage, compare the current `_run.json` and decoded-record digest with the score inputs, and pass the expected crop checkpoint fingerprint into effects validation. Require the expected settings schema instead of accepting arbitrary dictionaries.

### G2B-R2-03 — MAJOR — SA-Text level is never validated or identified in the report

**Location** `scripts/eval/preflight.py:88–119`, `evalcommon.py:135–159,274–284`, `effects.py:338–341`.

The three SA-Text manifests share IDs, transcriptions and polygons. Their LQ paths distinguish the experimental conditions. Preflight validates the shared fields and accepts any internally consistent manifest hash.

**Trigger.** Using the actual SA-Text annotations and generated manifest paths, I tested Lv1, Lv2 and a manifest containing 500 Lv1 images and 500 Lv2 images, with matching simulated oracle records. All three passed production preflight as `satext`, 1,000 images, `complete`. Section 5 specifies Lv2.

**Smallest fix.** Validate the manifest's LQ/HQ mapping against the intended dataset and level, recording the level explicitly in the experiment and report. Permit alternative levels only through an explicit choice that identifies them in the output.

### G2B-R2-04 — MAJOR — Preflight can certify an unvalidated replacement

**Location** `scripts/eval/preflight.py:91–99,107–116`, `evalcommon.py:294–302`.

Preflight parses records during one pass, then reopens every record to calculate its hash. The output lock does not prevent an oracle runner from replacing predictions during this interval.

**Trigger.** I simulated an oracle overwrite after record validation and before sidecar hashing. One image and its record acquired a different weights fingerprint. Preflight succeeded, and `Experiment.images()` subsequently accepted all 847 files while the experiment still claimed the original weights.

**Smallest fix.** Hash the exact bytes parsed and validated for each record and manifest. Check that the corresponding sidecar remains unchanged across the PNG read. Reject a changed input snapshot.

### G2B-R2-05 — MAJOR — Consistent oracle records can omit the model identity or describe the wrong experiment

**Location** `scripts/eval/preflight.py:25,74–85`, `effects.py:334–341`.

`RUN_FINGERPRINTS` requires three truthy values. Equality with the first record permits uniformly missing `base_model`, `weights` and `manifest` fields. The release weights and base model specified in section 5 are never established independently.

**Trigger.** `check_record` accepted a record whose run contained only the three fingerprints and seed. A consistent directory produced using another LoRA would also pass and receive a complete oracle report. The repository already supplies the released LoRA digest in `weights/ScaleSR-LoRA/SHA256SUMS:1`.

**Smallest fix.** Validate all required run fields and their types. For production oracle evaluation, check the expected base-model identity and released LoRA digest. Explicitly identify alternate-weight experiments when supported.

### G2B-R2-06 — MAJOR — Required measurements can disappear inside otherwise valid result files

**Location** `scripts/eval/effects.py:82–108,139–144,214–224,320–331`.

Completeness checks operate mostly at file level. Spotting metrics iterate whichever modes exist, background metrics inspect the first image's keys, and crop metrics accept arbitrary per-image lists. The effects stage silently intersects the available metrics.

**Trigger.** With otherwise matching provenance, I removed the LPIPS measurements from C1 while retaining `lpips_missing=None`. Production reporting succeeded with four background rows marked `complete`. Removing TESTR Full and one crop also yielded a complete report with 31 effect rows and unequal crop denominators of five versus six.

**Smallest fix.** Validate required modes, per-image fields and regional LPIPS availability before aggregation. Reconstruct expected crop indices, references and bins from the manifest and require exact alignment. Reject missing required metrics outside explicitly marked smoke reports.

### G2B-R2-07 — MAJOR — C5's verified assignment is excluded from crop provenance

**Location** `scripts/eval/preflight.py:113–119`, `evalcommon.py:304–313`, `crops.py:118–122,137–153`, `effects.py:246–266`.

The C5 crop result depends on `experiment.data["given"]`. Neither that mapping nor the preflight implementation appears in its cache fingerprint. The shuffle report trusts the cached `given` values without comparing them with the current verified assignment.

**Trigger.** Changing the given-string mapping of an actual SA-Text image left C5 provenance identical. In a report fixture, cached assignments containing the true strings produced a complete report claiming zero shuffled boxes despite the experiment containing swaps.

**Smallest fix.** Include the verified assignment digest in C5 crop provenance and validate every cached `given` entry against the current experiment by image and instance index.

### G2B-R2-08 — MAJOR — Resume still misses implementation dependencies

**Location** `scripts/eval/crops.py:118–122`, `official.py:68–82`, `run_eval.py:63–67`.

The PARSeq encoder inherits timm's `VisionTransformer`, but the crop fingerprint omits timm and its effective attention setting. The official evaluators also use `editdistance` for lexicon matching and `Polygon3` for intersection calculations. Neither dependency is fingerprinted.

**Trigger.** I switched timm's fused attention setting on CPU. The encoder took different execution paths and produced features differing by up to 2.45 × 10⁻⁶, with exactly the same crop settings digest. The tested reading happened to agree. An upgrade to timm can likewise reuse earlier recognition results.

**Smallest fix.** Fingerprint timm and its effective attention configuration, plus the `editdistance` and `Polygon3` distribution versions or implementations. Add cache-invalidation tests for these dependencies.

### G2B-R2-09 — MAJOR — A staged run can leave an unrelated complete report current

**Location** `scripts/eval/run_eval.py:116–151`, `preflight.py:133–135`, `effects.py:305–309`.

Existing reports are invalidated only upon entering `effects.report`. Every driver invocation replaces or removes `experiment.json`, including invocations that omit effects or fail earlier.

**Trigger.** Start with a complete oracle evaluation, then reuse its output directory for `--external --stages score`. In an in-memory driver simulation, the current experiment became external while all five previous report files survived unchanged, including `shuffle.csv` and the complete effects table.

**Smallest fix.** Invalidate current reports under the driver lock before replacing the experiment, or publish reports in experiment-specific directories with a current-report pointer updated only after successful validation.

### G2B-R2-10 — MINOR — Smoke-mode behavior disagrees with the driver documentation

**Location** `scripts/eval/run_eval.py:16–17,124–128`, `preflight.py:78,103,130`, `effects.py:320–337`.

Smoke status depends on detected omissions. A smoke invocation with all requested files available produces `complete`. The driver also unconditionally requires C0 for effects, even for a smoke-only C4/C5 crop comparison without background results.

**Trigger.** A complete fixture passed `report(smoke=True)` and received `complete`. Separately, oracle `--limit 2` output failed against the full manifest due to missing images and against its two-row prefix due to the manifest hash. Supplying the same reduced manifest to both runner and harness works.

**Smallest fix.** Always mark smoke reports incomplete. Require C0 when actually consuming background comparisons. Document the shared reduced-manifest workflow or implement an explicit subset selection that retains the original manifest identity.

### G2B-R2-11 — MINOR — Pooled PSNR confidence intervals discard valid infinite draws

**Location** `scripts/eval/effects.py:70–77,111–114,137–138`.

Pooled PSNR defines zero MSE as positive infinity. The generic interval routine removes those draws along with undefined values, conditioning the interval on nonzero error.

**Trigger.** With two images, one identical and one containing a single changed channel, 24.75% of draws had zero pooled error. The report discarded them and gave a finite upper bound of 110.075 dB. The unconditional 97.5th percentile is infinite.

**Smallest fix.** Compute percentile bounds on pooled MSE, then transform the endpoints to PSNR in reverse order. Treat absent regional support separately from exact equality.

### G2B-R2-12 — MINOR — Several negative tests do not isolate the intended rejection

**Location** `tests/pixeltair_eval/preflight_checks.py:60–77,93–94`, `test_harness.py:322–340,425–437,489–495`.

The preflight manifest mutations also invalidate the recorded manifest hash, so those tests can pass without the intended semantic validation. The report fixtures use generic settings with no embedded spotter identity. The CLI fixture demonstrates that an arbitrary collection of per-image detections can be associated with a newly constructed `_run.json`.

**Trigger.** Removing semantic manifest validation from preflight would still reject the mutated fixtures through their stale hashes. The current report tests also pass despite the duplicate-spotter failure reproduced above.

**Smallest fix.** Regenerate matching oracle fingerprints for semantic manifest mutations, assert the expected rejection reason, and add negative tests for swapped spotter directories, individual foreign predictions, missing metric fields and stale C5 assignments.

**Checked and correct:** Both actual manifest/archive joins, merged shards with differing prompt devices, all 16 existing preflight rejection cases, both official mapper and checkpoint comparisons, all eight historical log comparisons, saved TESTR 45.66/44.80/45.23 and October Full F1 51.26, zero detections, crop eligibility and normalization, CER, geometry, regional masks, isolated LPIPS, paired ratio recomputation, shuffle arithmetic and effect signs. All probes were CPU-only with in-memory scratch space. No files were modified.

GATE2B_VERDICT: FAIL
