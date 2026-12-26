<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Disposition of earlier findings

**PART I — Five round-11 findings are resolved. One remains partly resolved.** All five original R11-01 reproductions now fail correctly, but a further released-model substitution still passes.

File references below are relative to `tests/pixeltair/` unless otherwise indicated.

| Finding | Part | Disposition | Evidence |
|---|---|---|---|
| G2A-R11-01 | I | **PARTLY** | `checks.py:78–103,754–768`. All five original faults are rejected by the new cell limit. The standalone-result selection gap remains for a clear `global_seq` effect. See G2A-R12-01. |
| G2A-R11-02 | I | **RESOLVED** | `checks.py:649–668`. Zeroing bfloat16 positioned batch values changed a tensor norm from 32.67 to zero and failed at line 658. Skipping singleton anchoring reproduced 5.66% output error and failed at line 668. Both mutations failed in both modes. |
| G2A-R11-03 | I | **RESOLVED** | `gpu_conditioning.py:30–32,71,84–88`, `checks.py:703–714`. The bfloat16 mixed `global_seq` fallback failed on the miniature and on released-model replay. The two conditioned images had errors of 31.37% and 24.74%. |
| G2A-R11-04 | I | **RESOLVED** | `forward.py:21–36,48`, `gpu_conditioning.py:58–69`. I reproduced round 11's bare-CUDA exception. The revised code selected the correct index and rejected aliases for the same GPU. I also verified resolved device arguments through the reference and pipeline calls using CPU stubs. |
| G2A-R11-05 | I | **RESOLVED** | `test_prompt_device.py:255–274`, `checks.py:820–826`. Both key-only and value-only comparison mutations now fail the regression. |
| G2A-R11-06 | I | **RESOLVED** | `test_prompt_device.py:277–288`. Removing `global_reference` failed at line 282. Changing either working-precision limit failed at line 284. |
| G2A-R10-03 | I | **PARTLY** | `checks.py:621–668,703–714`, `gpu_conditioning.py:30–32`. The original 5.44% anchoring loss is rejected. The restored mixed-batch comparison still accepts a complete bind fallback. See G2A-R12-02. |
| G2A-R10-04 | I | **PARTLY** | `checks.py:716–768`. The original 45.84% paired substitution and isolated positive infinity, negative infinity and NaN all fail. The reverse-direction gap remains. |

I repeated the original R11-01 replays through `real_batches` and `batch_control`, retaining the visibility counts and round-11 control statistics. I independently ran the supplied Gaussian replay too.

| Injected fault | Maximum cell error | R11 | R12 |
|---|---:|---|---|
| `sa_828454_crop_0` standalone bind loses text | 45.83% | Accept | Reject |
| `sa_828320_crop_0` standalone bind loses text | 51.55% | Accept | Reject |
| Same image's strongest bind cell loses text | 51.50% | Accept | Reject |
| Same image's strongest `global_seq` cell loses text | 63.21% | Accept | Reject |
| `sa_828876_crop_1` paired bind replaced by global | 27.26% | Accept | Reject |

Both clean replays passed.

## B. Change-set confirmation

**PART I and PART T — Confirmed.** Recursive comparison against `frozen_r11` found exactly five changed files.

- `tests/pixeltair/checks.py`
- `tests/pixeltair/forward.py`
- `tests/pixeltair/gpu_conditioning.py`
- `tests/pixeltair/mutations.py`
- `tests/pixeltair/test_prompt_device.py`

Production is byte-identical to `frozen_r10`. The reviewed source tree matches `frozen_r12b`, excluding Git metadata, reports and weights. `frozen_r12` differs only in `test_prompt_device.py`. Branch and base are `pixeltair-c1` and `722e4d1`.

## C. GPU acceptance findings

### G2A-R12-01 — PART I — MAJOR

`checks.py:84–103,754–768`

A standalone result can still lose a clearly measurable text effect and exclude itself from the projection check.

I replaced the standalone `global_seq` result of `sa_829003_crop_1` (`EMPLOYEES`, `ONLY`) with its saved no-text result. The paired result retained its conditioning and the visibility count remained 388.

| Measurement | Result |
|---|---:|
| Correct standalone text effect | 16.43% |
| Maximum cell discrepancy | 16.43% |
| Pooled median | 0.52% |
| Pooled p99 | 5.07% |
| Permitted p99 | 6.68% |
| Projection for image 6 | Omitted |
| Acceptance | **PASS** |

This image exceeds the check's own 15% clear-effect threshold. The opposite substitution is correctly rejected with share 0.0.

I repeated the substitution with three simulated pair-error distributions calibrated to the logged clean median, p99 and maximum. All three passed. The supplied uniform Gaussian background alone rejects this additional case because its control p99 is only about 0.54%, substantially below the measured 3.34%.

The paired tensors were not saved, so these are calibrated replays. This is a remaining round-11 defect, with no evidence of an actual production failure.

**Smallest fix** — Check the reverse direction when the paired effect is clear but the standalone effect is absent. In particular, reject a conditioned standalone output identical to its no-text control when the paired output demonstrates a clear effect. Add this 16.43% regression.

### G2A-R12-02 — PART I — MAJOR

`gpu_conditioning.py:27–32,71,84–88`, `checks.py:231–237,560–585,703–714`

The restored bfloat16 mixed-batch check accepts complete loss of bind conditioning on the released model.

I injected an inference-only bfloat16 fallback in `SLR.forward` that uses the plain prefix whenever a branch batch contains a sample without visible instance tokens. This models an incorrect fast-path decision for mixed batches.

Every `WORKING` check passed on the miniature in both modes. The inference result was bitwise identical to the no-text batch. `regions` missed the fault because its layer-by-layer verification enables gradients, bypassing the faulty inference path.

I then replayed the saved released-model tensors from `diagnosis/measure_bfloat16.pt`, without simulated noise.

| Mixed bind batch | Maximum cell error | R12 limit | Outcome |
|---|---:|---:|---|
| Correct | 5.89% | 15% | Pass |
| Entire batch falls back to plain | 9.13% | 15% | **Pass** |

On the miniature, round 9 accepted the clean case and rejected this mutation at 7.53%. Its original 5% threshold also rejects correct released-model measurements, so I would retain the revised numerical tolerance.

**Smallest fix** — In `batch_invariance`, obtain the plain output for the same batch and require each conditioned sample in this fixed fixture to differ from its corresponding plain output. The saved correct bind and global outputs satisfy that check. Add the inference-only fallback mutation.

### Other acceptance checks

I found no newly introduced false rejection on the supplied measurements. The real-pair maxima of 0.0604, 0.0595 and 0.0922 have substantial margin against 0.2. The exact position comparisons operate on matching encoding shapes. Device resolution and selection order are correct.

No round-11 check was removed. Relative to round 9, `independent_instances`, `causal_reference` and cross-batch positioned-vector comparisons remain float32-only in GPU acceptance.

## D. Test-coverage notes

### G2A-R12-03 — PART I — MINOR

`test_prompt_device.py:329–392,395–444`, `mutations.py:220`

The new single-cell regression does not independently protect the `global_seq` guard or its calibrated threshold. Its five faults fail first in bind or without text.

I independently changed `CELL_LIMIT` to 0.30 and separately disabled the maximum check for `global_seq` alone. The batch-control regression tests passed under both mutations. The higher threshold would admit the original 27.26% wrong-mode replay.

**Smallest fix** — Assert the required 0.2 limit and inject a fault confined to `global_seq`, with bind remaining correct.

**Verification boundary —** I confirmed the source comparisons, targeted CPU reproductions, 103 passing CPU tests and 283 killed mutations in the supplied logs, and identical numerical results across all three 54-check GPU runs. I found no production or training defect. I made no file changes, used no GPU and did not load the released base model. CUDA execution, peak memory and the unsaved real paired outputs remain independently unverified.

GATE2A_R12_PART_I_VERDICT: FAIL
GATE2A_R12_PART_T_VERDICT: PASS
