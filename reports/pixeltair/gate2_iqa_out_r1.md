<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Equivalence to UniT

**Correct.** `scripts/iqa/unit_iqa.py:26–36,71–104,145–153` matches UniT’s `Full` computation.

- `DiT4SR/initialize.py:184–274` pairs sorted LQ, HQ and annotations by ID. `test/test.py:325–339,420–447` opens HQ directly as RGB, resizes only LQ, generates a 512² PIL image and applies AdaIN colour correction before saving. Both run configs specify AdaIN. Reloading that lossless PNG against the manifest HQ reproduces the metric inputs.
- I verified all 1,847 HQ files byte-for-byte against the available UniT dataset copies. All pairs are 512² RGB.
- Tensor conversion, range, argument order, per-image reduction and arithmetic averaging agree. The scorer retains full precision as specified.

Installed pyiqa 0.1.14.1 defaults agree with UniT.

| Metric | Verified definition |
|---|---|
| PSNR | RGB MSE, range 1, epsilon 1e-8 |
| SSIM | `ssimc`, RGB, no downsampling, 11×11 Gaussian window |
| LPIPS | AlexNet, version 0.1 |
| DISTS | Pretrained VGG16 |
| NIQE | Rounded YIQ luminance, two scales, complete 96² blocks covering 480² |
| MANIQA | KonIQ, scale 0.8, 20 deterministic 224² crops |
| MUSIQ | KonIQ10k, 32² patches at original resolution and 224/384 scales |
| CLIPIQA | RN50, five prompt pairs, no input crop or resize |

The networks run in evaluation mode. No stochastic evaluation crops were found.

Both Gate 1 corrections are right. Original and resumed run logs identify `dit4sr_env`. The installed PSNR returned **80.0 dB** for identical images in my CPU probe.

## B. Acceptance evidence

**G2-IQA-01 — MAJOR — `tests/pixeltair_iqa/compare_with_unit_records.py:53–64`.** The comparison can pass disagreement under A1. I reproduced two false passes using in-memory copies of the SA-Text CSV.

- Changing `sa_827563_crop_0` LPIPS to `0.29280000925064087` and updating the CSV mean produced recorded `0.249241` and recomputed `0.249242`. The checker printed `equal` and exited zero. UniT’s own summation order and formatting yield `0.249242`.
- Twelve SSIM differences of alternating sign and magnitude `0.0010000005` gave an actual qualifying share of 98.8%. The checker reported 100% because of its added `1e-9`.

**Smallest fix:** Accumulate four-decimal values in sorted record-filename order exactly as `reaggregate_img_metrics.py:59–81` does, compare the six-decimal formatted results directly, and use decimal arithmetic for the per-image threshold. I verified that this passes both genuine files and rejects both counterexamples.

**G2-IQA-02 — MINOR — `compare_with_unit_records.py:36–42,65–67`.** Duplicate CSV IDs silently overwrite earlier rows, and the supplied `mean` row is only printed. Truncating the final CLIPIQA mean to `0.6` still produced `PASSED`. Reject duplicate IDs and verify the final row against the full-precision per-image average.

**Independent evidence check.** I parsed the record headers and `Full` cells independently, checked exact ID sets and counts, and recomputed both averages.

| Metric | Real-Text full precision | Record mean | SA-Text L2 full precision | Record mean |
|---|---:|---:|---:|---:|
| PSNR | 24.093124 | 24.093125 | 20.774451 | 20.774450 |
| SSIM | 0.789157 | 0.789156 | 0.591332 | 0.591329 |
| LPIPS | 0.271806 | 0.271805 | 0.249241 | 0.249241 |
| DISTS | 0.220986 | 0.220984 | 0.160867 | 0.160866 |
| NIQE | 7.447334 | 7.447335 | 4.744803 | 4.744803 |
| MANIQA | 0.419073 | 0.419071 | 0.486148 | 0.486150 |
| MUSIQ | 58.334664 | 58.334664 | 69.885507 | 69.885505 |
| CLIPIQA | 0.570588 | 0.570588 | 0.649319 | 0.649320 |

All **14,776 values** agree at four decimals, with maximum absolute difference below 0.00005. All 16 record-rounded averages reproduce `metric_reagg.csv` using UniT’s summation. The printed Real-Text row matches throughout. The Real-Text repeat is byte-identical. The alternative environment and TF32-off results substantiate the reported discrepancies.

## C. Silent-error risks

**G2-IQA-03 — MINOR — `unit_iqa.py:57,73–75`.** Extra uppercase `.PNG` files are ignored, and restored images of other modes are silently converted. Palette colours expand, greyscale replicates, alpha is discarded, and a 16-bit greyscale value of 32768 became white in my probe. For broader use, reject unexpected restored-image formats and detect PNG extensions case-insensitively while requiring exact expected filenames.

All ten intended oracle folders passed independent filename, manifest-hash, sidecar, completion-count and PNG-header checks. All 9,235 restored images are 512², eight-bit RGB. Manifest order is preserved, including SA-Text’s differing order. Missing, extra lowercase PNGs, duplicate IDs, size mismatches and existing outputs are refused.

`unit_iqa.py:78–87,117–141` correctly rejects non-CUDA devices and enables both TF32 flags. Older CUDA hardware or an external TF32 override remains a portability limitation.

`unit_iqa.py:145–163` delays output until scoring finishes and uses exclusive creation. Interrupted writes can leave partial files, which reinforces G2-IQA-02.

## D. Tests

**G2-IQA-04 — MINOR — `tests/pixeltair_iqa/test_unit_iqa.py:35–47,63–79`.** Both clean fixtures are black and all stubs are symmetric, so swapped references or reversed metric arguments could escape the tests. Give the clean images distinct values and include an asymmetric stub.

All **12 CPU tests passed**. They cover the claimed refusals, tensor conversion, nonfinite results and provenance. Add the acceptance counterexamples from B as regression tests.

## E. Notes

The full acceptance files hash to `frozen_r21`. I verified its diff against `frozen_r21b` preserves the scoring computation. The five-image GPU evidence hashes to `frozen_r21b` and matches all 40 corresponding full-run values exactly. The cached RN50 checksum also matches pyiqa’s expected digest.

The scorer and supplied numerical evidence check out. I could not independently execute CUDA metrics or verify hardware-level TF32 execution. The failure is confined to the acceptance checker’s demonstrated false passes. No repository files were modified.

GATE2_IQA_R1_VERDICT: FAIL
