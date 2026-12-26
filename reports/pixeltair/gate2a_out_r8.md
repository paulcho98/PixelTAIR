<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Round 7 dispositions

| Finding | Part | Disposition | Evidence |
|---|---|---|---|
| G2A-R7-01 | PART I | **RESOLVED** | `tests/pixeltair/checks.py:52–58,626–637` now averages RGB channels and normalizes each image independently. Regression tests at `test_conditioning.py:246–266`. |
| G2A-R7-02 | PART T | **NOT RESOLVED** | `tests/pixeltair/gpu_training.py:44–69,219–220` rejects both original reproductions, but still permits overrides that defeat the named intervention. See G2A-R8-01. |
| G2A-R7-03 | PART T | **RESOLVED** | `tests/pixeltair/gpu_ocr.py:34–43,63–70,85–98` requires positive integer limits and reports the actual sample length. |
| G2A-R7-04 | PART T | **RESOLVED** | `tests/pixeltair/test_trainer.py:719–767` compares immutable snapshots immediately after restoration. All three new restoration mutations were caught independently. |

### PART I — Reproductions

Replayed using the archived `Canon_001_HR_crop_1` restoration through `Checks.batch_invariance()` at the 5% threshold.

| Controlled difference | Round 7 | Round 8 | Round 8 after BF16 rounding | Correct decision |
|---|---:|---:|---:|---|
| One-pixel shift in `SMOKING` cell `(12,4)` | 3.83% | 15.04% | 15.04% | Reject |
| Uniform RGB error in one cell | 4.00% | 16.00% | 15.99% | Reject |
| One-channel error down a column | 6.00% | 3.46% | 3.38% | Accept |

All measurements agreed with an independent float64 calculation within `1e-6`, including unbatched images, batches of one and batches with different image RMS values.

### PART T — Reproductions

Both original examples now raise `ValueError` before entering the smoke function.

- `--cell a1position text.position=false`
- `--cell a1l1 loss.ocr.ce=0.0 loss.ocr.feat=0.0`

Both were also rejected with `--prompt-device cuda:1 data.batch_size=1`.

## B. Change-set boundary — BOTH PARTS

**Confirmed.** Recursive comparison found exactly the seven stated changes under `tests/pixeltair/`. All other snapshot-covered files match.

The snapshot omits `scalesr/third_party/sensenova_u1/`. I independently verified all 12 files against commit `722e4d1`.

## C. Findings

**PART I — No new defect found.**

The corrected statistic works on the actual `[3,512,512]` float32 output shape returned by `Checks.run()` at `tests/pixeltair/checks.py:297–305`. I confirmed that `batch_invariance()` is its sole acceptance caller.

**PART T — One MAJOR acceptance defect remains.**

### G2A-R8-01 — PART T — MAJOR — Named position smoke can pass without exercising localization or position

**Files** — `tests/pixeltair/gpu_training.py:44–69,219–220,237–241`, `tests/pixeltair/recording.py:89–105,197–213`, `tests/pixeltair/checks.py:165–174,186–199`.

`check_definition()` validates the visibility and position switches but omits `text.dilate` and `text.prompt_dropout`.

An operator intending a 16-pixel margin could supply the following override.

```bash
python tests/pixeltair/gpu_training.py \
    --cell a1position \
    --output results/pixeltair/smoke/a1position \
    --prompt-device cuda:1 data.batch_size=1 text.dilate=16
```

Dilation is measured in **cells**. On the 16×16 grid, this makes every retained instance visible everywhere and gives every instance anchor `(0,0)`. The specification explicitly requires that anchor to be a no-op (`reports/pixeltair/spec_c1_localized_text.md:39–41,108–111`).

I replayed this command on CPU with the miniature generator, actual SA-Text data, released PARSeq, three optimizer steps, four-way accumulation and in-memory checkpoints.

- All 21 selected instances covered all 256 cells.
- The optimizer, intervention and reload checks passed.
- The script printed `ok     a1position`.
- On the fixed reload input, the output was bitwise identical to both position-disabled conditioning with the same dilation and ordinary all-visible conditioning without position.

This failure is independent of model size. The acceptance checks derive their expected regions from the overridden dilation.

Separately, `--cell a1l0 text.prompt_dropout=0.0` completed and printed `ok     a1l0`, although specification §4.3 explicitly defines A1 with prompt dropout `0.2`.

**Smallest fix** — Require `text.dilate == 0` and `text.prompt_dropout == 0.2` for the three named A1 smoke cells. Add both conflicting overrides to `test_trainer.py:693–706`. Preserve operational overrides.

All six documented smoke configurations in `docs/PIXELTAIR.md:32–37` passed configuration validation, including optional prompt-device and batch-size combinations. I substituted the unavailable converted DINOv3 file existence check and HFAID image preparation in memory for this configuration-only probe.

## D. Test-coverage notes

### G2A-R8-02 — PART T — MINOR — Diagnostic output count is untested

**Files** — `tests/pixeltair/test_data.py:408–434`, `tests/pixeltair/gpu_ocr.py:85–98`.

The regression checks the sample returned by `draw()` but never checks the printed sample size. I independently verified the current output is correct. Reverting only the printed count to `args.images` still passes `test_supervised_share()` and reports 120 images for a five-image sample.

**Smallest fix** — Capture the diagnostic output with a five-image fixture and `--images 120`, then assert that the summary reports five images.

**Checked and found correct — BOTH PARTS.** All five new mutations were independently caught in memory, and all 262 catalogue entries have unique source anchors. No files were modified, no GPU was used, and the 33 GB base model was not loaded.

GATE2A_R8_PART_I_VERDICT: PASS
GATE2A_R8_PART_T_VERDICT: FAIL
