<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Round 6 dispositions

| Finding | Part | Disposition | Evidence |
|---|---|---|---|
| G2A-R6-01 | I | **RESOLVED** | `tests/pixeltair/test_data.py:270–306` checks ordered Real-Text coordinates, occupied cells and invalid metadata. |
| G2A-R6-02 | T | **RESOLVED** | `tests/pixeltair/test_ocr.py:385–404` independently pins the ordered vocabulary, special tokens and encode/decode mappings. |
| G2A-R6-03 | Both | **RESOLVED** | `tests/pixeltair/checks.py:557–590` checks an unoccupied minimum-coordinate anchor and both rotary bands across layers. Both A1 YAML comments are corrected at line 29. |
| G2A-R6-04 | T | **RESOLVED** | `tests/pixeltair/recording.py:76–79`, `tests/pixeltair/test_trainer.py:338–375` independently associate target pixels with original annotations and check both conditioning and supervision. |
| G2A-R6-05 | T | **RESOLVED** | `tests/pixeltair/test_ocr.py:407–433` checks the sampling coordinates and gradient support of a bent strip. |
| G2A-R6-06 | I | **RESOLVED** | `tests/pixeltair/test_conditioning.py:328–350` checks conflicting first vertices, minimum-x tie-breaking, reversed input order and both slots. |
| G2A-R6-07 | T | **RESOLVED** | `tests/pixeltair/gpu_ocr.py:34–40,56`, `tests/pixeltair/test_data.py:130–159` validate the canonical exclusion digest and training split before sampling. |

I independently replayed all nine newly catalogued mutations in memory. Their intended checks caught all nine. I also verified that all 257 catalogue entries match exactly one source location each. I did not rerun the filesystem-writing mutation sweep.

## B. Production freeze

**Confirmed, with one snapshot qualification.**

Recursive comparison found identical production sources, scripts, documentation, `train.py` and `pyproject.toml`. The only configuration differences are the two stated comments in `configs/pixeltair/a1l0.yaml:29` and `a1l1.yaml:29`.

The snapshot omits `scalesr/third_party/sensenova_u1/`, as documented in the preceding review. I independently verified all 12 files in that directory against commit `722e4d1`.

Nine files under `tests/pixeltair/` changed.

## C. Findings

**Part I production code — No defect found.** One MAJOR defect remains in GPU acceptance.

**Part T production code — No defect found.** One MAJOR defect remains in GPU acceptance.

I treated the explicit planner decision in `reports/pixeltair/gate2a_prompt_r3.md:26–31` as superseding the older `--limit` and `--shard` wording in spec §4.4.

### G2A-R7-01 — I — MAJOR — GPU batch-invariance acceptance measures the wrong dimension

**Files:** `tests/pixeltair/checks.py:52–57,625–635`, `tests/pixeltair/gpu_conditioning.py:22,32,36–44`

`batch_invariance()` passes individual `[3,512,512]` images to `close_images()`. After pooling, the tensor has shape `[3,16,16]`. Calling `.mean(1)` averages over the sixteen spatial rows, although the intended statistic is the maximum RMS error of an individual RGB cell.

Consequently, localized errors are diluted. The check can also reject outputs that satisfy its advertised tolerance.

**Reproduction.** I exercised the unchanged acceptance method with controlled output tensors, including an archived ScaleSR restoration of `Canon_001_HR_crop_1`.

| Output difference | Actual maximum cell error | Reported error | Acceptance at 5% |
|---|---:|---:|---|
| One-pixel horizontal shift in `SMOKING` cell `(12,4)` | 15.04% | 3.83% | Incorrectly passes |
| Uniform RGB error in one cell | 16.00% | 4.00% | Incorrectly passes |
| One-channel error across one column | 3.46% | 6.00% | Incorrectly fails |

This is an error in the acceptance statistic itself. It applies directly to the real model's output dimensions. No production mutation is required.

**Smallest fix.** Average the channel dimension using `.mean(-3)` after pooling. Add regression cases for both false acceptance and false rejection.

### G2A-R7-02 — T — MAJOR — Training smoke can certify the wrong experimental cell

**Files:** `tests/pixeltair/gpu_training.py:36–43,171–196,208–214`, `tests/pixeltair/recording.py:197–241`

The smoke selects the requested experimental cell, then applies arbitrary configuration overrides. All subsequent intervention checks derive their expectations from that overridden configuration. The final success message still names the originally requested cell.

This allows an ordinary override mistake to produce a successful acceptance result for an intervention that was never exercised.

**Reproduction.** Consider a shared override retained while running the six-cell smoke loop.

```bash
python tests/pixeltair/gpu_training.py \
    --cell a1position --output results/pixeltair/smoke/a1position \
    --prompt-device cuda:1 data.batch_size=1 text.position=false
```

I verified that the resulting effective configuration is identical to `a1l1` with the same operational settings.

I then replayed the smoke on CPU with the miniature generator, actual SA-Text data, released PARSeq, three optimizer steps, four-way accumulation and in-memory checkpoints. The conditioning checks, optimizer checks and reload comparison succeeded. The script printed:

```text
ok     a1position
```

Position was disabled throughout.

Likewise, `--cell a1l1 loss.ocr.ce=0.0 loss.ocr.feat=0.0` resolves to A1L0. The smoke has no independent check requiring OCR supervision for the requested A1L1 cell.

The result-label discrepancy is independent of model size and GPU execution.

**Smallest fix.** After resolving overrides, validate the defining intervention settings against `args.cell` before training. Preserve operational overrides such as device, paths and batch size. Reject conflicting intervention overrides or explicitly label those runs as custom experiments without awarding the named acceptance result.

### G2A-R7-03 — T — MINOR — OCR diagnostic accepts invalid limits and reports requested sample size

**Files:** `tests/pixeltair/gpu_ocr.py:24–31,51–56,71–85`

The diagnostic accepts nonpositive `--max-instances` values that the trainer rejects. It also samples at most the dataset length while printing the requested number of images.

**Reproduction.** The first image of the deterministic 2,000-image sample had 14 readable instances in my released-PARSeq probe. Passing `--max-instances -1` makes `supervision()` report **−1 supervised instance** for that image. Requesting 120,000 images would report 120,000 despite sampling 118,343.

These are optional diagnostic argument errors. The documented defaults and the experiment trainer are unaffected.

**Smallest fix.** Require positive integer limits and print the actual sample length.

## D. Test-coverage notes

### G2A-R7-04 — T — MINOR — Resume tests do not independently establish numerical state restoration

**Files:** `tests/pixeltair/test_trainer.py:517–545,571–619`, `scalesr/checkpoint.py:91–118`

The existing resume tests establish continuation, configuration compatibility and inference reload. They do not independently compare the optimizer moments, scheduler states and EMA immediately after restoration. A regression that reinitialized optimizer moments could therefore escape these assertions.

I verified the current implementation using an in-memory miniature checkpoint round trip. The generator, discriminator, both optimizers, both schedulers and EMA matched exactly after restoration. I also independently checked the EMA update equation over three steps.

**Smallest fix.** Capture those states before saving and compare them immediately after `load_checkpoint`, before the next optimizer step.

---

**Checked and found correct.** CPU probes confirmed bitwise miniature baseline and empty-branch equivalence against `722e4d1` at 512 and 640, conditioning semantics, nine distinct oracle outputs, canonical manifest counts, C5 permutation accounting, the source-disjoint 118,343-image split, all 18 single-process OCR checks with released PARSeq, strict DINOv3 feature agreement and miniature training/reload. No files were modified, no GPU was used, and the 33 GB base model was not loaded. GPU execution and memory headroom remain unverified.

GATE2A_R7_PART_I_VERDICT: FAIL
GATE2A_R7_PART_T_VERDICT: FAIL
