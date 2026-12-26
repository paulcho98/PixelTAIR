<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Round 8 dispositions

| Finding | Disposition | Evidence |
|---|---|---|
| G2A-R8-01 MAJOR | **RESOLVED** | `tests/pixeltair/gpu_training.py:55–112,240–265` compares the resolved configuration against the named cell’s reference. Regression tests at `tests/pixeltair/test_trainer.py:696–739`. |
| G2A-R8-02 MINOR | **RESOLVED** | `tests/pixeltair/test_trainer.py:742–762` captures the diagnostic summary and requires five images. The test caught an in-memory mutation restoring the incorrect count at `tests/pixeltair/gpu_ocr.py:98`. |

Both round 8 reproductions raised `ValueError` before entering `smoke()`.

- `--cell a1position text.dilate=16`
- `--cell a1l0 text.prompt_dropout=0.0`

Both were rejected in all four combinations of the optional prompt-device and batch-size arguments.

## B. Change-set boundary

**Confirmed.** Recursive comparison found exactly two changed files, `tests/pixeltair/gpu_training.py` and `tests/pixeltair/test_trainer.py`.

The snapshot omits `scalesr/third_party/sensenova_u1/`. All 12 files independently matched commit `722e4d1` byte-for-byte.

## C. New defects

**No BLOCKER or MAJOR found.**

All 24 documented configuration combinations from `docs/PIXELTAIR.md:32–37` passed through the CLI and reached the smoke entry point.

An independent sweep across all six cells rejected all 360 single-setting changes outside the operational allowlist, including removal or addition of relocatable inputs. Configuration validation rejected 49 and `check_definition()` rejected 311. Relocations preserving input presence succeeded. I found no non-allowlisted experiment-changing override that passed.

These CPU-only probes simulated the missing converted DINOv3 file’s existence and HFAID image preparation in memory. Relocatable inputs are checked for presence, as specified, without comparing file contents.

## D. Test-coverage notes

### G2A-R9-01 — MINOR — The allowlist test shares its expected exceptions with the implementation

**Files** — `tests/pixeltair/test_trainer.py:720–733`, `tests/pixeltair/gpu_training.py:56–72`.

`check_every_setting()` derives its expected exceptions from the implementation. Its additional assertions permit arbitrary `train.*` and `data.*` entries.

**Concrete scenario:** I added `train.seed` to `OPERATIONAL` in memory. The modified guard accepted `--cell a1position train.seed=7`, and both smoke override tests still passed. The actual, unmodified implementation correctly rejects this override.

**Smallest fix** — Assert the exact expected operational and relocatable sets independently in the regression test.

**Checked and found correct:** Both round 8 fixes, all documented smoke configurations, and the current override restrictions. No files were modified, no GPU was used, and the 33 GB base model was not loaded.

GATE2A_R9_PART_T_VERDICT: PASS
