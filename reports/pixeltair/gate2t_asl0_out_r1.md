<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. The new cell

**No production defect found.** The resolved configurations differ only in `paths.output_dir`, `text.mode`, `text.visibility` and `text.slot`. Both have `position: false`, prompt dropout 0.2 and zero OCR weights. The `asl0` text section matches oracle C1 plus dropout.

I verified reading order and user-slot insertion, causal encoding, per-sample temporal indexes, padding masks, released-prompt fallback and checkpoint metadata in `scalesr/models/text.py:135–156,171–215`, `backbone.py:73–118,172–209`, `slr.py:55–67` and `training.py:78–89`.

A miniature two-process CPU DDP probe with two 512×512 images per rank, four accumulation passes and unequal prompt lengths produced identical synchronized LoRA gradients on both ranks, exactly matching the mean of their independent gradients. Changing neighboring prompts produced float32 output differences below `9e-7` maximum.

## B. Smoke cell and protections

The allowlist and definition checks are equally tight for `asl0` and `a1l0`. Both passed the 73-setting regression sweep. All 18 additional prohibited overrides I tried were rejected.

**G2T-ASL0-01 — MAJOR — `tests/pixeltair/gpu_training.py:79–93,109–118`, `recording.py:257–260`**

The shared relocation exception for `train.init_weights` checks presence without verifying the released initialization.

- **Scenario.** `--cell asl0 train.init_weights=/work/pixeltair_runs/smoke_r16c/a1l1/weights/ema-step-0003.safetensors` passed configuration validation. I verified that this real checkpoint has matching architecture metadata, tensor keys and shapes, but different weights. The subsequent initialization check compares against that same supplied file. This permits an ordinary wrong-file selection to change the experiment advertised in the runbook.
- **Smallest fix.** Compare the initialization digest already recorded in `experiment` against the released SHA-256 for the named SA-Text smokes. Preserve relocation of identical files.

The actual submitted `asl0` smoke used the correct released digest.

## C. Reload check

I agree that **the reported failures were rounding noise**. My independent CPU recomputation from both diagnostic tensor archives gave the following ranges.

| Measurement | Recomputed range |
|---|---:|
| Branch float32 share, 24 observations | 0.99107–1.00253 |
| `asl0` float32 share, 4 observations | 0.99216–0.99947 |
| Branch bfloat16 share, 72 observations | 0.68331–1.22351 |
| Branch bfloat16 training against itself | 0.58298–1.13247 |

I reproduced `0.737997`, `0.969744` and `0.754438` with the saved TF32-enabled outputs. The matched float32 text-effect cosine similarity was at least 0.99959.

The float32 limits have convincing empirical margin. `strict_float32()` disables TF32, the prompt cache is rebuilt, and neither converted model is subsequently needed in bfloat16. Complete loss of text fails the new comparison.

**G2T-ASL0-02 — MAJOR — `tests/pixeltair/checks.py:224–241`, `gpu_training.py:187–230`**

The comparison can accept a different checkpoint whose text effect remains sufficiently aligned.

- **Scenario.** Replaying real `a1l0` training outputs from step 10 against reloaded outputs from step 3 gave bfloat16 share `0.79465` and float32 share `1.00406`. Both discrepancy ratios passed. The replay used the logged LoRA RMS for the unavailable untrained control. The old share limit rejected this pair. Independently, the miniature `asl0` smoke's actual `compare()` accepted a loader returning the non-EMA checkpoint instead of EMA, despite differences in all 42 LoRA and four VES tensors.
- **Smallest fix.** Verify loaded adapter and VES tensor identity against the intended EMA before merging, or compare fingerprints of the merged generation weights and VES against an independently merged reference. Retain the numerical conditioning checks.

The widening also sacrifices sensitivity to partial bfloat16-only attenuation. Halving the observed 30-step `a1l0` bfloat16 effect while retaining the correct float32 effect passes at `0.48334`. I found no evidence that production actually does this.

## D. Trained versus EMA weights

**No conditioning-training defect established.** Replacing one word with another of equal token length changed the synchronized LoRA gradient by 0.229% in my miniature DDP probe. Both conditioning modes produced text-dependent gradients, with frozen prompt parameters remaining gradient-free.

The smoke uses one warmup step. The first optimizer update has zero learning rate, subsequent updates use `1e-4`, and the log reports the post-scheduler rate (`scalesr/trainer.py:230–241,265–269`). EMA retains approximately 98.0% and 94.2% of its initial coefficient after 10 and 30 updates.

The measured reduction in trained-weight text effect is consistent with short, noisy training. Its cause and implications for restoration fidelity remain unestablished.

## E. Change-set boundary

**Confirmed.** Exactly the seven stated source/configuration/documentation files differ from `frozen_r15`. The reviewed source tree matches `frozen_r16c`. Production code matches `frozen_r10` byte-for-byte. The working tree also contains an ignored Python bytecode cache and the separate reports directory.

## F. Test-coverage notes

**G2T-ASL0-03 — MINOR — `tests/pixeltair/recording.py:63–70,92–106`, `test_trainer.py:156–179`**

The global-sequence gradient hook watches columns after position 374. The sentence starts at 364. For a nine-token addition, I verified that every watched column belongs to the original chat suffix. A positive gradient there alone cannot establish sensitivity to sentence content. Add a paired equal-length word-substitution gradient regression for `asl0`. The independent CPU probe confirmed that sensitivity exists today.

**G2T-ASL0-04 — MINOR — `docs/PIXELTAIR.md:24–25,38`**

The opening hardware statement claims one 48 GB GPU suffices for the training smoke, contradicting the later split-device instruction. The retained float32 base parameters alone require approximately 63 GiB. Explicitly list text-enabled training smokes among the two-card exceptions.

**Verification summary.** Production conditioning and the rounding-noise diagnosis checked out. I verified the supplied successful CPU, mutation and GPU logs, but did not independently execute CUDA, NCCL or the full-size two-image-per-GPU configuration. No files were modified and no base checkpoint was loaded into a model.

GATE2T_ASL0_R1_VERDICT: FAIL
