<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Disposition of earlier findings

| Finding | Part | Disposition | Evidence |
|---|---|---|---|
| G2A-R10-01 | I | **RESOLVED** | `docs/PIXELTAIR.md:30–31`, `scripts/build_manifests.py:101–113`, `tests/pixeltair/gpu_conditioning.py:52–60`. I reproduced the missing manifest, then ran the documented build with writes captured in memory. All four manifests matched the supplied files byte-for-byte. The default acceptance path loaded all eight images. |
| G2A-R10-02 | I | **RESOLVED** | `tests/pixeltair/forward.py:21–27,38–45`, `gpu_conditioning.py:55–62`, `checks.py:171–192`. Device selection precedes loading in all three processes. The CPU ordering test passed. Both indexed GPU orders passed in the supplied logs. There is a separate unindexed-device regression below. |
| G2A-R10-03 | I | **PARTLY** | `tests/pixeltair/gpu_conditioning.py:29–30,81–92`, `checks.py:604–655`. I reproduced the original bfloat16 mutation and its **5.44%** maximum cell error. The revised `position` rejects it at line 642 in both modes. All three requested numerical checks are restored. Some working-precision failures previously detected by round 9 still escape. |
| G2A-R10-04 | I | **PARTLY** | `tests/pixeltair/checks.py:78–98,703–760`. The original substitution for `sa_828454_crop_0` reproduced 45.84% maximum error, 0.52% median and 2.77% p99. The new share was 0.0 and failed. Isolated positive infinity, negative infinity and NaN also failed. Substantial wrong results still pass in the opposite direction and within individual cells. |
| G2A-R10-05 | I | **RESOLVED** | `tests/pixeltair/test_prompt_device.py:254–268`, `checks.py:803–811`. The new negative test passed with an intact mask and corrupted cached values. Removing the comparison is killed by the mutation at `mutations.py:219`. |
| G2A-R9-01 | T | **RESOLVED** | `tests/pixeltair/test_trainer.py:718–731`. I independently added `train.seed` to `OPERATIONAL` in memory. The guard then accepted `--cell a1position train.seed=7`, and the revised test rejected the mutation at line 726. The unmodified guard rejects the override. |

## B. Change-set confirmation

**PART I and PART T — Confirmed.** Recursive comparison against `frozen_r10` found exactly seven changed files.

- `docs/PIXELTAIR.md`
- `tests/pixeltair/{checks,forward,gpu_conditioning,mutations,test_prompt_device,test_trainer}.py`

Independent comparisons of `scalesr/`, `scripts/`, `configs/` and `train.py` found no differences. The reviewed tree also matches `frozen_r11` excluding Git metadata, reports and weights. The branch and base are `pixeltair-c1` and `722e4d1`.

## C. GPU acceptance findings

### G2A-R11-01 — PART I — MAJOR

`tests/pixeltair/checks.py:65–98,741–753`

The per-image check selects qualifying images from the standalone result itself. A standalone result that loses conditioning can therefore exclude itself from comparison. The projection also permits substantial localized errors within qualifying images.

I replayed the saved released-model outputs through `batch_control`, preserving the expected visibility counts and using the round-10 reproduction's control statistics and 0.52% background error.

| Injected bfloat16 fault | Maximum cell error | Outcome |
|---|---:|---|
| `sa_828454_crop_0` standalone bind replaced by no-text, paired bind correct | 45.83% | PASS, image omitted from shares |
| `sa_828320_crop_0` standalone bind replaced by no-text, paired bind correct | 51.55% | PASS, image omitted from shares |
| `sa_828320_crop_0` strongest bind cell replaced by its no-text result | 51.50% | PASS, share 0.803 |
| Same image's strongest `global_seq` cell replaced by its no-text result | 63.21% | PASS, share 0.765 |
| `sa_828876_crop_1` paired bind result replaced by its `global_seq` result | 27.26% | PASS, share 0.895 |

These are acceptance failures on replayed outputs. I found no evidence that production generated these faults during the supplied runs.

**Smallest fix** — Retain the pooled statistics and projection, and add a calibrated maximum cell-error guard for the real pairs in bfloat16, including the control. A candidate limit of 0.20 separates all five examples from the measured pair maxima of 0.0595, 0.0922 and 0.0604 (`diagnosis/final_bf16.log:21–27`). Add a regression for the reversed substitution.

### G2A-R11-02 — PART I — MAJOR

`tests/pixeltair/checks.py:595–655`, `tests/pixeltair/gpu_conditioning.py:29–30,81–92`

The exact bfloat16 `position` checks verify unchanged values and temporal bands for a single multi-instance sample. For the heterogeneous batch, lines 645–655 check only the spatial key bands. The standalone comparison that previously checked the remaining vectors runs exclusively in float32 on the GPU.

I reproduced two mutations on the miniature.

- Zeroing positioned instance values only for bfloat16 batches of multiple samples passed all nine `WORKING` checks in both modes. One cached value tensor's norm changed from 32.67 to zero. The round-9 `position` rejected it with relative vector error 1.0.
- Skipping anchoring only when the bfloat16 encoder receives one instance passed both working-precision modes and the float32 position checks. Round 9 rejected it with relative vector error 0.899. The miniature's maximum output cell error was 5.66%.

The second case is relevant to ordinary oracle use. I counted 504 images in the SA-Text-test manifest having exactly one eligible instance with a nonzero anchor.

**Smallest fix** — In `position`, compare values and temporal key bands exactly before and after anchoring for every `moved_batch` case. Add the same exact spatial comparison for one standalone nonzero anchor. Keep the noisy cross-batch vector comparison in float32.

### G2A-R11-03 — PART I — MAJOR

`tests/pixeltair/gpu_conditioning.py:29–43,81–92`, `tests/pixeltair/checks.py:468–492,690–701`

The previous bfloat16 mixed-batch invariance check remains absent. All eight selected real images have usable text. The working-precision `global_reference` also uses two nonempty samples.

I injected a bfloat16-only `global_seq` fallback to the plain path whenever any sample has no instances. Neither working-precision mode encountered that condition. The float32 check passed. Round 9 rejected the mutation on the miniature.

I also replayed the corresponding saved released-model plain batch against the standalone global outputs from `diagnosis/measure_bfloat16.pt`. Round 9 rejected the first image with **31.37%** maximum cell error. The second conditioned image had 24.74% error.

This gap was introduced in round 10 and remains in round 11. The CPU miniature still exercises it at `test_conditioning.py:80–85`.

**Smallest fix** — Restore bfloat16 `batch_invariance` with a separate calibrated cell tolerance. The corrected-mask measurements peaked at 0.05892 across repeated runs (`diagnosis/final_bf16.log:17–20`). A 0.15 limit would distinguish the reproduced fault with considerable margin.

### G2A-R11-04 — PART I — MAJOR

`tests/pixeltair/forward.py:21–27`, `tests/pixeltair/gpu_conditioning.py:55–60`

`--device cuda --prompt-device cuda:1` now raises `ValueError` in `torch.cuda.set_device` before loading anything, even when the current GPU is 0 and the requested devices are distinct. I reproduced the exception with CUDA backend calls blocked.

I could not substantiate the claim that round 10 necessarily failed later in `busy_prompts`. `scalesr/models/backbone.py:179` places the IDs on the selected device, and round 10's `checks.py:290` obtains the device from that tensor. With simulated resolved placements `cuda:0` and `cuda:1`, the original assertion at line 718 passed.

The documented indexed invocations are unaffected.

**Smallest fix** — Resolve an unindexed CUDA generator to the current CUDA index before comparing devices and selecting it, or leave the current device unchanged for bare `cuda`. Add a CPU device-selection regression for that spelling.

### Other acceptance checks

I found no further regression against round 10. The restored bfloat16 comparisons have reasonable margins. The measured `all_visible`, `explicit_attention` and `global_reference` errors were 0.00508, 0.00569 and 0.203 against limits 0.05, 0.05 and 0.5. Float32 `position_alone` and `batch_exact` also have substantial headroom.

The hook correctly reads `args[1]` and the `visible` keyword supplied at `scalesr/models/backbone.py:118,137`. I verified its counts on the miniature with the eight real inputs. It verifies visible token counts, without establishing token identity.

The sequential reference processes, in-place dtype conversion, rebuilt prompt cache and detached outputs look compatible with the two 48 GB cards. The diagnostic allocation was 31,418 and 33,295 MiB in float32 (`diagnosis/measure_float32.log:3`).

Compared with round 9, `independent_instances`, `causal_reference`, standalone positioned-vector comparisons and synthetic mixed-batch invariance remain float32-only in GPU acceptance. The original 5% limit was demonstrably too tight for those bfloat16 comparisons.

## D. Test-coverage notes

### G2A-R11-05 — PART I — MINOR

`tests/pixeltair/test_prompt_device.py:254–268`, `tests/pixeltair/checks.py:806–807`

The new negative test corrupts a cached value only. I changed the comparison in memory to inspect values exclusively, skipping every key. The test still passed. The current implementation correctly compares both.

**Smallest fix** — Run the negative case twice, corrupting a key and a value independently.

### G2A-R11-06 — PART I — MINOR

`tests/pixeltair/test_prompt_device.py:271–277`, `tests/pixeltair/gpu_conditioning.py:29–30`

The working-precision regression derives its entire expected check list from the script. Removing `global_reference`, for example, removes it from this regression automatically.

**Smallest fix** — Assert the independently specified required working-precision set before iterating over it.

**Verification boundary —** I confirmed the tree comparisons, targeted CPU reproductions, 102 passing CPU tests and 275 killed mutations in the supplied logs, and identical numerical results across both 52-check GPU runs. I found no production defect. I made no file changes, used no GPU and did not load the released base model, so CUDA execution and peak memory remain independently unverified.

GATE2A_R11_PART_I_VERDICT: FAIL
GATE2A_R11_PART_T_VERDICT: PASS
