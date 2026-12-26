<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Production fix

**PART I and PART T — No production findings.** The fix is correct for the documented paths.

- `scalesr/models/text.py:24–51,75–95` preserves the causal mask values. The rectangular instance mask uses the correct diagonal offset, including padding and both attach points. The CUDA context restores the previous device on normal and exceptional exits.
- I found no remaining reachable instance of the unsafe CPU scalar tensor operation in either production path. The other upstream mask constructors are bypassed.
- **CPU bitwise equality confirmed.** I independently reproduced inference at 512 and 640 against `722e4d1`, all three inference modes against round 9, and two training steps for HFAID, A0L0, A1L1 with position and global_seq with OCR. All 46 model tensors and 46 EMA tensors matched in each training comparison. Checkpoint writes were captured in memory.

## B. Change-set confirmation

**PART I and PART T — Confirmed.** Exactly the six stated files changed. The supplied snapshot omits `sensenova_u1`, which I separately verified against the base commit and the complete frozen round 9 tree.

## C. GPU acceptance

### G2A-R10-01 — PART I — MAJOR
`docs/PIXELTAIR.md:28–30,63`, `tests/pixeltair/gpu_conditioning.py:49–55`

The documented acceptance command requires a manifest that the runbook only creates later, in the oracle section. I reproduced `FileNotFoundError` for the default path in this checkout. A correct implementation fails before check 1.

**Smallest fix:** Run `scripts/build_manifests.py` before `gpu_conditioning.py` in the acceptance instructions.

### G2A-R10-02 — PART I — MAJOR
`tests/pixeltair/gpu_conditioning.py:46–57`, `tests/pixeltair/checks.py:717–718`, `tests/pixeltair/forward.py:34–40`

The script assumes the generator device is already current. With `--device cuda:1 --prompt-device cuda:0` and CUDA device 0 current, `busy_prompts` necessarily fails its assertion. The unmodified reference subprocess can also encounter the original unsafe mask operation.

**Smallest fix:** Explicitly select the generator CUDA device in the acceptance process and in each reference subprocess before loading the model.

### G2A-R10-03 — PART I — MAJOR
`tests/pixeltair/gpu_conditioning.py:26,76–87`, `tests/pixeltair/checks.py:557–618`

Moving the entire `position` check to float32 removes exact bfloat16 anchor verification. A bfloat16-only loss of anchoring can pass every remaining relevant check because binding still changes the output.

I reproduced this mutation on the miniature. The maximum cell error reached 5.44%, all five bfloat16 `EXACT` checks passed, the previous position check rejected it, and the float32 suite passed.

The previous bfloat16 `all_visible`, `explicit_attention` and `global_reference` checks also disappear despite passing on the released weights.

**Smallest fix:** Retain those three checks at their previous working-precision limits and retain the exact portions of `position` in bfloat16. Move only the rounding-sensitive comparisons to float32.

### G2A-R10-04 — PART I — MAJOR
`tests/pixeltair/checks.py:64–74,666–685`

Pooling all 2,048 cells permits a substantially wrong individual image to pass. Using the saved released-model outputs, I substituted the no-text result for the bind result of `sa_828454_crop_0`. With 0.52% error in the other images, the pooled median was 0.52% and p99 was 2.77%, both passing the recorded control limits despite a **45.84% maximum cell error**. An isolated infinite pixel can also pass the quantile checks.

**Smallest fix:** Require finite outputs before aggregation and supplement the pooled statistics with a calibrated per-image check for lost conditioning.

The float32 limits have reasonable headroom against the supplied measurements. Device placement, cache rebuilding, tensor shapes and estimated memory consumption look sound for two 48 GB cards. The mask guard, binding perturbations and gradient checks remain effective against ordinary mask corruption and lost binding.

## D. Test-coverage notes

### G2A-R10-05 — PART I — MINOR
`tests/pixeltair/test_prompt_device.py:231–244`

The busy-prompt negative test corrupts the mask itself. It would still pass if the independent key/value comparison were accidentally removed.

**Smallest fix:** Add a case returning incorrect cached values while preserving the correct causal mask.

**Verification boundary:** I ran read-only CPU probes and inspected the supplied GPU diagnostics. I verified mask geometry, rejection of both saved corrupted masks, device-context simulation and numerical parity. I could not independently verify CUDA execution, peak GPU memory or the revised end-to-end GPU acceptance run.

GATE2A_R10_PART_I_VERDICT: FAIL
GATE2A_R10_PART_T_VERDICT: PASS
