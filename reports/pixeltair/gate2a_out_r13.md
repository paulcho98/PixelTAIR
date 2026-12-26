<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Disposition of earlier findings

**PART I — All three round-12 reproductions are resolved.** Additional probes found four acceptance defects. I found no production or training defect.

File references are relative to `tests/pixeltair/` unless otherwise indicated.

| Finding | Part | Disposition | Evidence |
|---|---|---|---|
| G2A-R12-01 | I | **RESOLVED** | `checks.py:95–108,852–865`. The standalone `global_seq` substitution now fails independently on the projection and exact-output checks. |
| G2A-R12-02 | I | **RESOLVED** | `checks.py:119–126,395–421,820–835`. The original inference-only fallback fails on the miniature and released-model replay, including with watching disabled. |
| G2A-R12-03 | I | **RESOLVED** | `test_prompt_device.py:555–585`, `mutations.py:269–270`. Both original mutations fail the regression. |
| G2A-R11-01 | I | **PARTLY** | `checks.py:83–108,867–882`. All five original substitutions fail. Substantial single-cell losses within images with clear effects still pass. See G2A-R13-03. |
| G2A-R10-03 | I | **PARTLY** | `gpu_conditioning.py:32–34,88–99`, `checks.py:738–785`. Exact anchoring and the original working-precision comparisons are restored. Working-precision conditioning losses remain possible under G2A-R13-01 and G2A-R13-04. |
| G2A-R10-04 | I | **PARTLY** | `checks.py:843–881`. Finite-output checks and the original 45.84% substitution are protected. The per-image acceptance gaps under G2A-R13-02 and G2A-R13-03 remain. |

### Repeated reproductions

**G2A-R12-01.** I replaced the standalone `global_seq` output of `sa_829003_crop_1` with its saved no-text output, retaining the correct paired conditioning. The expected token count remained 388.

| Measurement | Result |
|---|---:|
| Maximum cell discrepancy | 16.43% |
| Pooled median | 0.52% |
| Pooled p99 | 5.07% |
| Permitted p99 | 6.68% |
| Round 12 | Accepted |
| Round 13 projection | Rejected, share 0.0 |
| Round 13 exact comparison | Rejected, sample 6 |

Adding `1e-5` to avoid exact equality still failed the projection. The supplied `replay_r13.py` also rejected this substitution in both directions.

**G2A-R12-02.** I repeated the inference-only bfloat16 fallback inside `SLR.forward` whenever a branch batch contained an image without instance tokens.

| Probe | Round 12 | Round 13 |
|---|---|---|
| Miniature, mixed batch | Accepted, 7.62% | Rejected, zero layers attended |
| Miniature, watching disabled | Accepted | Rejected, no text in sample 0 |
| Saved released-model tensors, clean | Accepted, 5.89% | Accepted, 5.89% |
| Saved released-model tensors, fallback | Accepted, 9.13% | Rejected, no text in sample 0 |

The miniature fallback was bitwise equal to the plain batch. Training remained unaffected by the inference-only mutation.

**G2A-R12-03.** Raising `CELL_LIMIT` to 0.30 failed at `test_prompt_device.py:577`. Disabling the maximum check only for `global_seq` failed at line 585. The latter mutation admitted a measured 24.17% cell error before the regression rejected it.

I also repeated the five original R11-01 substitutions. All failed the maximum-cell check.

## B. Change-set confirmation

**PART I and PART T — Confirmed.**

Recursive comparison against `frozen_r12b` found exactly five changed files.

- `tests/pixeltair/checks.py`
- `tests/pixeltair/gpu_conditioning.py`
- `tests/pixeltair/mutations.py`
- `tests/pixeltair/test_conditioning.py`
- `tests/pixeltair/test_prompt_device.py`

The source tree matches `frozen_r13b`, excluding Git metadata, reports and weights. Production is byte-identical to `frozen_r10`. Branch and base are `pixeltair-c1` and `722e4d1`.

## C. GPU acceptance findings

### G2A-R13-01 — PART I — MAJOR — (iv)

`checks.py:395–421,470–494,677–702,787–803`

**The watcher retains mutable references to the tensors it is supposed to verify.** An in-place change inside `SLR.forward` can alter both the expected and observed inputs to the comparison.

I reproduced two cases on the miniature.

- For singleton `focus` forwards, filling `visible` with `True` in place changed 3,728 mask entries. The output became bitwise identical to `all`, collapsing oracle C3 into C2. Maximum output cell errors were 7.30% in bfloat16 and 7.13% in float32. `finite`, `regions`, `binding` and `explicit_attention` all passed in both execution modes and precisions. The latter three never exercised the faulty singleton path through `SLR.forward`.
- For inference-only bfloat16 mixed branch batches, zeroing the instance keys and values **in place** inside `SLR.forward` passed `batch_invariance`, `regions`, `encodings` and `explicit_attention`. The largest output discrepancy against the correct miniature was 7.81%. The output differed from plain, satisfying `check_differs`.

The first case also explains the released-model acceptance outcome without needing its numerical error. The already-accepted `all` output satisfies the singleton `focus` output assertions. The real-image checks never request `focus`.

The four stated limits do not cover mutation of the inputs before attention. The 60-case audit injects zeroed vectors in the conditioner, upstream of the watcher, at `test_prompt_device.py:325–342`.

**Smallest fix** — Snapshot the cache and visibility mask in the pre-hook using detached clones. Compare each attention call against those snapshots before invoking the original attention function. Add in-place mask and cache mutations.

### G2A-R13-02 — PART I — MAJOR — (ii)

`checks.py:95–108`, compared with `frozen_r12b/tests/pixeltair/checks.py:92–103`

**The two-sided change removes the earlier requirement for two clear standalone effects.** The minimum now applies to the union of qualifying images from either side.

I replayed the saved released-model bind outputs with the text contribution attenuated to 30% alone and one third in pairs, using the supplied replay's background-noise distribution.

| Measurement | Result |
|---|---:|
| Clear standalone effects | 1 |
| Clear paired effects | 2 |
| Maximum pair discrepancy | 6.11% |
| Accepted shares | 1.111, 0.838 |
| Round 12 | Rejected |
| Round 13 | **Accepted** |

The same attenuation passed the saved synthetic mixed-batch comparison at 6.77%. Three independent background seeds accepted the real-image replay.

This is a regression in an existing acceptance condition. The delivered outputs can lose approximately two thirds of conditioning while retaining sufficient agreement with each other.

**Smallest fix** — Keep the two-sided projections and separately retain the original minimum of two clear standalone effects. Add a regression in which only the paired side supplies the second qualifying image.

### G2A-R13-03 — PART I — MAJOR — (iv)

`checks.py:80–108,862–881`

**A complete conditioning loss in a clearly affected cell can still pass.** The projection averages eight cells, and the unconditional maximum permits discrepancies up to 20%.

I substituted individual cells with their corresponding no-text cells on the saved released-model outputs. I used the supplied pair-noise distribution and repeated the comparison through `real_batches`, including actual watched miniature forwards and encoding checks.

| Bfloat16 paired substitution | Maximum error | Share | Outcome |
|---|---:|---:|---|
| `sa_828876_crop_1`, bind, cell (9, 5) inside `NEOPLAN` | 19.11% | 0.843 | **Accepted** |
| `sa_829003_crop_1`, strongest `global_seq` cell (2, 2) | 16.40% | 0.706 | **Accepted** |
| `sa_827563_crop_0`, `global_seq` cell (13, 11) | 19.70% | 0.865 | **Accepted** |

The `NEOPLAN` substitution passed in both directions across five background seeds. Adding `1e-4` to its standalone substitution also passed.

These cells exceed the existing 15% clear-effect threshold. The first stated limitation concerns weak effects, so it does not cover these cases. A corresponding float32 batch discrepancy would fail `batch_exact`. The vulnerability applies to precision-specific faults.

The paired outputs were simulated from saved standalone tensors. These are acceptance replays, with no evidence that the released implementation produced these errors.

**Smallest fix** — Supplement the aggregate projection with a per-cell check for clear effects collapsing to the corresponding same-batch no-text control. Retain the calibrated general maximum and add these real-output regressions.

### G2A-R13-04 — PART I — MAJOR — (iv)

`checks.py:520–550,569–589,787–818`, `gpu_conditioning.py:32–34,88–99`

**Working-precision branch encoding verification omits the user slot.**

I changed `encode_branches` in memory to use attach point 371 for all bfloat16 branch encodings, including those requesting user attach point 364.

Every `WORKING` check passed in both inference and training. Oracle C4u became bitwise identical to C4. On the miniature, the correct outputs differed by 2.76% in their largest cell.

Only `finite` invoked the affected encoding. It accepts C4's already-valid output. `tokens` verifies the configured attach point, and `encodings` requests only the default branch slot. The float32 checks are unaffected by the mutation.

Calling the new `encodings` comparison explicitly with user-slot bind rejected the fault with relative vector error 0.534 against its 0.5 limit.

None of the four stated limitations covers the omitted branch slot. The production implementation uses the correct attach point at `scalesr/models/text.py:247`.

**Smallest fix** — Include user-slot bind in the synthetic `encodings` configurations and add the bfloat16 attach-point substitution as a mutation.

### Other acceptance checks

I found no new false rejection on the supplied measurements. Bfloat16 encoding error was 0.101 against 0.5, explicit attention 0.00569 against 0.05, and synthetic batch error 0.0589 against 0.15. Float32 encoding error was 9.87e-6 against 1e-4.

The watcher correctly restored `joint_attention` and removed its pre-hook after successful forwards, a forced forward exception and a failed post-forward assertion. Subsequent clean outputs were bitwise unchanged in inference and checkpointed training.

The positioning comparisons, device transfers and expanded explicit-attention input shapes look correct. `busy_prompts` deliberately bypasses watching. No earlier named GPU check was removed.

## D. Test-coverage notes

### G2A-R13-05 — PART I — MINOR

`test_prompt_device.py:425–447`, `checks.py:417–421`, `mutations.py:266–268`

The watcher's negative regression does not independently protect its key and value comparisons.

I disabled both tensor comparisons while retaining mask equality. `test_forwards_are_watched` still passed. Independent corruption of a last-layer key or value then escaped the weakened watcher. The current implementation rejected both corruptions correctly at line 421.

**Smallest fix** — Add separate key-only and value-only substitutions with the visibility mask and layer count unchanged.

**Verification boundary —** I confirmed the source comparisons, targeted CPU reproductions, 105 passing CPU tests, 295 killed mutations, all 60 reported audit detections and identical results across both 58-check GPU logs. I made no file changes, used no GPU and did not load the released base model. CUDA execution, peak memory and unsaved real paired outputs remain independently unverified. All new major findings concern PART I acceptance.

GATE2A_R13_PART_I_VERDICT: FAIL
GATE2A_R13_PART_T_VERDICT: PASS
