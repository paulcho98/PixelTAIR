<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Disposition of earlier findings

**PART I — FAIL. PART T — PASS.** All five original round-13 reproductions are rejected. I found two regressions in previously exercised acceptance conditions, one shared-reference failure affecting both precisions, and four further acceptance gaps confined to particular configurations or precisions. I found no production defect.

File references below are relative to `tests/pixeltair/` unless otherwise indicated.

| Finding | Part | Disposition | Evidence |
|---|---|---|---|
| G2A-R13-01 | I | **RESOLVED** | `checks.py:402–469`. Both original in-place corruptions fail independently. |
| G2A-R13-02 | I | **RESOLVED** | `checks.py:117–131`. The original minimum of two clear standalone effects is restored. |
| G2A-R13-03 | I | **RESOLVED** | `checks.py:87–105,943–952`. All three original substitutions fail in both directions. The remaining weaker-cell boundary is discussed under G2A-R14-07. |
| G2A-R13-04 | I | **PARTLY** | `checks.py:569–575,687–702`. The original attach-point substitution fails, but the claimed user-slot **bind** encoding comparison is absent. See G2A-R14-02. |
| G2A-R13-05 | I | **RESOLVED** | `test_prompt_device.py:449–457`, `mutations.py:272–273`. Disabling either comparison fails the regression. |
| G2A-R11-01 | I | **PARTLY** | `checks.py:108–131,937–953`. All five original substitutions fail. Complete localized losses below the new detection boundary still pass. |
| G2A-R10-03 | I | **PARTLY** | `gpu_conditioning.py:32–35,89–100`, `checks.py:808–855`. The original anchor mutation fails in both modes. Working-precision encoding coverage regresses under G2A-R14-02. |
| G2A-R10-04 | I | **PARTLY** | `checks.py:913–952`. Finite-output and original substitution checks hold. The shared selector can still exclude entire incorrectly unconditioned images under G2A-R14-03. |

### Repeated reproductions

I constructed the repository's three-layer miniature in memory, using its configuration, tokenizer, initialization and LoRA setup. I also executed the old and new acceptance helpers against the saved released-model tensors.

**G2A-R13-01.** The singleton `focus` fill changed 3,728 mask entries. Round 13 accepted the result, which equalled `all` bitwise. Maximum miniature discrepancies were 7.30% in bfloat16 and 7.13% in float32. Round 14 rejected the mask at layer 0 in both precisions and execution modes.

The inference-only bfloat16 mixed-batch in-place zeroing reproduced a 7.81% maximum discrepancy. The new watcher rejected the keys at layer 0.

**G2A-R13-02.** On the actual saved pairs, scaling bind conditioning to 30% alone and one third in pairs left one clear standalone image and two clear paired images. Round 13 accepted it. Round 14 rejected it at line 119. The new cell shares alone would have passed at 0.861–1.146.

**G2A-R13-03.** The following results use actual paired outputs, without simulated noise.

| Sample and substituted cell | Paired maximum error | Standalone maximum error | Round 14 |
|---|---:|---:|---|
| `sa_828876_crop_1`, bind (9, 5) | 19.36% | 19.00% | Both rejected by cell share |
| `sa_829003_crop_1`, global (2, 2) | 16.40% | 16.43% | Cell share and image share respectively |
| `sa_827563_crop_0`, global (13, 11) | 20.73% | 23.42% | Both rejected by maximum |

The last example already fails round 13 on the actual pairs. The earlier simulated pairing had underestimated its discrepancy.

All six corresponding float32 substitutions failed `batch_exact`. The five original R11-01 substitutions also failed, with maxima of 45.7%, 52.1%, 50.7%, 63.2% and 27.1%.

**G2A-R13-04.** Substituting attach point 371 for 364 reproduced C4u = C4 and a 2.76% miniature output discrepancy. The new encoding check rejected a relative vector error of 0.455 against 0.3. `oracle_cells` independently rejected C4 = C4u. Both checks failed in inference and training.

**G2A-R13-05.** I disabled the key comparison, the value comparison and both together in memory. The revised `test_forwards_are_watched` failed all three mutations. The unmodified regression passed.

## B. Change-set confirmation

**PART I and PART T — Confirmed.**

Recursive comparison against `frozen_r13b` found exactly four changed source files.

- `tests/pixeltair/checks.py`
- `tests/pixeltair/gpu_conditioning.py`
- `tests/pixeltair/mutations.py`
- `tests/pixeltair/test_prompt_device.py`

The current source tree matches `frozen_r14c`, excluding Git metadata, reports and linked weights. Independent recursive comparisons of `scalesr/`, `scripts/`, `configs/` and `train.py` against `frozen_r10` found no differences. The branch and base are `pixeltair-c1` and `722e4d1`.

The mutation count increased by 14 net, with 17 new entries replacing three earlier entries.

## C. GPU acceptance findings

### G2A-R14-01 — PART I — MAJOR — (ii)

`checks.py:436–469`, compared with `frozen_r13b/tests/pixeltair/checks.py:397–416`

**The watcher no longer requires exactly one generator invocation.**

The old watcher unpacked exactly one captured call at line 411. The new watcher accumulates cache layers across calls and compares their number with the number of attentions.

Two cases consequently pass.

- No generator invocation gives zero expected layers and zero observed layers.
- Two complete invocations give twice the expected cache entries and twice the attentions.

I injected a singleton `focus` fallback in `GenerationForward.forward` that returned the observation without calling `self.slr`. The previous watcher rejected it. The new watcher, `finite` and `oracle_cells` accepted it in both precisions on the miniature.

I repeated the output comparison using the actual released-model singleton tensors. Returning the fixed input for C3 produced maximum errors of **56.88% in bfloat16 and 56.93% in float32**. It remained finite and distinct from every other cell in both modes.

Calling the generator twice also passed the new watcher on the miniature, with approximately 55% maximum output error.

**Smallest fix** — Count pre-hook invocations separately and require exactly one. Keep the per-layer comparisons and verify the expected cache depth against the generator stack.

### G2A-R14-02 — PART I — MAJOR — (ii)

`checks.py:393–396,569–575,924–930`, `scalesr/instances.py:9–13`, compared with `frozen_r13b/tests/pixeltair/checks.py:521–523`

**The synthetic encoding comparison dropped bind visibility.**

The new configurations specify only `slot`. Both inherit `visibility="all"`. Round 13 explicitly requested `visibility="bind"`.

The real-image comparison still exercises think-slot bind, but its eight selected instance counts are `[2,2,3,2,4,3,2,1]`. It never exercises a mixed batch. User-slot bind has no independent encoding comparison.

I zeroed the first instance's keys and values following an empty sample, only for bfloat16 bind batches. In `[ITEMS, [], ITEMS[:1]]`, the last sample consequently lost its entire instance encoding.

| Check | Result |
|---|---|
| Round-13 synthetic `encodings` | Rejected, vector error 1.0 |
| Round-14 synthetic `encodings` | Passed |
| Explicit bind `encodings` | Rejected, vector error 1.0 |
| `batch_invariance` | Passed, 1.59% |
| `explicit_attention` | Passed, 0.00441 |
| `regions`, `oracle_cells` | Passed |

The affected miniature output changed by 1.63%. The checks passed in both execution modes. Removing the precision restriction caused float32 `batch_invariance` to reject the mutation.

This directly removes a previous acceptance condition. The current production implementation uses visibility to construct masks independently of encoding at `scalesr/models/text.py:238–255`. The injected visibility-specific corruption is hypothetical.

**Smallest fix** — Include explicit bind configurations for both slots, retaining the all-visible configurations if desired. Make the mutation regression verify the actual visibility as well as the slot.

### G2A-R14-03 — PART I — MAJOR — (iii)

`checks.py:404–407,578–580,928–935`, `scalesr/models/text.py:153–157,178–180`, `scalesr/instances.py:82–92`

**A shared selection error can silently remove all conditioning from real images in both precisions.**

I injected an erroneous selection rule that discards a sample when an instance begins with a digit. It affects the first two acceptance images, whose strings are `3`, `4` and `EEN`, `1-125`. It leaves the synthetic fixtures unchanged.

The selected counts became `[0,0,3,2,4,3,2,1]`. The first two images form a complete pair, so the actual standalone and paired no-text tensors are precisely the outputs this selection error requests.

The watcher expected no text, `encodings` skipped these inputs, and `check_differs` exempted both images. I replayed the saved outputs through `real_batches` with the mutated selector.

| Measurement | bfloat16 | float32 |
|---|---:|---:|
| First image, standalone global error | 24.82% | 29.92% |
| Second image, standalone global error | 24.46% | 25.58% |
| First image, paired global error | 28.77% | 29.92% |
| Acceptance, inference and training | Passed | Passed |

This is **class (iii)**. It requires no dtype, execution-mode, conditioning-mode or batch-size restriction.

**Inventory and limits.** The selection row at `instances.py:77–90` is the relevant branch. Limit 4 explicitly acknowledges the shared reference. The CPU selection test at `test_conditioning.py:285–294` verifies `eligible_text("15 ST")`, but its actual `select_instances` fixture contains no digit-leading eligible string. Float32 does not catch this fault.

**Smallest fix** — Independently determine the expected selected instances for the real acceptance fixtures and compare them with `describe` before allowing any sample to be exempted. Add a numeric-text selection regression.

### G2A-R14-04 — PART I — MAJOR — (iv)

`checks.py:440–443,454–460`, `scalesr/models/slr.py:117–125`, `scalesr/models/attention.py:24–33`

**The exact mask comparison accepts a change from Boolean masking to additive attention bias.**

`torch.equal` considers a Boolean tensor equal to its floating-point 0/1 conversion. SDPA interprets those tensors differently.

I converted the singleton `focus` mask to float inside `SLR.forward`. The watcher accepted it. A direct attention probe with zero logits and unit instance values gave an outside-region contribution of zero with the Boolean mask and 0.009256 with the converted mask.

The miniature maximum output discrepancies were 2.85% in bfloat16 and 2.67% in float32. `finite` and `oracle_cells` passed. The latter still distinguished C3 from C2.

**Inventory and limits.** This is a singleton-focus-specific fault at the handoff into `window_attention`. `explicit_attention` bypasses `SLR.forward`, and `regions` uses a mixed batch. Neither precision catches this restricted mutation. Limits 3 and 6 explain some of the remaining checks' limitations, but none explicitly covers the watcher's acceptance of a mask with different semantics.

**Smallest fix** — Require `shown.dtype == torch.bool` before comparing masks, and require the expected dtype in the watcher's general tensor comparison where dtype affects interpretation.

### G2A-R14-05 — PART I — MAJOR — (iv)

`checks.py:425–426,450–452,498–506`, `scalesr/models/backbone.py:132–137`, `scalesr/models/slr.py:55–57`

**The watcher verifies the optional temporal override but misses the effective branch temporal index.**

When `temporal` is `None`, the attention uses `indexes[0]`. The watcher checks only that the override is absent.

I substituted the user attach point, 364, for the image temporal index, 374, in user-slot branch forwards. All encoded keys, values and visibility masks remained correct.

The miniature's C4u maximum error reached **18.08% in bfloat16 and 18.04% in float32**. The watcher, `finite` and `oracle_cells` passed in both precisions. The other independent branch encoding checks never inspect the image indexes used in that forward.

**Inventory and limits.** The inventory's `slr.py:56` row overstates the watcher's coverage. The fault is confined to user-slot generation. Float32 also misses it in that configuration. The six stated limits do not explicitly cover this missing index check.

**Smallest fix** — Compare the effective temporal coordinates at the window call, using `indexes[0]` whenever the override is absent. Derive the expected branch coordinates from the released prefix length.

### G2A-R14-06 — PART I — MAJOR — (iv)

`checks.py:142–149,687–702,857–873`

**Non-finite oracle outputs can satisfy the new distinction check.**

`oracle_cells` does not check finiteness. `torch.equal` returns false for otherwise identical tensors containing NaNs.

I injected a NaN into positioned outputs with the oracle's default zero dilation. C6 was non-finite, while `finite` and `oracle_cells` passed in both precisions on the miniature. The existing `finite` check exercises positioning with bind visibility and dilation 1.

On the saved released-model tensors, even replacing C6 and C7 with the same NaN-containing sample passed every pairwise distinction comparison.

**Inventory and limits.** The affected configuration arises from the positioning branch at `scalesr/models/text.py:251–252` and subsequent generation arithmetic. A failure confined to the positioned oracle configuration escapes both precisions. Limit 3 acknowledges that distinctness does not prove correctness, but the stronger claim of bitwise distinction itself fails for matching NaNs. Actual oracle output processing would reject these tensors at `scalesr/infer.py:65–67`.

**Smallest fix** — Require `torch.isfinite(output).all()` for every oracle forward before comparing cells, including samples without text.

### G2A-R14-07 — PART I — MAJOR — (iv), previously measured limitation

`checks.py:94–104,943–952`

**The loss boundary extends above the stated 10–12% residual range.**

I independently reproduced the three surviving substitutions in the supplied 12–15% interval. The largest was standalone `global_seq` at `(7,12)` in `sa_827563_crop_0`.

| Measurement | Value |
|---|---:|
| Correct standalone effect | 14.01% |
| Correct paired effect | 9.71% |
| Standalone effect after substitution | 0% |
| Maximum accepted pair discrepancy | 12.86% |

The affected side disappears from the eligibility mask. The intact side falls just below 10%, leaving neither direction checked.

I also confirmed that the corresponding float32 substitution failed with a 10.93% discrepancy.

**Inventory and limits.** This is an output replay covering a precision-specific localized loss downstream of the watched inputs, such as real-input attention arithmetic at `scalesr/models/attention.py:24–33` or generation at `scalesr/models/backbone.py:137–140`. Limit 1 and the supplied replay counts already acknowledge this class, although the prose understates its upper boundary. Float32 catches the same one-sided fault.

**Smallest fix** — Add a separate near-total-collapse guard at a lower intact-side threshold. Across both clean pairings, cells with an intact effect of at least 8% retained a minimum magnitude ratio of 0.592 for global and 0.893 for bind. A conservative collapse guard has substantial measured headroom.

### Numerical and operational checks

I found no false rejection on the documented 512×512 acceptance inputs.

- Both real pairings passed in both execution modes and precisions. I reproduced all 679 bfloat16 cell shares and their range of 0.539–1.345.
- The measured encoding maxima of 0.101 and 0.089 have adequate headroom against 0.3. The released-model wrong-attach measurements exceed 1.10.
- The largest watched float32 cache snapshot is approximately **389 MiB**, using 42 layers, three samples, 395 tokens, eight KV heads and head dimension 128. The stored oracle outputs add at most approximately 81 MiB. The two completed GPU logs support feasibility on the specified cards.
- The watcher restored both attention functions and removed its hook after successful forwards, forced exceptions and post-forward assertion failures. Subsequent clean outputs were bitwise unchanged in inference and checkpointed training.

The paired metrics retain their stated common-error limitations. Uniform attenuation to exactly one third on **both** sides passed the saved-output comparisons. Replacing the strongest bind cell of `sa_828320_crop_0` on both sides also passed both precisions. These are limitations of relative output comparisons. I did not establish a separate production path producing those exact common substitutions while satisfying every upstream check.

## D. Branch inventory

**The no-explicit-dtype-branch statement is correct for the text path. The inventory is incomplete as a coverage map.**

I inspected the branch conditions across 52 Python files under `scalesr/`. I found no explicit test of tensor dtype or autocast state. `losses/ocr.py:96` tests a saved matrix-multiplication precision setting outside the text path. Precision-dependent casts, arithmetic and backend dispatch remain possible.

| Inventory row or missing branch | Part | Correction |
|---|---|---|
| `backbone.py:74–87` | I/T | `base_prefix` and `encodings` verify cache contents. They do not prove that an identical cache was computed only once. The float32 constructor rebuilds it directly at `checks.py:363–367`. |
| `backbone.py:109–118,132–137` | I | The conditioning-to-generator handoff and construction of default temporal coordinates need separate treatment. G2A-R14-01 and -05 demonstrate missing coverage. |
| `text.py:26,29–35,87–94` | I/T | The causal-mask rejection branch is missing. `busy_prompts` stresses global prompt encoding, while the separate branch-encoding device context is exercised more directly by the CPU device simulations. |
| `text.py:115–126,176–180` | I/T | Missing validation branches include attach-prefix refusal and batch-length mismatch. The listed successful encoding checks do not exercise these refusals. |
| `text.py:230–255` | I | Visibility, instance gathering and anchoring are separate operations. The current synthetic `encodings` calls use all visibility. `position` verifies anchored vectors chiefly under all visibility. |
| `slr.py:56,60–76` | I | Checking a missing override does not establish the actual index. Mask value equality does not establish its Boolean interpretation. |
| `slr.py:88–94`, `attention.py:103–109` | I | Missing branches include spatial clamping above grid 64 and the batch/head/width-dependent partition row budget. CPU 640 exercises the large-grid path without exhausting these cases. |
| `slr.py:130`, `training.py:29–37` | I/T | The checks run with checkpointing enabled and training modules selected. Numerically identical execution with checkpointing accidentally disabled could pass. With zero dropout, evaluation-state mistakes may also be numerically invisible. |
| `training.py:17–18,43–47,62`, `trainer.py:127–129,137–138` | T | Missing training branches include conditioner creation, separate prompt placement, multi-process refusal, omission of instance arguments, and TF32 configuration. |
| `instances.py:82–92` | I/T | The watcher checks what production selected. G2A-R14-03 demonstrates that it does not independently establish eligibility. |
| `modeling_qwen3.py:259,279,440,471–497,760–763,1105–1159` | I/T | Understanding uses eager attention, with separate mask, cache-update, token-type and cache-construction branches. Forced SDPA describes the generator's plain attention fallback, not the entire understanding path. |

The inventory correctly identifies the lack of GPU coverage above 512 with text, the limited global think-slot coverage, and the absence of a direct dtype conditional. None of my injected dtype-specific mutations establishes that such a conditional exists today.

## E. Test-coverage notes

### G2A-R14-08 — PART I — MINOR — (i), helper outside the documented acceptance run

`checks.py:402–426,471–475`

`Checks.run` enables watching for every image up to 512, while `expected_text` hardcodes a 16×16 grid and 256 queries.

A correct 256×256 miniature forward passed without watching and failed with watching at layer 0. The documented acceptance run uses 512×512 throughout, so this does not cause a failure in that run.

**Smallest fix** — Derive the grid and query count from the supplied pixels.

One evidence qualification concerns `diagnosis/save_real_pairs.py:42–48`. Its second C5 sample takes the first two strings of a three-instance shuffle. The acceptance script independently shuffles the two-instance sample. The saved pair therefore cannot establish exact agreement for that particular C5 input. The completed GPU logs cover the actual acceptance fixture.

**Verification boundary —** I independently confirmed the frozen-tree comparisons, targeted read-only CPU reproductions, saved-output replays, 106 passing CPU tests, 309 killed mutations and matching results across both 62-check GPU logs. I made no file changes, used no GPU and did not load the released base model. CUDA execution, peak memory and the released-model numerical outcomes of miniature-only mutations remain independently unverified. All major findings concern PART I acceptance code.

GATE2A_R14_PART_I_VERDICT: FAIL
GATE2A_R14_PART_T_VERDICT: PASS
