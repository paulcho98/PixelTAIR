<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Disposition of round-1 findings

| Finding | Disposition | Evidence |
|---|---|---|
| G2T-ASL0-01 | **RESOLVED** | `tests/pixeltair/gpu_training.py:85,293–298`, `test_trainer.py:808–817`. The full SHA-256 matches the released file. All six SA-Text cells rejected the retained `a1l1` step-3 EMA despite matching architecture and all 592 tensor shapes. |
| G2T-ASL0-02 | **RESOLVED** | `gpu_training.py:186–193,202,219,226–233`, `test_trainer.py:626–648`. All three loads check tensor identity, including inference before merging. |
| G2T-ASL0-03 | **RESOLVED** | `test_trainer.py:651–668`. Equal-length substitutions change LoRA gradients. Repeated identical input produces identical gradients. |
| G2T-ASL0-04 | **RESOLVED** | `docs/PIXELTAIR.md:24–26,39–44`. The two-card exceptions, initialization restriction and scope of the added-column check are explicit. |

**Independent reproductions**

- The original `smoke_r16c/a1l1` checkpoint is no longer present. I verified its exact rejection in `smoke_r17_asl0_wrong_init.log:8–9` and independently repeated the scenario with the corresponding `smoke_r17` checkpoint.
- The archived step-10 versus step-3 replay reproduced shares **0.794652 / 1.004055** and discrepancy ratios **1.08996 / 0.98883**, using the logged LoRA RMS of 0.312. The numerical checks still pass. The original checkpoint files are unavailable for a direct identity replay. A miniature step-4 versus step-2 EMA substitution with identical metadata failed the new check.
- The round-1 miniature `compare()` accepted the non-EMA loader. Round 2 rejected it for both `asl0` and `a1l0`, identifying all 42 LoRA and four VES differences. Individual substitutions at each load, a single incorrect LoRA or VES tensor, and a skipped inference load also failed.
- The new gradient regression produced a **3.31%** change against the 0.01% threshold. Removing sentence content while preserving length produced zero change and failed. My two-process CPU DDP reproduction of `FIRST` → `LAST` gave **0.2291%**, matching round 1 exactly.

## B. Change-set boundary

**Confirmed.** Recursive comparison of `frozen_r16c` and `frozen_r17` identifies exactly the four stated files. The working source tree matches `frozen_r17`. Production sources match `frozen_r10` byte-for-byte, and all configurations match `frozen_r16c`.

The working directory additionally contains ignored Python bytecode caches and the separate reports directory. These are outside the source change set.

## C. New defects and regression review

**No BLOCKER or MAJOR found.**

- Relative, absolute and symlinked released-weight paths passed. Independent byte-identical miniature copies passed for all six cells. `hfaid` performed no initialization hash.
- Correct miniature reloads passed repeatedly, including after failed comparisons. The original loader was restored on exceptions.
- The smoke requires a fresh run directory. Production resume remains separate and unchanged (`scalesr/trainer.py:74–101,125,176–188`). Both submitted GPU checkpoints record the correct initialization digest and current production-code digest.
- AST comparison confirmed that no existing assertion was removed or modified. The four new mutations are present and killed. Both numerical share checks remain unchanged.

One injected-loader coverage regression is detailed below.

## D. MINOR notes

**G2T-ASL0-R2-01 — MINOR — `tests/pixeltair/gpu_training.py:186–193,226–232`**

The inference wrapper saves `backbone.load_weights` but delegates to the separately imported `gpu_training.load_weights`.

- **Scenario.** Installing a no-op `backbone.load_weights` before entering `compare()` caused round 1 to reject the output. Round 2 bypassed the injected loader entirely and passed. I also reproduced this bypass with a preinstalled non-EMA loader. Both production imports currently reference the same function.
- **Smallest fix.** Delegate the inference check to the saved `original` callable, then verify tensor identity. Retain the existing training-side loader and count assertion.

**G2T-ASL0-R2-02 — MINOR — `tests/pixeltair/test_trainer.py:812–814`**

The independent assertion for the released constant checks only its first 16 characters and total length.

- **Scenario.** A typo in any of the remaining 48 characters would escape this regression and cause legitimate SA-Text smokes to fail. The current constant is correct.
- **Smallest fix.** Assert equality against the complete independently pinned digest.

The previously acknowledged bfloat16-only attenuation limitation remains unchanged. I reproduced acceptance of the halved 30-step effect at share `0.483344`.

**Verification summary.** Targeted CPU probes, two-process DDP, source comparisons, 111 successful CPU-test records, 334 killed mutations and both successful GPU logs checked out. I did not independently execute CUDA, NCCL or full-size training. No files were modified or full base model loaded.

GATE2T_ASL0_R2_VERDICT: PASS
