<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Configuration

**Correct.** All 84 resolved settings were compared using `load_config`. The new configuration is exactly the intended experiment.

| Comparison | Differences, excluding output directory |
|---|---|
| `asl0` → `asl1` | `loss.ocr.ce` 0 → 0.05, `loss.ocr.feat` 0 → 0.1 |
| `a1l1` → `asl1` | `text.mode` branch → global_seq, `visibility` bind → all, `slot` think → user |

The conditioning cap of 32 and OCR cap of 16 are independent. The `[32,128]` crop, GT readability requirement, recognizer, released initialization and training settings agree (`configs/pixeltair/asl1.yaml:27–42,67–89`).

I independently hashed the installed PARSeq checkpoint. Its SHA-256 matches the completed `bind_ocr_loss` experiment record.

`bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00`

The released LoRA digest also matches both completed comparison runs. No GPU was required for these checks. I did not rehash the 33 GB base model.

## B. Production training path

**Correct.** I found no production-code assumption that prevents sentence conditioning and OCR supervision together.

- **Dropout and supervision.** Confirmed `scalesr/trainer.py:144–148,244–259`. Conditioning receives the dropped list, whereas OCR receives the original annotations. The two independently constructed random generators use offsets `777767777` and `888878888`, independent of mode. A targeted probe across both ranks reproduced identical OCR subset draws for bind and sentence, including dropped prompts.
- **Objective.** `scalesr/losses/ocr.py:186–247` applies identical eligibility, readability, cap and normalization rules. Both weighted terms reach the post-VES prediction and generator total (`scalesr/losses/objectives.py:69–76`).
- **Conditioning.** `scalesr/models/text.py:135–151,187–215` preserves reading order, the user slot, individual temporal lengths, padding masks and the released prefix for dropped samples.
- **Reporting.** `scalesr/validation.py:202–226,249–267` emits both text conditions for EMA and trained weights, including `loss_ocr_ce` and `loss_ocr_feat`. Training metrics, counts and upload handling are compatible with this combination.
- **Checkpoint identity.** A projected identity comparison against the actual step-5000 checkpoint headers refused `sentence` and `bind_ocr_loss` for exactly the expected keys. Prompt-device placement remains operational and the process count is checked separately.

**G2T-ASL1-R1-01 — NOTE — `scalesr/trainer.py:190–202,240–249`**

Resume reseeds the loader and restarts its batch index. An interrupted run can revisit images and produce different dropout and cap draws from an uninterrupted run. This is existing behavior shared by all cells. Document any interruption when reporting the comparison.

Actual CUDA placement, NCCL behavior and full-size resumed training remain unverified.

## C. Tests, mutations and GPU smoke

**Correct.** The supplied logs contain 141 successful CPU tests and 402 killed mutations. The previous configuration assertions remain present, and the new pairwise assertions strengthen coverage. I confirmed all nine refused overrides independently.

**G2T-ASL1-R1-02 — MAJOR — `tests/pixeltair/test_data.py:204–219,232–241`, `tests/pixeltair/gpu_training.py:103–125,319–326`**

The configuration comparison masks differences in the OCR checkpoint. The smoke independently verifies the released LoRA digest but reduces the recognizer checkpoint to a presence flag.

- **Scenario.** An `asl1` YAML pointing to another compatible PARSeq checkpoint passes the pairwise configuration comparison. A smoke using that checkpoint can retain readable instances, positive terms, frozen parameters and valid gradients while optimizing a different recognition objective.
- **Reproduction.** I replayed the actual pairwise assertions with an `asl1`-only checkpoint-path substitution. They passed. `check_definition` also accepted the substitute. On real SA-Text image `sa_100000_crop_2`, an in-memory PARSeq variant with its classifier scaled by 0.5 loaded strictly, retained both eligible words and changed weighted CE from `0.024688` to `0.070368`. Both OCR gradients remained nonzero.
- **Why this matters.** `scalesr/experiment.py:77,90–101` records the different digest and protects subsequent resumes. A fresh run does not compare it against the reference experiment. This is a direct gap in the intended scientific-equivalence check. The current installed checkpoint is correct.
- **Smallest fix.** Compare the committed, default-merged, resolved settings before fixture path substitutions. Verify the positive-OCR smoke's checkpoint against the independently pinned PARSeq digest, permitting byte-identical relocated copies. Add a negative regression for a different checkpoint.

**G2T-ASL1-R1-03 — MINOR — `tests/pixeltair/recording.py:231–245`, `tests/pixeltair/test_trainer.py:155–157,362–391`**

The combined-cell check accepts missing OCR supervision specifically on dropped prompts. Replaying the recorded CPU observations with the dropped micro-batch's supervision removed still passed. The existing dedicated dropout regression exercises bind. Parameterize it for `global_seq` too. Current production behavior is correct.

**G2T-ASL1-R1-04 — NOTE — `tests/pixeltair/recording.py:63–70,96–110,207–213`**

The sentence gradient hook measures columns beyond the original prefix length. I verified with the released tokenizer that `HELLO` adds nine tokens, all nine watched columns belonging to the shifted chat suffix. The existing equal-length word-substitution regression at `test_trainer.py:673–690` provides complementary content coverage. Extend that regression to a combined OCR training step if stronger isolation is desired.

**Mutation audit.** `logs/mutations_r22.log:238–249` confirms the intended failures.

| New mutations | Count | Effective killing test |
|---|---:|---|
| Mode, slot, dropout, missing OCR, changed CE, output folder | 6 | `test_training_configs` |
| Wrong smoke source or definition | 4 | `test_smoke_overrides_keep_the_cell` |
| Suppressed text or OCR checker | 2 | `test_smoke_detects_missing_interventions` |

Both intervention checks run unconditionally at `recording.py:194,198`. Complete loss of sentence conditioning or OCR supervision is rejected. The five injected combined-cell faults exercise meaningful assertions.

GPU memory headroom, real gradient tolerances and reload shares remain unverified. The reload checks are unchanged and I found no deterministic reason for a correct `asl1` smoke to fail.

## D. Launch and monitoring

**Correct.** The recursive training-copy comparison found exactly one additional file, the intended YAML. Its contents match the reviewed configuration. Production code, both training copies, `frozen_r22` and the existing run records agree on code SHA-256.

`f7af3ae9c91d2059e5b67de9156506610e74d50b1089531be8db2d828585384f`

The draft maps `sentence_ocr_loss` to `asl1`, uniquely uses port `29560`, and selects the correct training copy. Print-only checks confirmed the four-card and three-card forms, two processes, 16 images per optimizer step, checkpoint interval 1,000 and validation interval 250. All 15 existing-name launch, resume and upload comparisons were identical.

Explicit `TREE` takes precedence over the saved `.tree`, followed by the per-run default. Queue process patterns distinguish both sentence names in both directions. The watcher supports all four validation columns and both training OCR terms.

**G2T-ASL1-R1-05 — MINOR — `pixeltair_runs/queue_next_run.sh:26–40`**

The queue waits for one predecessor and allows ten additional minutes for card availability. When checked, the two active runs' estimated completion times differed by approximately 28 minutes. Queueing behind the earlier finisher could abort the launch. Use the later-running predecessor after the smoke passes, or explicitly wait for both runs.

**G2T-ASL1-R1-06 — MINOR — `pixeltair_runs/watch_run.py:150`**

The help text omits `sentence_ocr_loss`. Add the sixth name. The argument itself is unrestricted and works.

No live launch, GPU query, tmux injection or W&B transmission was performed.

## E. Runbook and review boundary

**Correct.** The six-cell mapping, C1 conditioning description, OCR weights, hardware guidance and recognizer dependency are consistent.

**G2T-ASL1-R1-07 — MINOR — `docs/PIXELTAIR.md:17–18,159–174,217–223`**

The mutation count is stale, and “two images per GPU and step” is ambiguous alongside the actual launcher. State 402 mutations, distinguish micro-batch size from optimizer-step size, and explicitly give the local `2 × 1 × 8` configuration. Preserve the reference OCR weights for this comparison.

The planned smoke must also supply `--output`, as required by `gpu_training.py:332`.

No files were modified, no GPU was used, and neither the full CPU suite nor the mutation sweep was rerun.

**Disposition.** The reviewed configuration, production path and launcher are correct. The recognizer-identity coverage gap remains the sole MAJOR finding.

GATE2T_ASL1_R1_VERDICT: FAIL
