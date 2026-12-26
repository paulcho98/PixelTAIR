<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Round-1 dispositions

| Finding | Disposition | Evidence |
|---|---|---|
| G2T-ASL1-R1-02 — MAJOR | **RESOLVED** | `tests/pixeltair/test_data.py:202–250,286` compares committed settings before substitution. `gpu_training.py:108,321–333` verifies the recognizer digest. `test_trainer.py:860–876` exercises both acceptance and rejection. |
| G2T-ASL1-R1-03 — MINOR | **RESOLVED** | `test_trainer.py:363–402` exercises both conditioning modes, retains the original annotations and requires two supervised instances with both terms connected in every micro-batch. |
| G2T-ASL1-R1-04 — NOTE | **RESOLVED** | `test_trainer.py:684–713` holds the OCR target fixed while changing equal-length sentence content. The supplied final-tree log records gradient changes of 4.1% and 5.1% respectively (`cpu_suite_r23.log:1364–1366`). |
| G2T-ASL1-R1-06 — MINOR | **RESOLVED** | `pixeltair_runs/watch_run.py:150` includes `sentence_ocr_loss`. |
| G2T-ASL1-R1-07 — MINOR | **RESOLVED** | `docs/PIXELTAIR.md:13–18,40–41,167–170` gives the corrected counts, recognizer requirement and both effective-batch calculations. |

**Independent checkpoint substitution replay.** I changed only the `asl1` checkpoint path in memory and exercised the actual comparison and smoke functions.

| Check | Result |
|---|---|
| Committed pairwise comparison | Rejected, naming `loss.ocr.checkpoint` |
| Fixture-substituted comparison | Accepted, as in round 1 |
| `check_definition` alone | Accepted, preserving relocation support |
| `smoke_config` with nonexistent substitute | Rejected by configuration validation |
| `smoke_config` with existing different contents | Rejected as unreleased recognizer |
| `smoke_config` with the original bytes through a symlink | Accepted |

The installed recognizer digest independently matches the pin and the completed `bind_ocr_loss` checkpoint metadata.

**Independent dropout replay.** Replaying both CPU logs reproduced the original four observations `(text keys, OCR count) = [(21,2), (0,1), (30,2), (15,1)]`. Removing supervision from the second micro-batch still passes the general checker. The new dedicated regression, replayed with its recorded observations and reconstructed seeded dropout draws, rejects zero supervision, one missing supervised image and missing original annotations at `test_trainer.py:392,397`.

The requested regression is effective. A narrower residual case is recorded below.

## B. Change-set identity

**Confirmed.** Recursive comparison of `frozen_r22` and `frozen_r23` found exactly the five stated source and documentation changes.

- `docs/PIXELTAIR.md`
- `tests/pixeltair/gpu_training.py`
- `tests/pixeltair/mutations.py`
- `tests/pixeltair/test_data.py`
- `tests/pixeltair/test_trainer.py`

The literal snapshot directories also differ in `.git/index` and the two round-1 review reports. The working directory contains additional review artifacts and generated Python caches.

Every configuration is unchanged. The `asl1.yaml` digest matches the supplied digest in both snapshots, the repository and the training copy. The training-copy comparison found precisely the additional `asl1.yaml`.

Production code matches `train_tree_r20` and the completed experiment's code digest.

`f7af3ae9c91d2059e5b67de9156506610e74d50b1089531be8db2d828585384f`

All 92 launcher lines match the round-1 captured file byte-for-byte (`reports/pixeltair/gate2t_asl1_out_r1.md:752–843`).

## C. New defects and regression coverage

**Correct.** All six default-merged configurations match their respective trainer-resolved configurations across all 84 settings. All seven pair comparisons pass.

Both added pairs correctly permit exactly these differences, besides the output directory.

| Setting | A0 | A1 |
|---|---|---|
| `text.mode` | `none` | `branch` |
| `text.visibility` | `all` | `bind` |
| `text.prompt_dropout` | 0.0 | 0.2 |

The new comparison also rejects a coordinated checkpoint change to both A0 cells that the old comparison accepted.

I confirmed that all four OCR smoke configurations, including `a1position`, reject different recognizer contents. Relative paths and symlinked original bytes work. The three unsupervised SA-Text cells and `hfaid` bypass the digest check. The committed comparison intentionally requires identical configured path names across cells.

**G2T-ASL1-R2-01 — MINOR — `tests/pixeltair/test_data.py:239–250`**

The negative regression depends on literal YAML formatting.

- **Scenario.** I reproduced a failure at line 248 by quoting only the checkpoint path. The flattened configuration remained identical. A consistent relocation across all six YAML files would also invalidate the hardcoded fixture strings.
- **Smallest fix.** Load the temporary configuration with OmegaConf, replace the selected setting programmatically and serialize the modified copy.

**G2T-ASL1-R2-02 — NOTE — `tests/pixeltair/test_data.py:213–220`**

The rewrite removed the explicit key-set equality assertion from `frozen_r22/tests/pixeltair/test_data.py:234`.

- **Scenario.** Removing `loss.ocr.ce` from all three L0 flattened dictionaries passes the new helper and fails the old helper. The literal sentinel `"(absent)"` can also conceal a missing key. Defaults, configuration validation and the surrounding assertions protect the current configurations.
- **Smallest fix.** Require identical key sets before comparing values, reporting any symmetric difference.

The remaining original configuration assertions are preserved. Neither finding compromises the current experiment.

## D. Notes and verification boundary

**G2T-ASL1-R2-03 — NOTE — `tests/pixeltair/test_trainer.py:378–397`, `tests/pixeltair/recording.py:231–245`**

The dedicated dropout fixture contains individual dropped prompts but no micro-batch with every prompt dropped.

- **Scenario.** A fault suppressing OCR only when the entire conditioning batch is empty could evade this regression. That case matters at the local micro-batch size of one. The original checker replay confirms the residual gap.
- **Smallest fix.** Include an entirely dropped micro-batch in the controlled regression. My seeded CPU probe found that seed 124 produces three such micro-batches while retaining the existing dropout and cap-diversity conditions.

**Evidence.** I independently counted 142 successful CPU tests and 412 killed mutations. All ten additions appear under their intended tests at `mutations_r23.log:250–259`. The planned post-start digest comparison is feasible through `wandb_run.json` (`scalesr/logbook.py:162–169`, `train/bind_ocr_loss/wandb_run.json:84`). The production trainer still relies on that external comparison for fresh-run equivalence.

No files were modified. No GPU or base model was used. I did not rerun either full suite. Actual CUDA memory headroom, gradient tolerances, distributed execution and GPU reload acceptance remain unverified pending the planned smoke.

**No BLOCKER or MAJOR findings remain.**

GATE2T_ASL1_R2_VERDICT: PASS
