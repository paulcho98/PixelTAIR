<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Can reporting change training?

**G2T-REP-01 — BLOCKER — `scalesr/trainer.py:198-206`, `scalesr/logbook.py:76-89`, `scalesr/data/dataset.py:15-25`**

The W&B uploader shares Python’s global random generator with image degradation. Saving and restoring the generator around validation cannot isolate concurrent draws. W&B 0.25.0 uses `random.random()` for retry delays (`wandb/sdk/lib/retry.py:299`). Its asynchronous account lookup can continue retrying after the lookup timeout (`wandb/sdk/lib/server.py:26-38`).

I reproduced this using the real offline SDK and a simulated failed account lookup, scheduling its retry during degradation in a miniature sentence run with `data.num_workers=0`.

| Compared result | Identical |
|---|---|
| All four HQ samples | Yes |
| Fourth degraded training sample | **No** |
| Generator and discriminator weights | **No** |
| Both optimizer states | **No** |
| EMA | **No** |
| Schedulers | Yes |

The owner's four loader workers isolate training degradation from this particular race. Validation degradation still runs in the main process. A separate retry probe changed 764,160 channel values in the first real validation image.

**Smallest reliable fix:** run W&B in a separate spawned process, with independent random generators and bounded communication. Add a regression test exercising an outstanding SDK retry during degradation.

**Other isolation checks passed.** I reproduced the supplied bind-plus-OCR comparison straight through and across resume. I also passed a two-process CPU comparison combining real offline W&B, validation and per-process prompt settings. Both ranks' recorded generator gradients, inputs, accumulation flags and saved training results matched.

I forced an exception during an EMA forward. The original parameter storage, values, gradients, EMA, module modes, registered buffers, Python/NumPy/Torch CPU random states and grad/autocast modes were restored. The frozen recognizer and perceptual network remained unchanged.

The existing RNG snapshot covers only the current CUDA device (`checkpoint.py:17-27`). I found no stochastic operation on the separate frozen prompt card in these forwards. Its device context is restored. Step-zero validation initializes the ordinary frozen prompt cache and releases redundant weights early. I found no training dependency on the timing of those operations.

`Window.add` accumulates detached tensors without a new `.item()` inside the accumulation window. EMA updates and validation occur after synchronized optimizer steps. The other rank can advance to its next collective while rank zero validates. The configured 7,200-second timeout comfortably exceeds the recorded validation durations. Checkpoint barriers precede validation, and the final barrier follows uploader shutdown.

## B. Validation set and reported quantities

**G2T-REP-02 — MAJOR — `scalesr/trainer.py:191-193,214-219`, `scalesr/logbook.py:184-189`**

Validation deduplication accepts any previous result with the same step number, including results from an abandoned training continuation.

For the planned launch, interrupt after validation at step 1,750 and resume from checkpoint 1,000. Training re-seeds the loader on resume. Steps 1,250, 1,500 and 1,750 can now have different weights, yet their old validation results suppress the new measurements.

I reproduced this at miniature step 3 after restoring step 2. The two training rows had different losses, and the retained validation PSNR differed from a fresh measurement of the newly saved step-3 weights.

Changing `validation.images` or `validation.weights` on resume also leaves the old result sufficient to suppress a newly requested measurement.

**Smallest fix:** disregard previous results beyond the restored checkpoint, distinguish abandoned history, and reuse a checkpoint-step validation only when its measurement settings and input digest match.

**G2T-REP-03 — MAJOR — `scalesr/validation.py:120-128`, `scalesr/data/satext.py:40-44`**

Fixed seeds alone do not guarantee identical degraded inputs across CPU execution settings. I recomputed all 152 inputs with the same files and seeds.

| Torch CPU threads | Input digest prefix |
|---|---|
| 1 | `adbde87f10d4f5d8` |
| 4 | `a4dafe868e59f6b2` |

Even the first 16 images differed in 29 channel values by one intensity level. A change in CPU thread settings on another launch or resume violates the exact-input contract, independently of G2T-REP-01.

**Smallest fix:** generate the validation inputs with a fixed CPU execution configuration in an isolated process, or prepare one immutable set of inputs and verify its digest at every start.

**G2T-REP-04 — MINOR — `scalesr/trainer.py:267-268,282-284`**

The reported learning rate is the rate for the next optimizer update. My warmup probe measured actual rates of `0`, `5e-7`, `1e-6` while the reported rates were `5e-7`, `1e-6`, `1.5e-6`.

**Smallest fix:** capture the optimizer's learning rate before `optimizer.step()` for the reporting window. Preserve the existing `train.log` format.

**Set and metric checks passed.** I independently matched the 119,495 image files against the exclusions and manifests. There are exactly 118,343 training images and 152 excluded siblings, with no overlap with training, any of the three SA-Text test manifests, or the 847-image Real-Text manifest. The 325 annotations give 311 usable words.

The step means, including partial accumulation windows, are correct for the first rank as documented. Accuracy is case-sensitive exact-word accuracy. CER is total edit distance divided by total reference characters. PSNR averages per-image dB values using clamped predictions. EMA/raw and text/no-text labels correspond to the intended forwards. The weighted discriminator-independent objectives agree with the training definitions.

## C. Per-process cards

**G2T-REP-05 — MAJOR — `scalesr/models/training.py:43-58`, `docs/PIXELTAIR.md:206-210`**

An explicitly empty device list bypasses the promised length check. I reproduced `text.prompt_device=[]` returning `[None, None]` for two text-training processes. This places the understanding weights alongside each generator, which the runbook says does not fit on the target 48 GB cards.

**Smallest fix:** distinguish an absent setting from an explicitly supplied empty list. Validate the length of every supplied list before loading weights.

**Placement checks otherwise passed.** The owner's four-card layout, the three-card shared arrangement, the four-process mappings and the single-device spelling resolve correctly. Cross-generator and out-of-range assignments are refused for the documented single-node layouts.

The ignored modules are frozen understanding modules. The generation-side trainable parameters remain in DDP and EMA. I inspected the released, resumed raw and resumed EMA weight-file headers. Each contains the same 588 LoRA tensors and four VES tensors, with matching keys and shapes. No frozen prompt copy was added to these files, and no placement or reporting settings entered their experiment identity.

## D. W&B reliability and account safety

**G2T-REP-06 — MAJOR — `scalesr/logbook.py:165-168,196-201`, `scalesr/trainer.py:320-323`**

The 180-second thread join does not bound process exit. W&B registers an interpreter exit handler that calls service teardown and ultimately waits indefinitely for the SDK subprocess (`wandb/sdk/lib/service/service_connection.py:72-82,297-335`, `service_process.py:55-57`).

I instrumented the real offline SDK and confirmed that this join runs on the main thread after `Logbook.close()` returns. A hung service can therefore keep the training launcher alive indefinitely. Additionally, the SDK's online stop-status handler can interrupt the training main thread directly (`wandb_run.py:295-303`).

**Smallest fix:** isolate SDK initialization, execution and exit handlers in a separately managed process with a termination deadline.

**G2T-REP-07 — MAJOR — `scalesr/logbook.py:85-89,178-189`, `scalesr/validation.py:183-190`, `scalesr/trainer.py:284-286`**

Reporting I/O can terminate training. Run-ID creation, JSONL appending and picture saving execute synchronously without error handling. I injected `ENOSPC` into the ID and metrics writes and both exceptions escaped. A metrics failure on checkpoint step 1,000 occurs before the checkpoint is saved.

An interrupted JSONL write creates another failure mode. `validated()` parses every preceding line without recovery. A truncated record raised `JSONDecodeError` in my probe.

**Smallest fix:** isolate reporting I/O failures, warn and disable the affected output while preserving checkpoint progress. Write the ID atomically and recover an incomplete JSONL tail before appending or scanning.

**G2T-REP-08 — MAJOR — `scalesr/logbook.py:110-147,149-167`**

Offline fallback only handles exceptions raised directly by SDK calls. `run.log()` publishes asynchronously. A network outage can leave the SDK retrying without raising to `attempt()`. The queue eventually drops entries, including potentially its shutdown sentinel. A failure raised by `finish()` opens a new offline run and immediately finishes it without replaying the failed run's records.

**Smallest fix:** retain a replayable local record of metrics and pictures, track delivery progress, and make offline recovery independent of the stalled SDK instance. Give shutdown a separate control path.

**G2T-REP-09 — MAJOR — `scalesr/logbook.py:22-34,85-105`, `scalesr/experiment.py:24-32`**

Account and run continuity are insufficiently protected. W&B 0.25.0 discards explicit project, entity and run ID in an inherited sweep or launch context (`wandb_init.py:236-257`). In an offline probe with a synthetic inherited sweep, I requested one team and project and observed the inherited team, project and a different run ID.

Even in an ordinary environment, only the ID is persisted. Changing the entity or project on resume can create a different online run with that same ID.

**Smallest fix:** reject incompatible inherited sweep/launch contexts before loading the model. Persist the resolved W&B destination and ID together, and explicitly distinguish continuation from a requested destination change.

**G2T-REP-10 — MAJOR — `scalesr/logbook.py:128-131,198-200`, `docs/PIXELTAIR.md:244,250-253`**

The recommended recovery command does not ensure that two offline parts append correctly. I inspected the supplied step-10-to-12 resume files. They share an ID, but the second file restarts W&B's internal history counter at zero. The installed `wandb sync` implementation enables resume only with `--append` (`wandb/sync/sync.py:278-282`). Its default history offset is zero.

**Smallest fix:** prescribe chronological, append-aware recovery for subsequent offline segments, with an explicit destination and safeguards against replaying an already synchronized part. Verify the merged history before relying on it.

**Authentication checks:** missing package, entity and project are checked early. The installed SDK normally consults `WANDB_API_KEY` before `.netrc`. Explicit entity and project prevailed in my ordinary offline environment. `resume="allow"` requests continuation of an existing online ID and permits creation if absent. These online outcomes were inspected in code only.

## E. Everything off and change-set boundary

No additional production finding for the default training path.

I confirmed the stated thirteen changed source, test and documentation files relative to `frozen_r17`. The working sources match `frozen_r18c`. Literal recursive diffs also report generated `__pycache__` differences.

My independent reports-off miniature comparison against r17, including a stop and resume, matched training samples, gradients, generator, discriminator, EMA, optimizer and scheduler states, saved RNG states and training log. With identical fixture inputs, the experiment metadata differed only in the expected code hash. Consequently an existing r17 checkpoint is still refused by the established cross-code-version resume guard.

The two earlier smoke-test notes are addressed. The supplied suite and mutation logs contain 131 passing tests and 359 killed mutations.

## F. Notes

**G2T-REP-11 — MINOR — `tests/pixeltair/test_reports.py:165-205,220-246,573-590`**

The tensor comparisons genuinely use dtype, shape and complete tensor bytes. The principal comparisons use a W&B stand-in. The two-process reporting test enables validation alone, and the real offline test checks output existence. The tests compare matching interrupted runs with reporting off and on. They do not establish equivalence between an uninterrupted run and a resumed run. Add the combined offline comparison and delayed-retry regression described above.

**G2T-REP-12 — MINOR — `tests/pixeltair/gpu_training.py:176-184`, `tests/pixeltair/recording.py:189`**

Enabling validation in the GPU training smoke records additional forwards and violates the assertion requiring one forward per training micro-batch. Filter validation forwards from the training recorder. The documented default smokes remain unaffected.

**G2T-REP-13 — MINOR — `docs/PIXELTAIR.md:280`**

The recognizer is listed as necessary only for OCR-loss cells. Validation requires it in all five cells. Update the dependency table.

**Verification limits:** CPU and offline probes passed the ordinary isolation cases and reproduced the failures above. I used no GPU, loaded no released base model, made no online W&B calls and changed no repository files. GPU bitwise behavior, four processes sharing six cards, long-run memory stability, live authentication, network recovery and merged online history remain unverified.

**Release recommendation:** hold the five launches. The reproduced training-state divergence alone violates the hard requirement, and the stale-validation, shutdown and account-selection defects also affect the intended operating model.

GATE2T_WANDB_R1_VERDICT: FAIL
