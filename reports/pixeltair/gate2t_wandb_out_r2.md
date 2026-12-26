<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Disposition of G2T-REP-01 through G2T-REP-13

**Release recommendation — hold the five launches.** The original training-state divergence is fixed. I found five remaining MAJOR defects involving destination safety, preservation of validation evidence, and reporting errors on resume.

All source references below are to `frozen_r19` unless otherwise indicated.

| Round-1 finding | Disposition | Evidence |
|---|---|---|
| G2T-REP-01 | **RESOLVED** | `scalesr/trainer.py:13,205-215`, `logbook.py:163-173`. The SDK runs in another process. A real SDK retry during degradation left training unchanged in my reproduction. |
| G2T-REP-02 | **RESOLVED** | `logbook.py:104-105,141-153`, `validation.py:177-184`, `trainer.py:224-232`. Abandoned scalar validations are discarded. Changed image count and weight selection trigger new measurements. Picture preservation has a separate defect below. |
| G2T-REP-03 | **RESOLVED** | `validation.py:33-70,157-166`, `trainer.py:84-86`. All 152 stored inputs matched my one-thread recomputation exactly. |
| G2T-REP-04 | **RESOLVED** | `trainer.py:279-281,295-296`. The measured optimizer rates and JSONL rates were both `0`, `5e-7`, `1e-6`. The original `train.log` convention is preserved. |
| G2T-REP-05 | **RESOLVED** | `models/training.py:55-62`. The actual configuration parser followed by device selection rejected `text.prompt_device=[]` for two text processes. |
| G2T-REP-06 | **RESOLVED** | `logbook.py:175-196`. A deliberately delayed real SDK exit handler no longer holds the trainer indefinitely. Orphan cleanup has a separate defect below. |
| G2T-REP-07 | **PARTLY** | `logbook.py:110-132`, `validation.py:260-266`, `trainer.py:297-310`. ENOSPC, failed run-file creation and truncated JSONL recovery passed. Reporting-file reads on resume remain capable of terminating training. |
| G2T-REP-08 | **PARTLY** | `upload.py:46-59,92-131,154-163`. The persistent record replaces the lossy queue. Repeated validations can destroy earlier pictures, and an orphan can retain the upload lock. |
| G2T-REP-09 | **PARTLY** | `logbook.py:33-62,155-161`, `upload.py:32-36,96-110`. Environment sweep/launch guards and changed entity/project refusals passed. Other destination-selection paths remain unsafe. |
| G2T-REP-10 | **RESOLVED** | `upload.py:107-130`, `docs/PIXELTAIR.md:251-267`. Recovery replays the record using explicit history steps. The old `wandb sync` recovery prescription is gone. Online continuation remains unverified. |
| G2T-REP-11 | **RESOLVED** | `tests/pixeltair/test_reports.py:200-268,321-333`. The principal comparisons now use the real offline SDK in a separate process. I independently repeated the bind-plus-OCR and two-process comparisons. |
| G2T-REP-12 | **RESOLVED** | `tests/pixeltair/recording.py:76-86`, `tiny_training.py:59-63`. Validation forwards are excluded from intervention accounting. The two-process miniature passed those checks with validation enabled. |
| G2T-REP-13 | **RESOLVED** | `docs/PIXELTAIR.md:297-298`. Both the recognizer requirement and shared validation inputs are listed. |

## B. Bitwise guarantee

**Passed on the CPU miniature.** I ran the real trainer with the bind-plus-OCR configuration, two loader workers, validation every step and W&B 0.25.0 uploading offline.

| Compared state | Four steps straight through | Stop at 2, resume to 4 |
|---|---|---|
| Training LQ/HQ samples and conditioning | Identical | Identical |
| Generator and discriminator weights | Identical | Identical |
| EMA and exported EMA weights | Identical | Identical |
| Both optimizers and schedulers | Identical | Identical |
| Saved RNG states and training step lines | Identical | Identical |

The uninterrupted reporting run delivered nine local lines. The resumed reporting run delivered ten, including its resume marker.

I also repeated the round-1 retry reproduction on a sentence run with zero loader workers. I coordinated a real `wandb.sdk.lib.retry.Retry` failure in the uploader during the fourth training degradation. The retry took its random draw while the trainer was inside degradation. Python, NumPy and Torch RNG states in that process remained unchanged. All five training samples and the saved training results matched.

The two-process CPU comparison also passed with validation, actual offline W&B and separate prompt-device settings. Recorded generator gradients, samples and accumulation flags matched on both ranks.

**The tests compare what the central guarantee requires.** `test_reports.py:223-243` reads the saved state and weight files, and `test_trainer.py:919-928` converts tensors to dtype, shape and complete bytes. The tests compare corresponding interrupted executions with reporting off and on. They do not establish equivalence between an uninterrupted execution and an interrupted one. Those executions deliberately seed the loader differently on resume at `trainer.py:199-201`.

I found no new training dependency on the parameter digest, detached window accumulation, checkpoint ordering, or validation weight swaps. The RNG restoration covers the current CUDA device, as before. The separate prompt-device forwards use restored device contexts and frozen evaluation-mode modules. GPU bitwise equality remains unproven.

## C. New and remaining production defects

### G2T-REP-R2-01 — MAJOR — W&B settings files can redirect the run

`scalesr/upload.py:32-36,94-110,129-130`, `scalesr/logbook.py:44-48`

The foreign-context check examines environment variables only. W&B 0.25.0 also accepts sweep and launch settings from global and workspace settings files.

I reproduced this offline using isolated synthetic settings under `/tmp`, with no sweep or launch environment variables.

| Requested destination | Inherited settings | Actual SDK destination |
|---|---|---|
| `owner/PixelTAIR/<generated-id>` | Ordinary entity/project/ID | Requested destination |
| Same | `sweep_id = old-sweep` | `other-team/other-project/other-id` |
| Same | `launch = true` | `other-team/other-project/other-id` |

Both redirected uploads exited successfully. `wandb_delivered.json` recorded the **requested** destination despite the SDK having used the other one.

The installed sources explain the result. `wandb/sdk/wandb_setup.py:217-231` loads settings files before environment overrides. `wandb_settings.py:2259-2287` accepts these settings. `wandb_init.py:236-257` clears the explicit destination in a sweep or launch context.

The owner's exported API key normally takes precedence over credentials in settings files and `.netrc` (`wandb_login.py:46-52`). That does not prevent the destination override.

**Smallest fix:** reject effective SDK sweep/launch settings in the uploader before initialization, or isolate its settings from inherited contexts. Verify the returned entity, project and ID before logging anything. Never certify a different destination as delivered.

### G2T-REP-R2-02 — MAJOR — A surviving uploader can send resumed rows to the previous account

`scalesr/upload.py:65-82,96-127,143-163`, `docs/PIXELTAIR.md:263-266`

The orphan timer starts only inside `Control.wait()`. An uploader blocked in initialization or another SDK operation cannot observe parent death while blocked. An uploader which already received the clean finish message can also remain blocked without arming that timer.

I reproduced the following offline with the orphan timeout reduced to one second.

1. The uploader acquired the lock and became blocked inside SDK initialization.
2. Its control pipe closed. After 2.5 seconds it still owned the lock. A manual upload was refused.
3. I moved the destination file aside as the runbook permits, created a new destination and appended a resumed training row.
4. The old uploader recovered and sent that new row to the previous run. The new uploader subsequently sent it to the new run too.

I decoded both offline history files and confirmed the same resumed row in each.

With unchanged destination settings, this primarily delays recovery. With a deliberate destination change, it becomes an account-safety failure.

**Smallest fix:** monitor parent death independently of SDK progress, enforce a deadline even during SDK teardown, and bind each uploader to an immutable destination generation. Stop consuming the record when that generation changes. Read and validate the destination after acquiring the lock.

### G2T-REP-R2-03 — MAJOR — A fresh launch can silently adopt another run's destination

`scalesr/trainer.py:100-107`, `scalesr/logbook.py:54-62,155-161`

Fresh training refuses an existing `train.log`. It nevertheless accepts an output folder containing an existing `wandb_run.json` if `train.log` is absent. Destination checking runs only on resume. `prepare()` reuses any existing run file without comparing its destination or experiment identity.

I reproduced an offline fresh start requesting `owner/PixelTAIR` against a directory containing old reporting metadata. The uploader used `old-team/old-project/existing` and reported success.

An ordinary partial cleanup of an old output folder can therefore associate a new experiment with the wrong account and existing W&B history. Existing history steps can also cause the uploader to skip the beginning of the new record.

**Smallest fix:** refuse existing reporting metadata or a previous record on a fresh launch. On resume, compare the stored experiment identity as well as the entity and project before reusing the run.

### G2T-REP-R2-04 — MAJOR — Revalidation overwrites the earlier local evidence

`scalesr/validation.py:228-239`, `scalesr/logbook.py:134-139`, `scalesr/upload.py:119-123`

The new validation identity correctly distinguishes scalar measurements. Picture paths still depend only on optimizer step and image ID.

I reproduced this by returning from step 3 to checkpoint 2 and continuing:

| Measurement | First picture SHA-256 prefix |
|---|---|
| Original step 3 | `8fecb7f1825340` |
| Replacement step 3 | `a8411ec7acf724` |
| Original step-3 record reopened afterward | `a8411ec7acf724` |

The original picture was lost. Both rows now refer to the replacement picture.

I then changed `validation.images` and `validation.weights` at step 4. The old row retained its four-column caption, including trained weights, but reopening its file returned a three-column, EMA-only picture. A later upload would publish that misleading caption and image together.

This affects recovery of the owner's ordinary interrupted runs, even when all settings remain unchanged.

**Smallest fix:** assign each validation an immutable picture directory or filename using its measurement identity or a unique occurrence ID. Publish pictures atomically before appending their record row. Never overwrite a picture referenced by an existing row.

### G2T-REP-R2-05 — MAJOR — Reporting I/O can still prevent resume

`scalesr/logbook.py:54-57,104-105`, `scalesr/trainer.py:82-86,205-207`

The exception boundary covers record writes, uploader startup and shutdown. It does not cover all reporting-file discovery and reads.

I reproduced an actual `PermissionError` from an unreadable `wandb_run.json` during resume preflight. I also injected `EIO` into the metadata read and the `metrics.jsonl` existence check. Both escaped into the training caller.

A checkpoint can therefore remain perfectly usable while a reporting-file permission or filesystem error prevents the run from continuing.

The ENOSPC probes for metrics, pictures and run-file creation otherwise passed. The miniature completed training and saved its EMA despite those failures. A truncated JSONL line was skipped and a subsequent append remained readable.

**Smallest fix:** handle reporting metadata read/stat failures separately from genuine destination mismatches. Warn and disable uploading when the destination cannot be established safely. Guard resume-marker discovery and disable the affected record output on I/O failure. Keep refusing actual destination changes.

### Other production checks

**Process creation, signals and shutdown.** `logbook.py:163-173` uses a subprocess with an exec boundary, redirected output, a private stdin pipe and a new session. I found no inherited CUDA computation or DDP operation executed by the uploader. Loader workers can inherit the pipe's write end, but normal shutdown sends explicit bytes. The parent-PID check handles inherited writers while the uploader is polling. The supplied killed-parent test passed independently.

Torch's elastic launcher signals the rank process groups. The uploader is outside those groups. A tmux Ctrl-C can terminate training without waiting for that uploader. Rank one executes no reporting and can wait in its next collective during validation. The configured 7,200-second timeout comfortably exceeds the observed validation durations.

`logbook.py:180-196` uses a 180-second communication timeout and two additional five-second waits. I delayed the real SDK service exit handler and reduced the communication timeout to five seconds. `close()` returned in 5.008 seconds. The explicit waits are bounded. Ordinary filesystem operations and process creation have no independent deadlines.

W&B's service starts another session on Linux (`wandb/sdk/lib/service/service_process.py:62-102`). I confirmed distinct uploader and core process groups. Consequently, killing the uploader's group does not directly kill `wandb-core`. The supplied core logs show its own parent-death monitoring. This does not reintroduce the original trainer exit-handler hang.

**History and replay.** I decoded the actual offline histories, including a separate damaged-record probe. Physical line indices were preserved across skipped damaged lines and resume markers. For example, valid records at indices `0,1,4,5` became history steps `0,1,4,5` with the expected `part` values.

The installed `wandb_run.py:1630-1633` initializes `run.step` from the service's `starting_step`. The Python sender implementation at `sdk/internal/sender.py:760-763` computes the last `_step` plus one for nonempty history. That is consistent with the uploader's intended cursor. The active SDK uses the compiled core service, whose online response I could not verify.

Explicit-step logging defaults to `commit=False` (`wandb_run.py:1883-1889`). The next step or finish flushes the pending row. A crash can therefore leave a row pending for replay. If the online cursor is incorrect, training remains independent and the JSONL record survives, but automatic replay may duplicate or skip rows. The claimed exactly-once online delivery remains unproven.

**Validation.** I verified 118,343 training images, 1,152 exclusions, 152 held-out siblings and 325 annotations. The stored inputs match the sorted held-out names.

| Input computation | SHA-256 prefix | Channel differences against stored file |
|---|---|---:|
| Recomputed, one thread | `adbde87f10d4f5d8` | 0 |
| Recomputed, four threads | `a4dafe868e59f6b2` | 1,009 |
| Loaded file, one or four threads | `adbde87f10d4f5d8` | 0 |

My resume probe produced validation steps `[0,1,2,3,3,4]` after restoring checkpoint 2. The two step-3 parameter digests differed. Changing image count and weight selection each caused a new step-4 measurement. An unchanged second resume reused it. The independent saved-weight validation comparison passed for EMA and trained weights.

**Everything off.** I compared `frozen_r19`, `frozen_r18c` and `frozen_r17` with no text, bind plus OCR and sentence conditioning, including a stop at step 2 and resume to step 3. All 51 compared fingerprints matched across the three trees, including samples, gradients, intervention records, checkpoints, optimizer state, EMA and logs. The established code-hash resume guard remains in force across different source versions.

I confirmed the stated change-set boundary by recursive comparison, excluding generated bytecode.

## D. Notes and verification limits

**G2T-REP-R2-06 — MINOR — `trainer.py:13`, `tests/pixeltair/gpu_training.py:18-39`, `test_reports.py:15-27`.** The production import order works. My import trace showed that `scalesr.config` already loads Accelerate, without W&B. The actual attempted W&B import came from `timm/utils/summary.py:9`, and the sentinel blocked it. The launcher import also left W&B unloaded. However, the GPU smoke and ordinary test import orders load `timm` first, leaving 280 W&B submodules loaded despite `setdefault`. Move the guard ahead of those imports in training test entry points. I observed no SDK initialization in the trainer.

**G2T-REP-R2-07 — MINOR — `logbook.py:171`, `upload.py:105`.** Empty `CUDA_VISIBLE_DEVICES` does not disable W&B's GPU telemetry. Both supplied offline histories contained 88 GPU statistic keys covering all eight host cards. This is monitoring evidence, with no evidence of model computation or CUDA allocation by the uploader. Disable automatic system statistics and machine probing in the uploader using the installed SDK's `x_disable_stats` and `x_disable_machine_info` settings.

**G2T-REP-R2-08 — MINOR — `upload.py:118-123`.** The numeric-only filter drops `validation_of`. Changed validation subsets therefore appear under the same metric names without their image count or input identity in W&B. The local record retains the distinction. Include measurement metadata with the uploaded values so readers can interpret changed subsets.

**G2T-REP-R2-09 — MINOR — `upload.py:103,138-156`.** Manual invocation without `--offline` explicitly requests online mode, even if `WANDB_MODE=offline` is inherited. Document the required manual offline flag or honor the environment consistently. I used `--offline` for every real manual uploader probe.

### Supplied evidence at final inspection

| Evidence | Observed result |
|---|---|
| `cpu_affected_r19.log` | 48 passing test lines, no failure lines, ending at `test_trainer.test_two_processes`. No completion marker or reporting-test results in that file. |
| `mutations_affected_r19.log` | All **202** affected mutations killed. |
| `cpu_suite_r19.log`, `mutations_r19.log` | Neither file present at final inspection. |
| `smoke_r19_launch.log:17` | Three steps, exit 0 at 17:25:34. |
| `smoke_r19_launch_resumed.log:15` | Resume to step 4, exit 0 at 17:30:40. |
| `smoke_r19_launch_memory.log` | Peak sampled memory of 38,585 / 38,583 / 17,851 / 17,757 MiB. At most one uploader observed concurrently. |

The real smoke produced validations at steps 0, 2, 3 and 4, taking approximately 180–187 seconds each. I decoded both offline W&B files for run `4dd02318`. All numeric history values matched their local rows. All 32 distinct validation pictures and captions matched the local originals. The resumed history correctly skipped resume-marker index 6 and logged step-4 training and validation at indices 7 and 8.

**Verification limits:** I used CPU-only probes, offline W&B and temporary scratch space under `/tmp`. I changed no reviewed files, used no GPU, loaded no released base model and made no online W&B calls. GPU bitwise repeatability, live account authentication, online cursor behavior, recovery during a real network outage and full 5,000-step stability remain unverified.

GATE2T_WANDB_R2_VERDICT: FAIL
