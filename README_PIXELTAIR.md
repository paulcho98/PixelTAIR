# PixelTAIR: text-aware image restoration on ScaleSR (public copy)

This repository is ScaleSR 1.0.0 (tag `scalesr-1.0.0`, Apache 2.0) plus the PixelTAIR work on top of it.

Where to look:
- `experiments/HANDOFF.md`: Stage 1: the state at its end, every result table, what was running
- `experiments/phase1/`, `experiments/phase2/`: reports and result summaries of Phase 1 and of Phase 2, Stage A
  (snapshots of the dates in their commits; later results are not here yet)
- `docs/PIXELTAIR.md`: the runbook (configs, tests, how to launch)
- `reports/pixeltair/`: the Stage-1 spec and the review records (prompts and the reviewer's final answers)
- `experiments/scores/<weights>/<test set>/effects.md`: text scores; `experiments/image_quality/`: image quality
- `experiments/runs/<run>/`: config, metrics and log of each Stage-1 training run
- `experiments/launch/`, `experiments/scoring/`: the scripts the Stage-1 runs and the scoring were started with
- PHASE 2 CODE (added 29 Dec 2026, the state of that night; uncommitted before):
  - `scalesr/` (config, trainer, OCR loss, logbook), `configs/pixeltair/partial_*.yaml`: training with a part of the
    words given (three runs: condition gate, OCR loss on all words, random gate)
  - `scripts/phase2/training/`, `scripts/phase2/evaluation/`, `scripts/phase2/grounded_kv/`, `scripts/phase2/trace/`:
    audits and comparisons of those runs, the word key-value probe and the per-word trace of Stage A
  - `scripts/phase2/reader/`: training of the native reader on degraded inputs (`train.py`, `forward.py`, `lora.py`;
    two cards: `ranks.py`, `gradient_check.py`; abstention targets: `abstention.py`), the version-2 data side
    (`v2_*.py`: stored inputs, readability labels, mixed severity, the trained-reader standard) and the diagnostic
    (`diagnostic_*.py`)
  - `scripts/phase2/outside_systems/`: scoring of other systems' saved or rerun outputs with this repository's
    evaluation (`registry.json` lists the rows); `scripts/phase2/outside_runs/`: the reruns of OSEDiff, ODTSR and
    HYPIR with and without ground-truth text (the code of the DiT4SR and UniT reruns is left out, see below)
  - `tests/phase2/`: the CPU tests of all of the above

About this public copy:
- Personal information is replaced: user and collaborator names, e-mail addresses, home and work folders
  (`/work`, `/storage`, `/envs/...`, `/collaborator`, `/labmate...`, `/config`, `/secrets` stand for the real
  locations), other people's account names, and private page links. The scripts therefore name paths that do not
  exist as such, and file hashes quoted in the records refer to the original files.
- `scalesr/` and `train.py` are byte-identical to the code the Phase-2 partial-text runs train with. The Stage-1
  runs trained with the version of the commit "Experiment records: export of 2026-12-27 10:52 KST".
- Left out, because they concern a collaborators' system that is not published: three rows of
  `scripts/phase2/outside_systems/registry.json` (29 rows remain), the five lines of
  `tests/phase2/outside_systems/run_tests.py` that read those rows, half a sentence of one other row, and the
  folders `scripts/phase2/outside_runs/dit4sr_unit/` and `tests/phase2/outside_runs/dit4sr_unit/` (the reruns of
  DiT4SR and UniT, which are driven through the collaborators' repository). The ODTSR and HYPIR code imports small
  helpers from that folder (`common.py`, `build_prompts.py`, `compare_images.py`, `run_setting.py`), so it does not
  run from this copy.
- The launch scripts of Phase 2 and the results after Stage A are not in the repository yet.
- Not in the repository: checkpoints and weights, restored test images, validation pictures, per-image
  score records, raw review transcripts.
