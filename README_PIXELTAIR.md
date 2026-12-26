# PixelTAIR: text-aware image restoration on ScaleSR (public copy)

This repository is ScaleSR 1.0.0 (tag `scalesr-1.0.0`, Apache 2.0) plus the PixelTAIR work on top of it.

Where to look:
- `experiments/HANDOFF.md`: the current state, every result table so far, and what is running
- `docs/PIXELTAIR.md`: the runbook (configs, tests, how to launch)
- `reports/pixeltair/`: the spec and the review records (prompts and the reviewer's final answers)
- `experiments/scores/<weights>/<test set>/effects.md`: text scores; `experiments/image_quality/`: image quality
- `experiments/runs/<run>/`: config, metrics and log of each training run
- `experiments/launch/`, `experiments/scoring/`: the scripts the runs and the scoring were started with

About this public copy:
- Personal information is replaced: user and collaborator names, e-mail addresses, home and work folders
  (`/work`, `/envs/...`, `/collaborator`, `/config`, `/secrets` stand for the real locations), other
  people's account names, and private page links. The scripts therefore name paths that do not exist as such.
- `scalesr/` and `train.py` are byte-identical to the code all runs trained with. Other files had only such
  names and paths replaced, so file hashes quoted in the records refer to the original files.
- Not in the repository: checkpoints and weights, restored test images, validation pictures, per-image
  score records, raw review transcripts.
