#!/bin/bash
# Copies the SMALL files of the live runs folder into this repository's experiments/ folder, by an allow-list.
# The runs folder itself stays where it is: its launcher, queue and scoring scripts have its path built in.
# Not copied (too large for git, or reproducible): checkpoints and weights, restored test images, validation
# pictures (they are on W&B), per-image score records, the frozen and training copies of the code, figures.
#   experiments/export_from_runs_folder.sh [runs folder]      default /work/pixeltair_runs
# It only reads the runs folder. In experiments/ it overwrites what it exported before and removes nothing:
# a file that has gone from the runs folder stays here until it is removed by hand.
set -euo pipefail
S=${1:-/work/pixeltair_runs}
D=$(cd "$(dirname "$0")" && pwd)
[ -f "$S/HANDOFF.md" ] || { echo "not the runs folder: $S"; exit 1; }
copy() { mkdir -p "$(dirname "$2")"; cp -p "$1" "$2"; }

copy "$S/HANDOFF.md" "$D/HANDOFF.md"
for f in train_here.sh queue_next_run.sh watch_run.py status.sh pipeline_driver.sh; do copy "$S/$f" "$D/launch/$f"; done
mkdir -p "$D/scoring"
find "$S/diagnosis" -maxdepth 1 -type f \( -name '*.sh' -o -name '*.py' \) -exec cp -p {} "$D/scoring/" \;
for f in "$S"/manifests/*.jsonl; do copy "$f" "$D/manifests/$(basename "$f")"; done

# one folder per training run: what it was started with and what it logged (no weights, no pictures)
for run in "$S"/train/*/; do
  name=$(basename "$run")
  for f in config.yaml metrics.jsonl train.log wandb_run.json upload.log; do
    if [ -f "$run/$f" ]; then copy "$run/$f" "$D/runs/$name/$f"; fi
  done
  if [ -f "$S/train/$name.tree" ]; then copy "$S/train/$name.tree" "$D/runs/$name/code_copy.txt"; fi
done
for f in "$S"/train/queue_*.log; do if [ -f "$f" ]; then copy "$f" "$D/runs/$(basename "$f")"; fi; done

# text scores: the report and its tables per weights and test set
reports() {  # source folder of one evaluation, destination
  local f; for f in effects.md effects.csv cells.csv experiment.json; do
    if [ -f "$1/$f" ]; then copy "$1/$f" "$2/$f"; fi
  done
}
for ev in "$S"/eval/*/; do if [ -f "$ev/effects.md" ]; then reports "$ev" "$D/scores/released_weights/$(basename "$ev")"; fi; done
for ev in "$S"/trained_scores/*/step-*/eval/*/; do
  [ -f "$ev/effects.md" ] || continue
  run=$(basename "$(dirname "$(dirname "$(dirname "$ev")")")"); step=$(basename "$(dirname "$(dirname "$ev")")")
  case $step in *_smoke) continue ;; esac
  reports "$ev" "$D/scores/${run}_${step//-/_}/$(basename "$ev")"
done

# image quality: one table per weights, test set and condition
( cd "$S/iqa_unit" && find . -type f \( -name '*.csv' -o -name '*.json' \) ! -path './acceptance/five_images/*' ) | while read -r f; do
  copy "$S/iqa_unit/$f" "$D/image_quality/$f"
done
copy "$S/figures/explainer_page/index.html" "$D/explainer_page/index.html"
date '+%F %T %Z' > "$D/EXPORTED_AT.txt"
echo "exported to $D ($(du -sh "$D" | cut -f1))"
