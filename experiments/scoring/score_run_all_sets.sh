#!/bin/bash
# The final weights of ONE run on all four test sets (Real-Text, SA-Text levels 2, 1, 3), ONE JOB AT A TIME on
# one card: text scores, then image quality. Stops at the first failure; what exists already is skipped.
#   score_run_all_sets.sh <run> <card> "<conditions>"      conditions e.g. "C0 C4 C5", "C0 C1", "C0 C4"
# The run's folders must be listed in score_iqa_unit.sh for the image quality.
R=/work/pixeltair_runs; run=${1:?run} card=${2:?card} cells=${3:?conditions}
cd $R || exit 1
for set in realtext satext_lv2 satext_lv1 satext_lv3; do
  if [ -e trained_scores/$run/step-5000/eval/$set/effects.md ]; then echo "$(date +%T) exists already, skipped: $run, $set"
  else CELLS="$cells" bash diagnosis/score_trained.sh $run 5000 $set $card || exit 1; fi
  bash diagnosis/score_iqa_unit.sh $set $card || exit 1
done
