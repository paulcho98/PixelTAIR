#!/bin/bash
# SA-Text levels 1 and 3 for the released weights and the three finished text runs, ONE JOB AT A TIME on one
# card: text scores first, then the image quality of those folders. Stops at the first failure; what exists
# already is skipped, so it can be started again.
#   score_levels_chain.sh <card>
R=/work/pixeltair_runs; card=${1:?card}
cd $R || exit 1
for set in satext_lv1 satext_lv3; do
  if [ -e eval/$set/effects.md ]; then echo "$(date +%T) exists already, skipped: released weights, $set"
  else bash diagnosis/score_released.sh $set $card || exit 1; fi
  # run : conditions (bind runs: no text, bind, bind shuffled; the sentence run: no text, sentence)
  for spec in "bind_ocr_loss:C0 C4 C5" "sentence:C0 C1" "bind:C0 C4 C5"; do
    run=${spec%%:*}; cells=${spec#*:}
    if [ -e trained_scores/$run/step-5000/eval/$set/effects.md ]; then echo "$(date +%T) exists already, skipped: $run, $set"; continue; fi
    CELLS="$cells" bash diagnosis/score_trained.sh $run 5000 $set $card || exit 1
  done
  bash diagnosis/score_iqa_unit.sh $set $card || exit 1
done
