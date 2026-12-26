#!/bin/bash
# Waits until BOTH runs without text input have finished properly (final checkpoint and averaged weights
# there, no process left), then does all test-set scoring that is still missing, ONE JOB AT A TIME on one
# card (one scoring job slows a training run beside it by about 3 to 7 %, two at once by up to 20 %):
#   1. Real-Text, then SA-Text level 2: no_text and no_text_ocr_loss (conditions no text and bind: the
#      harness needs a second condition, and it shows whether a model trained without text responds to it)
#   2. SA-Text level 1, then level 3: released weights, bind_ocr_loss, sentence, bind, no_text, no_text_ocr_loss
# with the image quality after each test set. Stops at the first failure; what exists already is skipped,
# so it can be started again. If a run stops without its final checkpoint, or the runs have not finished
# by 03:00 on 27 Dec, it starts nothing.
#   score_after_no_text_runs.sh <card>
# The last line it prints is CHAIN_END exit=<code> (0 = everything done, 2 = not started).
R=/work/pixeltair_runs; card=${1:?card}
cd $R || exit 1
deadline=$(date -d '2026-12-27 03:00' +%s)
finished() { [ -e train/$1/state/step-5000/complete ] && [ -s train/$1/weights/ema-step-5000.safetensors ]; }
alive() { pgrep -f "paths.output_dir=$R/train/$1\$" > /dev/null || pgrep -f "train_here.sh $1 " > /dev/null; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$card" | tr -d ' '; }
echo "$(date '+%F %T') waiting for no_text and no_text_ocr_loss to finish; then scoring on card $card"
while true; do
  done_runs=0
  for run in no_text no_text_ocr_loss; do
    alive $run && continue
    sleep 30; alive $run && continue
    if finished $run; then done_runs=$((done_runs + 1))
    else echo "$(date '+%F %T') NOT STARTED: $run has stopped without its final checkpoint"; echo "CHAIN_END exit=2"; exit 2; fi
  done
  [ $done_runs -eq 2 ] && break
  if [ "$(date +%s)" -gt "$deadline" ]; then echo "$(date '+%F %T') NOT STARTED: the runs had not finished by 03:00"; echo "CHAIN_END exit=2"; exit 2; fi
  sleep 60
done
echo "$(date '+%F %T') both runs have finished"
for i in $(seq 1 30); do [ "$(used)" -lt 1000 ] && break; sleep 20; done
if [ "$(used)" -ge 1000 ]; then echo "$(date '+%F %T') NOT STARTED: card $card is not empty ($(used) MiB in use)"; echo "CHAIN_END exit=2"; exit 2; fi

one() {  # kind run conditions set
  local kind=$1 run=$2 cells=$3 set=$4
  if [ "$kind" = released ]; then
    if [ -e eval/$set/effects.md ]; then echo "$(date +%T) exists already, skipped: released weights, $set"; return 0; fi
    bash diagnosis/score_released.sh $set $card
  else
    if [ -e trained_scores/$run/step-5000/eval/$set/effects.md ]; then echo "$(date +%T) exists already, skipped: $run, $set"; return 0; fi
    CELLS="$cells" bash diagnosis/score_trained.sh $run 5000 $set $card
  fi
}
chain() {
  local set
  for set in realtext satext_lv2; do
    one trained no_text "C0 C4" $set && one trained no_text_ocr_loss "C0 C4" $set && bash diagnosis/score_iqa_unit.sh $set $card || return 1
  done
  for set in satext_lv1 satext_lv3; do
    one released - - $set && one trained bind_ocr_loss "C0 C4 C5" $set && one trained sentence "C0 C1" $set \
      && one trained bind "C0 C4 C5" $set && one trained no_text "C0 C4" $set && one trained no_text_ocr_loss "C0 C4" $set \
      && bash diagnosis/score_iqa_unit.sh $set $card || return 1
  done
}
chain; echo "CHAIN_END exit=$?"
