#!/bin/bash
# All test-set scoring that is still missing, in parallel lanes, ONE JOB PER CARD. Only for a time when no
# training run is going (several scoring jobs at once slow a training run down by 10 to 20 %).
#   phase 1, text scores:  SA-Text levels 1 and 3 for the released weights, bind_ocr_loss, sentence, bind;
#                          all four test sets for no_text and no_text_ocr_loss (conditions no text and bind:
#                          the harness needs a second condition, and it shows whether a model trained
#                          without text still responds to it)
#   phase 2, image quality of every folder listed in score_iqa_unit.sh, one lane per test set
#   score_all_runs_all_sets.sh <six cards, e.g. 0,1,2,3,6,7>
# A lane stops at its first failure; what exists already is skipped, so the script can be started again.
# Lane logs: logs/score_all_<lane>.log. The last line this script prints is ALL_SCORING_END failed_lanes=<n>.
R=/work/pixeltair_runs
cd $R || exit 1
IFS=, read -r c1 c2 c3 c4 c5 c6 <<< "${1:?six cards, e.g. 0,1,2,3,6,7}"
[ -n "$c6" ] || { echo "give six cards, e.g. 0,1,2,3,6,7"; exit 1; }
one() {  # kind run conditions set card
  local kind=$1 run=$2 cells=$3 set=$4 card=$5
  if [ "$kind" = released ]; then
    if [ -e eval/$set/effects.md ]; then echo "$(date +%T) exists already, skipped: released weights, $set"; return 0; fi
    bash diagnosis/score_released.sh $set $card
  else
    if [ -e trained_scores/$run/step-5000/eval/$set/effects.md ]; then echo "$(date +%T) exists already, skipped: $run, $set"; return 0; fi
    CELLS="$cells" bash diagnosis/score_trained.sh $run 5000 $set $card
  fi
}
lane() {  # name card items...   item = kind|run|conditions|set
  local name=$1 card=$2 item kind run cells set; shift 2
  for item in "$@"; do
    IFS='|' read -r kind run cells set <<< "$item"
    one "$kind" "$run" "$cells" "$set" $card || { echo "$(date +%T) LANE_FAILED $name at: $item"; return 1; }
  done
  echo "$(date +%T) LANE_DONE $name"
}
iqa_lane() {  # name card sets...
  local name=$1 card=$2 set; shift 2
  for set in "$@"; do
    bash diagnosis/score_iqa_unit.sh $set $card || { echo "$(date +%T) LANE_FAILED $name at: image quality, $set"; return 1; }
  done
  echo "$(date +%T) LANE_DONE $name"
}
failed=0; pids=()
start() { local name=$1; shift; "$@" > logs/score_all_$name.log 2>&1 & pids+=($!); echo "$(date +%T) lane $name started"; }
finish() { local p; for p in "${pids[@]}"; do wait $p || failed=$((failed + 1)); done; pids=(); }

echo "$(date '+%F %T') phase 1: text scores on cards $1"
start released          lane released $c1          "released|-|-|satext_lv1" "released|-|-|satext_lv3"
start bind_ocr_loss     lane bind_ocr_loss $c2     "trained|bind_ocr_loss|C0 C4 C5|satext_lv1" "trained|bind_ocr_loss|C0 C4 C5|satext_lv3"
start bind              lane bind $c3              "trained|bind|C0 C4 C5|satext_lv1" "trained|bind|C0 C4 C5|satext_lv3"
start no_text           lane no_text $c4           "trained|no_text|C0 C4|realtext" "trained|no_text|C0 C4|satext_lv2" "trained|no_text|C0 C4|satext_lv1" "trained|no_text|C0 C4|satext_lv3"
start no_text_ocr_loss  lane no_text_ocr_loss $c5  "trained|no_text_ocr_loss|C0 C4|realtext" "trained|no_text_ocr_loss|C0 C4|satext_lv2" "trained|no_text_ocr_loss|C0 C4|satext_lv1" "trained|no_text_ocr_loss|C0 C4|satext_lv3"
start sentence          lane sentence $c6          "trained|sentence|C0 C1|satext_lv1" "trained|sentence|C0 C1|satext_lv3"
finish
echo "$(date '+%F %T') phase 1 ended, failed lanes so far: $failed"

echo "$(date '+%F %T') phase 2: image quality, one lane per test set"
start iqa_satext_lv1 iqa_lane iqa_satext_lv1 $c1 satext_lv1
start iqa_satext_lv3 iqa_lane iqa_satext_lv3 $c2 satext_lv3
start iqa_realtext_and_lv2 iqa_lane iqa_realtext_and_lv2 $c3 realtext satext_lv2
finish
echo "$(date '+%F %T') ALL_SCORING_END failed_lanes=$failed"
