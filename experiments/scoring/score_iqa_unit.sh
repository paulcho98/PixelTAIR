#!/bin/bash
# Scores our restored-image folders of one test set with the UniT image-quality definitions
# (scripts/iqa/unit_iqa.py from the reviewed tree, environment dit4sr_env, TF32), on one card.
#   score_iqa_unit.sh <realtext|satext_lv2|satext_lv1|satext_lv3> <card>
# A listed folder that does not exist (yet) for this test set is skipped with a message.
# Results: pixeltair_runs/iqa_unit/<weights>/<test set>/<condition>.csv (+ .json), one row per image and `mean`.
R=/work/pixeltair_runs; F=$R/frozen_r21c
PY=/envs/conda/dit4sr_env/bin/python
name=${1:?test set} card=${2:?card}
case $name in
  realtext)   manifest=$R/manifests/realtext.jsonl ;;
  satext_lv2) manifest=$R/manifests/satext_test_lv2.jsonl ;;
  satext_lv1) manifest=$R/manifests/satext_test_lv1.jsonl ;;
  satext_lv3) manifest=$R/manifests/satext_test_lv3.jsonl ;;
  *) echo "unknown test set: $name"; exit 1 ;;
esac
export PYTHONDONTWRITEBYTECODE=1 TORCH_HOME=/cache/torch HF_HUB_OFFLINE=1 TMPDIR=$R/tmp CUDA_VISIBLE_DEVICES=$card
cd $F || exit 1
# weights (folder name of the results) | folder of the restored images | condition on disk | descriptive name
while IFS='|' read -r weights folder cell condition; do
  out=$R/iqa_unit/$weights/$name/$condition.csv
  [ -e "$out" ] && { echo "$(date +%T) exists already, skipped: $out"; continue; }
  [ -d "$folder/$name/$cell" ] || { echo "$(date +%T) not there (yet), skipped: $folder/$name/$cell"; continue; }
  echo "$(date +%T) $weights / $name / $condition"
  $PY scripts/iqa/unit_iqa.py --manifest $manifest --images $folder/$name/$cell --output $out --device cuda:0 \
    > $R/logs/iqa_unit_score_${weights}_${name}_${condition}.log 2>&1 || { echo "FAILED: $weights $name $condition"; tail -3 $R/logs/iqa_unit_score_${weights}_${name}_${condition}.log; exit 1; }
  tail -1 $R/logs/iqa_unit_score_${weights}_${name}_${condition}.log
done <<LIST
released_weights|$R/oracle|C0|no_text
released_weights|$R/oracle|C1|sentence
released_weights|$R/oracle|C4|bind
bind_ocr_loss_step_1000|$R/trained_scores/bind_ocr_loss/step-1000/oracle|C0|no_text
bind_ocr_loss_step_1000|$R/trained_scores/bind_ocr_loss/step-1000/oracle|C4|bind
bind_ocr_loss_step_5000|$R/trained_scores/bind_ocr_loss/step-5000/oracle|C0|no_text
bind_ocr_loss_step_5000|$R/trained_scores/bind_ocr_loss/step-5000/oracle|C4|bind
sentence_step_5000|$R/trained_scores/sentence/step-5000/oracle|C0|no_text
sentence_step_5000|$R/trained_scores/sentence/step-5000/oracle|C1|sentence
bind_step_5000|$R/trained_scores/bind/step-5000/oracle|C0|no_text
bind_step_5000|$R/trained_scores/bind/step-5000/oracle|C4|bind
no_text_step_5000|$R/trained_scores/no_text/step-5000/oracle|C0|no_text
no_text_step_5000|$R/trained_scores/no_text/step-5000/oracle|C4|bind
no_text_ocr_loss_step_5000|$R/trained_scores/no_text_ocr_loss/step-5000/oracle|C0|no_text
no_text_ocr_loss_step_5000|$R/trained_scores/no_text_ocr_loss/step-5000/oracle|C4|bind
sentence_ocr_loss_step_5000|$R/trained_scores/sentence_ocr_loss/step-5000/oracle|C0|no_text
sentence_ocr_loss_step_5000|$R/trained_scores/sentence_ocr_loss/step-5000/oracle|C1|sentence
LIST
echo "$(date +%T) IQA_SCORING_DONE $name"
