#!/bin/bash
# The RELEASED ScaleSR weights on one more test set. The first pipeline (pipeline_driver.sh) ran Real-Text and
# SA-Text level 2 only; this does the same for another level: the oracle script restores the images, the
# evaluation harness scores them, exactly as score_trained.sh does for trained weights, only without --weights
# (the oracle script then loads the released LoRA, and the harness accepts nothing else). Runs from frozen_r20.
#   score_released.sh <satext_lv1|satext_lv3> <card>
# Conditions: no text, sentence, bind, bind with shuffled strings (CELLS in the environment replaces them).
# Output: oracle/<set>/ and eval/<set>/effects.md, the same layout as for level 2.
R=/work/pixeltair_runs; F=$R/frozen_r20
PY=/envs/scalesr/bin/python; BGPY=/envs/conda/mvr/bin/python
name=${1:?test set} gpu=${2:?card}
CELLS=${CELLS:-"C0 C1 C4 C5"}
case $name in
  satext_lv1) manifest=$R/manifests/satext_test_lv1.jsonl; dataset="--dataset satext --level 1" ;;
  satext_lv3) manifest=$R/manifests/satext_test_lv3.jsonl; dataset="--dataset satext --level 3" ;;
  *) echo "unknown test set, or one the first pipeline has done: $name (satext_lv1, satext_lv3)"; exit 1 ;;
esac
out=$R/oracle/$name; ev=$R/eval/$name
if [ -e $out ] || [ -e $ev ]; then echo "exists already, nothing done: $out or $ev"; exit 1; fi
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $F || exit 1
tag=released_$name
echo "$(date '+%T') $tag: restoring on card $gpu"
CUDA_VISIBLE_DEVICES=$gpu $PY scripts/oracle_text.py --manifest $manifest --output $out \
  --cells $CELLS --device cuda:0 > $R/logs/oracle_$tag.log 2>&1 || { echo "ORACLE_FAILED $tag"; tail -5 $R/logs/oracle_$tag.log; exit 1; }
echo "$(date '+%T') $tag: scoring"
$PY scripts/eval/run_eval.py $dataset --manifest $manifest --predictions $out --cells $CELLS --gpu $gpu \
  --out $ev --main-python $PY --background-python $BGPY \
  --checkpoint /work/ScaleSR/weights/parseq-bb5792a6.pt \
  > $R/logs/eval_$tag.log 2>&1 || { echo "EVAL_FAILED $tag"; tail -8 $R/logs/eval_$tag.log; exit 1; }
echo "$(date '+%T') SCORING_DONE $tag: $ev/effects.md"
